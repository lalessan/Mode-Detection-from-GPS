"""Step 2: apply a NetMob25 model to the Google Timeline trips and compare with Google.

Each trip is cleaned (modedetect ``clean_gps``), segmented with PELT and every
segment classified, as ``predict(segment=True)`` does. Google's activity
recognition is the only reference, so this measures agreement with Google, not
accuracy. Google's types are coarse (on foot, bicycle, vehicle). A prediction
agrees when it is one of the modes in ``common.GOOGLE_ACCEPTS`` (in vehicle: car
or bus). Google almost never reports rail, so "verifiable" results leave out trips
predicted as metro, train or tram.

Agreement is measured at three levels:
  points    every GPS point with a Google transport activity vs its segment's mode
  segments  majority Google activity of a segment's points vs the segment's mode
  trips     majority Google activity of the trip vs the mode with the most time

Intervals are 95% bootstrap intervals over days (trips on one day are not independent).

Features are computed once per model and settings and cached in
``cache/<variant>_<settings hash>/``; ``--postprocess`` reuses them.

Usage:
    python evaluate.py --variant full_clean [--postprocess] [--pelt-min-size 30] [--no-cache]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import figures
from importlib.metadata import version

from modedetect import ModeDetector
from modedetect.cleaning import clean_gps
from modedetect.gtfs_periods import is_period_dir, trip_periods

MD_VERSION = version("modedetect")
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
N_BOOT = 1000


# ── Prediction ────────────────────────────────────────────────────────

def settings_tag(model_file: Path, cfg) -> str:
    """Hash of everything the cached features depend on."""
    h = hashlib.sha1(Path(model_file).read_bytes())
    keys = sorted({*C.NC.PELT_SETTINGS, *C.NC.CLEAN_SETTINGS, *C.GOOGLE_SETTINGS, "pelt_min_size",
                   "pelt_penalty", "pelt_fallback_penalties",
                   "gtfs_dir", "osm_routes_dir", "dwell_features"})
    h.update(json.dumps({k: str(getattr(cfg, k)) for k in keys}, sort_keys=True).encode())
    h.update(MD_VERSION.encode())
    st = C.GPS_TRIPS.stat()                 # rerunning prepare_data.py invalidates the cache
    h.update(f"{st.st_size}-{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def segment_features(model, gps: pd.DataFrame, cache_dir: Path | None):
    """Cleaned, segmented GPS and per-segment features (cached)."""
    files = None
    if cache_dir is not None:
        files = {n: cache_dir / f"{n}.parquet" for n in ("segmented_gps", "segment_features")}
        if all(p.exists() for p in files.values()):
            print(f"  using cached features: {cache_dir}")
            cleaning = json.loads((cache_dir / "cleaning.json").read_text())
            return pd.read_parquet(files["segmented_gps"]), pd.read_parquet(files["segment_features"]), cleaning

    cfg = model.config
    t0 = time.time()
    report: dict = {}
    cleaned = clean_gps(gps, cfg, report=report)
    cleaning = {"trips_in": int(gps["trip_key"].nunique()), "points_in": int(len(gps))}
    for step, r in report.items():
        if step == "unreliable_reasons":
            cleaning["unreliable_reasons"] = {k: len(v) for k, v in r.items()}
        else:
            cleaning[step] = {"points_after": r["points_after"], "trips_removed": len(r["trips_removed"])}
    cleaning["trips_after_cleaning"] = int(cleaned["trip_key"].nunique())

    cfg.clean_gps = False          # already cleaned (the rest of predict()'s preparation still runs)
    try:
        prepared = model._prepare_predict_gps(cleaned)
    finally:
        cfg.clean_gps = True
    cleaning["trips_predicted"] = int(prepared["trip_key"].nunique())
    print(f"  cleaned + prepared in {time.time() - t0:.0f}s: {cleaning['trips_in']:,} trips in, "
          f"{cleaning['trips_predicted']:,} to predict")

    t0 = time.time()
    keep = ["trip_key", "segment", "timestamp", "latitude", "longitude"]
    if is_period_dir(cfg.gtfs_dir):
        # modedetect uses each trip's GTFS feed (manifest.json); record which
        folders = trip_periods(prepared, cfg.gtfs_dir, "trip_key", "timestamp")
        cleaning["trips_by_gtfs_period"] = {Path(f).name: int(n) for f, n in folders.value_counts().items()}
        print(f"  GTFS by period: {cleaning['trips_by_gtfs_period']}")
    feats = model._extract_segmented_features(prepared, cfg)
    seg_gps = model.segmented_gps()[keep].copy()
    print(f"  segmented + features in {time.time() - t0:.0f}s: {len(feats):,} segments")

    if files is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        seg_gps.to_parquet(files["segmented_gps"], index=False)
        feats.to_parquet(files["segment_features"], index=False)
        (cache_dir / "cleaning.json").write_text(json.dumps(cleaning, indent=2))
    return seg_gps, feats, cleaning


def predict_segments(model, feats: pd.DataFrame) -> pd.DataFrame:
    """As ModeDetector._predict_segmented, from precomputed features.

    With post-processing on, the rules change segment modes and merge adjacent
    segments of the same mode; the original segment ids are kept (so GPS points
    stay linked to their segment) and the merged id goes in ``segment_pp``.
    Confidence is the classifier's, from before the rules.
    """
    feats = feats.sort_values(["trip_key", "segment"], kind="mergesort").reset_index(drop=True)
    X = feats.reindex(columns=model._feature_list, fill_value=0)
    proba = model._model.predict_proba(X)
    classes = list(model._encoder.classes_)
    result = pd.DataFrame({
        "trip_key": feats["trip_key"].values,
        "segment": feats["segment"].values,
        "predicted_mode": np.array(classes)[proba.argmax(axis=1)],
        "confidence": proba.max(axis=1),
    })
    result["segment_pp"] = result["segment"]
    if model.config.postprocess_enabled:
        from modedetect.postprocessing import postprocess_segments
        pp = postprocess_segments(result[["trip_key", "segment", "predicted_mode"]], feats, model.config,
                                  proba=proba, class_names=classes)
        assert len(pp) == len(result) and (pp["trip_key"].to_numpy() == result["trip_key"].to_numpy()).all()
        changed = int((pp["predicted_mode"].to_numpy() != result["predicted_mode"].to_numpy()).sum())
        print(f"  post-processing changed {changed:,} of {len(result):,} segments")
        result["predicted_mode"] = pp["predicted_mode"].to_numpy()
        result["segment_pp"] = pp["segment"].to_numpy()
    return result


# ── Agreement with Google ─────────────────────────────────────────────

def agrees(google: pd.Series, pred: pd.Series) -> np.ndarray:
    return np.array([p in C.GOOGLE_ACCEPTS.get(g, ()) for g, p in zip(google, pred)])


def majority(s: pd.Series):
    s = s.dropna()
    return s.value_counts().index[0] if len(s) else None


def build_points(seg_gps, seg, raw) -> pd.DataFrame:
    """Every predicted GPS point with its segment's prediction and Google's label."""
    labels = raw[["trip_key", "timestamp", "google_activity", "google_confidence"]] \
        .drop_duplicates(["trip_key", "timestamp"])
    labels = labels.assign(timestamp=labels["timestamp"].astype("datetime64[ns]"))
    seg_gps = seg_gps.assign(timestamp=pd.to_datetime(seg_gps["timestamp"]).astype("datetime64[ns]"))
    pts = seg_gps.merge(labels, on=["trip_key", "timestamp"], how="left") \
        .merge(seg, on=["trip_key", "segment"], how="left") \
        .sort_values(["trip_key", "timestamp"], kind="mergesort").reset_index(drop=True)
    missing = pts["predicted_mode"].isna()
    if missing.any():
        print(f"  {missing.sum():,} points in {pts.loc[missing, 'trip_key'].nunique():,} trips "
              "have no segment prediction (dropped)")
        pts = pts[~missing].reset_index(drop=True)
    # Time each point stands for: half the interval on each side, within its trip
    t = pts["timestamp"].astype("int64").to_numpy() / 1e9
    same_prev = np.r_[False, pts["trip_key"].to_numpy()[1:] == pts["trip_key"].to_numpy()[:-1]]
    gap = np.where(same_prev, np.r_[0.0, np.diff(t)], 0.0)
    pts["dt_s"] = 0.5 * gap + 0.5 * np.r_[gap[1:], 0.0]
    pts["transport_label"] = pts["google_activity"].where(pts["google_activity"].isin(C.GOOGLE_ACCEPTS))
    pts["day"] = pts["timestamp"].dt.tz_localize("UTC").dt.tz_convert(C.LOCAL_TZ).dt.date
    return pts


def build_segments(pts) -> pd.DataFrame:
    return pts.groupby(["trip_key", "segment"], sort=False).agg(
        predicted_mode=("predicted_mode", "first"),
        confidence=("confidence", "first"),
        segment_pp=("segment_pp", "first"),
        n_points=("timestamp", "size"),
        duration_s=("dt_s", "sum"),
        google=("transport_label", majority),
        google_n=("transport_label", "count"),
        day=("day", "first"),
    ).reset_index()


def build_trips(pts, segs) -> pd.DataFrame:
    time_by_mode = pts.groupby(["trip_key", "predicted_mode"])["dt_s"].sum()
    dominant = time_by_mode.groupby(level=0).idxmax().map(lambda ix: ix[1]).rename("predicted_mode")
    trips = segs.groupby("trip_key", sort=False).agg(
        n_segments=("segment_pp", "nunique"),
        modes=("predicted_mode", lambda s: " > ".join(s[s.ne(s.shift())])),
        conf_mean=("confidence", "mean"),
        conf_min=("confidence", "min"),
        duration_s=("duration_s", "sum"),
        day=("day", "first"),
        # legacy definitions (predict_google_timeline.py): most frequent segment
        # mode, and most frequent segment-level Google label
        legacy_predicted=("predicted_mode", lambda s: s.value_counts().index[0]),
        legacy_google=("google", majority),
    ).join(dominant)
    g = pts.groupby("trip_key").agg(google=("transport_label", majority),
                                    google_n=("transport_label", "count"),
                                    google_conf=("google_confidence",
                                                 lambda s: s[pts.loc[s.index, "transport_label"].notna()].median()),
                                    start=("timestamp", "min"))
    trips = trips.join(g).reset_index()
    nw = segs[segs["predicted_mode"] != "WALKING"]
    runs = nw.groupby("trip_key")["predicted_mode"].agg(lambda s: int(s.ne(s.shift()).sum()))
    trips["n_runs_no_walk"] = trips["trip_key"].map(runs).fillna(0).astype(int)
    return trips


def day_bootstrap(df: pd.DataFrame, weight: str | None = None, seed: int = 0) -> list[float]:
    """95% interval of the (weighted) agreement, resampling days."""
    w = df[weight].to_numpy() if weight else np.ones(len(df))
    days, code = np.unique(df["day"].astype(str).to_numpy(), return_inverse=True)
    num = np.bincount(code, weights=w * df["agree"].to_numpy(), minlength=len(days))
    den = np.bincount(code, weights=w, minlength=len(days))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(N_BOOT, len(days)))
    vals = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]


def agreement(df: pd.DataFrame, pred: str, google: str, weight: str | None = None) -> dict:
    """Agreement over rows with a Google label: all, and verifiable only."""
    d = df[df[google].notna()].copy()
    d["agree"] = agrees(d[google], d[pred])
    out = {}
    for name, sub in (("all", d), ("verifiable", d[~d[pred].isin(C.UNVERIFIABLE_MODES)])):
        w = sub[weight] if weight else pd.Series(1.0, index=sub.index)
        out[name] = {"n": int(len(sub)), "agreement": round(float((w * sub["agree"]).sum() / w.sum()), 4),
                     "ci95": day_bootstrap(sub, weight)}
    out["verifiable"]["coverage"] = round(out["verifiable"]["n"] / max(out["all"]["n"], 1), 4)
    return out


def confusion(df, pred: str, google: str, weight: str | None = None) -> pd.DataFrame:
    d = df[df[google].notna()]
    tab = pd.crosstab(d[google], d[pred], values=d[weight] if weight else None,
                      aggfunc="sum" if weight else None).fillna(0)
    rows = sorted(tab.index, key=lambda g: -tab.loc[g].sum())
    cols = [m for m in C.MODES if m in tab.columns]
    return tab.loc[rows, cols]


def per_google_type(df, pred: str, google: str) -> pd.DataFrame:
    d = df[df[google].notna()].copy()
    d["agree"] = agrees(d[google], d[pred])
    d["verifiable"] = ~d[pred].isin(C.UNVERIFIABLE_MODES)
    rows = []
    for g, sub in d.groupby(google):
        v = sub[sub["verifiable"]]
        top = sub[pred].value_counts()
        rows.append({"google": g, "n": len(sub), "agreement": round(sub["agree"].mean(), 4),
                     "n_verifiable": len(v), "agreement_verifiable": round(v["agree"].mean(), 4) if len(v) else np.nan,
                     "accepted": "/".join(sorted(C.GOOGLE_ACCEPTS[g])),
                     "predicted": ", ".join(f"{m} {c}" for m, c in top.items())})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def confidence_table(trips) -> pd.DataFrame:
    d = trips[trips["google"].notna()].copy()
    d["agree"] = agrees(d["google"], d["predicted_mode"])
    d["verifiable"] = ~d["predicted_mode"].isin(C.UNVERIFIABLE_MODES)
    rows = []
    for subset, base in (("all", d), ("verifiable", d[d["verifiable"]])):
        for col in ("conf_mean", "conf_min"):
            for t in THRESHOLDS:
                sub = base[base[col] >= t]
                if len(sub):
                    rows.append({"trips": subset, "trip_confidence": col, "threshold": t, "kept": len(sub),
                                 "coverage": round(len(sub) / len(base), 4),
                                 "agreement": round(sub["agree"].mean(), 4)})
    return pd.DataFrame(rows)


# ── main ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.MAIN_VARIANT)
    ap.add_argument("--postprocess", action="store_true", help="apply the post-processing rules")
    ap.add_argument("--pelt-min-size", type=int, default=None,
                    help=f"minimum segment length in points (default {C.GOOGLE_SETTINGS['pelt_min_size']})")
    ap.add_argument("--pelt-penalty", type=int, default=None,
                    help=f"PELT penalty (default {C.NC.PELT_SETTINGS['pelt_penalty']}; GT-Run 12 used 20)")
    ap.add_argument("--tag", default=None, help="suffix for the output folder (e.g. the GTFS used)")
    ap.add_argument("--no-cache", action="store_true", help="recompute features instead of using the cache")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s — %(message)s")

    name = C.run_name(args.variant, args.postprocess, args.pelt_min_size, args.pelt_penalty, args.tag)
    out = C.OUTPUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    model_file = C.model_path(args.variant)
    model = ModeDetector.load(model_file)
    C.apply_settings(model, args.variant, args.postprocess, args.pelt_min_size, args.pelt_penalty)
    cfg = model.config
    print(f"[{name}] model {model_file}, modedetect {MD_VERSION}")
    print(f"  GTFS {cfg.gtfs_dir}, OSM {cfg.osm_routes_dir}, PELT min_size {cfg.pelt_min_size}, "
          f"penalty {cfg.pelt_penalty}, max jump {cfg.clean_max_jump_m} m")

    raw = pd.read_parquet(C.GPS_TRIPS)
    gps = raw[["trip_key", "timestamp", "latitude", "longitude"]]
    cache_dir = None if args.no_cache else C.CACHE_DIR / f"{args.variant}_{settings_tag(model_file, cfg)}"
    seg_gps, feats, cleaning = segment_features(model, gps, cache_dir)

    seg = predict_segments(model, feats)
    pts = build_points(seg_gps, seg, raw)
    segs = build_segments(pts)
    trips = build_trips(pts, segs)

    n_trips = len(trips)
    metrics = {
        "run": name, "variant": args.variant, "description": C.VARIANTS[args.variant],
        "postprocess": args.postprocess, "model": str(model_file), "modedetect": MD_VERSION,
        "settings": {"pelt_min_size": cfg.pelt_min_size, "pelt_penalty": cfg.pelt_penalty,
                     "pelt_fallback_penalties": cfg.pelt_fallback_penalties, "pelt_jump": cfg.pelt_jump, "clean_max_jump_m": cfg.clean_max_jump_m,
                     "gtfs_dir": str(cfg.gtfs_dir), "osm_routes_dir": str(cfg.osm_routes_dir)},
        "period": [str(pts["timestamp"].min().date()), str(pts["timestamp"].max().date())],
        "cleaning": cleaning,
        "trips": n_trips,
        "segments": int(len(segs)),
        "segments_after_merging": int(segs.groupby("trip_key")["segment_pp"].nunique().sum()),
        "multi_modal_trips": round(float((trips["n_segments"] > 1).mean()), 4),
        "multi_modal_trips_no_walk": round(float((trips["n_runs_no_walk"] > 1).mean()), 4),
        "trips_with_google_label": int(trips["google"].notna().sum()),
        "agreement": {
            "points": agreement(pts, "predicted_mode", "transport_label", weight="dt_s"),
            "segments": agreement(segs, "predicted_mode", "google"),
            "trips": agreement(trips, "predicted_mode", "google"),
            "trips_legacy": agreement(trips, "legacy_predicted", "legacy_google"),
        },
    }
    both = trips[trips["google"].notna() & (trips["conf_mean"] >= 0.7) & (trips["google_conf"] >= 70)]
    metrics["agreement"]["trips_both_confident"] = {
        "n": int(len(both)), "agreement": round(float(agrees(both["google"], both["predicted_mode"]).mean()), 4)}

    # Modal split of the predictions (all trips, labelled by Google or not)
    split = pd.DataFrame({
        "trips": trips["predicted_mode"].value_counts(normalize=True),
        "time": pts.groupby("predicted_mode")["dt_s"].sum() / pts["dt_s"].sum(),
    }).reindex([m for m in C.MODES if m in set(pts["predicted_mode"])]).round(4)
    split.to_csv(out / "modal_split.csv", index_label="mode")
    google_split = pts.groupby("transport_label")["dt_s"].sum()
    (google_split / google_split.sum()).round(4).to_csv(out / "google_split.csv", header=["time"])

    # Tables
    confusion(trips, "predicted_mode", "google").to_csv(out / "confusion_trips.csv")
    confusion(segs, "predicted_mode", "google").to_csv(out / "confusion_segments.csv")
    (confusion(pts, "predicted_mode", "transport_label", weight="dt_s") / 60).round(1) \
        .to_csv(out / "confusion_points_minutes.csv")
    per_google_type(trips, "predicted_mode", "google").to_csv(out / "agreement_by_google_type.csv", index=False)
    confidence_table(trips).to_csv(out / "confidence.csv", index=False)
    trips.to_csv(out / "trip_predictions.csv", index=False)
    segs.to_parquet(out / "segment_predictions.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    # Console summary
    a = metrics["agreement"]
    print(f"\n{n_trips:,} trips, {len(segs):,} segments "
          f"({metrics['multi_modal_trips']:.0%} of trips have >1 segment, "
          f"{metrics['multi_modal_trips_no_walk']:.0%} >1 non-walking mode)")
    print(f"{metrics['trips_with_google_label']:,} trips with a Google transport label\n")
    print(f"{'agreement':<22}{'all':>22}{'verifiable only':>30}")
    for level in ("points", "segments", "trips", "trips_legacy"):
        al, v = a[level]["all"], a[level]["verifiable"]
        print(f"{level:<22}{al['agreement']:>8.1%} [{al['ci95'][0]:.1%}, {al['ci95'][1]:.1%}]"
              f"{v['agreement']:>14.1%} [{v['ci95'][0]:.1%}, {v['ci95'][1]:.1%}] n={v['n']:,} ({v['coverage']:.0%})")
    bc = a["trips_both_confident"]
    print(f"trips, both confident (ours >= 0.7, Google >= 70): {bc['agreement']:.1%} (n={bc['n']:,})")
    print("\nPer Google type (trips):")
    print(per_google_type(trips, "predicted_mode", "google").to_string(index=False))
    print("\nPredicted modal split:")
    print(split.to_string())

    figures.make_run_figures(out)
    print(f"\nWrote results and figures to {out}")


if __name__ == "__main__":
    main()
