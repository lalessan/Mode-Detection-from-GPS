"""Step 2: apply a NetMob25 model to every prepared month.

Each trip is cleaned (modedetect ``clean_gps``, with the zigzag fix on), segmented
with PELT and every segment classified, as ``predict(segment=True)`` does. With
``--postprocess`` the rules relabel segments and merge neighbours with the same
mode; the merged segments are the ones written out.

GTFS: if COLINE_GTFS_DIR holds a ``manifest.json``, modedetect uses the feed of each
trip's start month (``modedetect.gtfs_periods``); the trips per feed are recorded.

Features are computed once per model, settings and month and cached in
``cache/<variant>_<settings hash>/<YYYY_MM>/``; ``--postprocess`` reuses them.

Writes outputs/<run>/
  segments/<YYYY_MM>.parquet   one row per segment: trip_key, aid, segment, predicted_mode,
                               confidence, start/end time (UTC) and position, n_points,
                               dist_km, duration_min, median_speed_kmh
  points/<YYYY_MM>.parquet     every predicted GPS point (cleaned) with its segment and mode
  months/<YYYY_MM>.json        cleaning counts, trips per GTFS feed, segments, modes

Usage:
    python predict.py                                   # main model, every month in data/
    python predict.py --years 2023 --months 3           # one month
    python predict.py --postprocess --pelt-penalty 20   # predict_copenhagen.py's settings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from modedetect import ModeDetector
from modedetect.cleaning import clean_gps
from modedetect.gtfs_periods import is_period_dir, trip_periods

MD_VERSION = version("modedetect")


# ── Prediction (as google_timeline/evaluate.py) ───────────────────────

def settings_tag(model_file: Path, cfg) -> str:
    """Hash of everything the cached features depend on (except the month's data)."""
    h = hashlib.sha1(Path(model_file).read_bytes())
    keys = sorted({*C.NC.PELT_SETTINGS, *C.NC.CLEAN_SETTINGS, *C.CPH_SETTINGS, "pelt_min_size",
                   "pelt_penalty", "pelt_fallback_penalties",
                   "gtfs_dir", "osm_routes_dir", "dwell_features"})
    h.update(json.dumps({k: str(getattr(cfg, k)) for k in keys}, sort_keys=True).encode())
    h.update(MD_VERSION.encode())
    return h.hexdigest()[:12]


def segment_features(model, gps: pd.DataFrame, cache_dir: Path | None, data_file: Path):
    """Cleaned, segmented GPS and per-segment features (cached)."""
    files = None
    if cache_dir is not None:
        files = {n: cache_dir / f"{n}.parquet" for n in ("segmented_gps", "segment_features")}
        st = data_file.stat()            # rerunning prepare_data.py invalidates the cache
        stamp = f"{st.st_size}-{st.st_mtime_ns}"
        stamp_file = cache_dir / "data_stamp.txt"
        if all(p.exists() for p in files.values()) and stamp_file.exists() \
                and stamp_file.read_text() == stamp:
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
        (cache_dir / "data_stamp.txt").write_text(stamp)
    return seg_gps, feats, cleaning


def predict_segments(model, feats: pd.DataFrame) -> pd.DataFrame:
    """As ModeDetector._predict_segmented, from precomputed features.

    With post-processing on, the rules change segment modes and merge adjacent
    segments of the same mode; the merged id goes in ``segment_pp``. Confidence
    is the classifier's, from before the rules.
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


# ── Outputs ───────────────────────────────────────────────────────────

def tag_points(seg_gps: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Every predicted point with its (merged) segment, mode and the classifier's confidence."""
    pts = seg_gps.merge(seg, on=["trip_key", "segment"], how="inner") \
        .sort_values(["trip_key", "timestamp"], kind="mergesort").reset_index(drop=True)
    pts["segment"] = pts.pop("segment_pp")
    return pts[["trip_key", "timestamp", "latitude", "longitude", "segment", "predicted_mode", "confidence"]]


def segment_stats(pts: pd.DataFrame) -> pd.DataFrame:
    """Distance, duration and median speed of each segment, from its own points only
    (validate_tu_copenhagen.py's compute_trip_stats, vectorised)."""
    tk, sg = pts["trip_key"].to_numpy(), pts["segment"].to_numpy()
    same = np.r_[False, (tk[1:] == tk[:-1]) & (sg[1:] == sg[:-1])]
    lat, lon = pts["latitude"].to_numpy(), pts["longitude"].to_numpy()
    t = pts["timestamp"].astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    step = np.where(same, C.NC.haversine_m(np.r_[lat[:1], lat[:-1]], np.r_[lon[:1], lon[:-1]], lat, lon), np.nan)
    dt = np.where(same, np.r_[0.0, np.diff(t)], np.nan)
    speed = np.where(dt > 0, step / np.where(dt > 0, dt, 1) * 3.6, np.nan)
    d = pts.assign(_step=step, _dt=dt, _speed=speed)
    seg = d.groupby(["trip_key", "segment"], sort=False).agg(
        predicted_mode=("predicted_mode", "first"),
        confidence=("confidence", "mean"),
        n_points=("timestamp", "size"),
        start=("timestamp", "first"), end=("timestamp", "last"),
        start_lat=("latitude", "first"), start_lon=("longitude", "first"),
        end_lat=("latitude", "last"), end_lon=("longitude", "last"),
        dist_km=("_step", "sum"),
        duration_min=("_dt", "sum"),
        median_speed_kmh=("_speed", "median"),
    ).reset_index()
    seg["dist_km"] /= 1000
    seg["duration_min"] /= 60
    seg.insert(1, "aid", C.aid_of(seg["trip_key"]))
    return seg


def predict_month(model, model_file: Path, variant: str, year: int, month: int, out: Path,
                  use_cache: bool) -> dict:
    label = C.month_label(year, month)
    data_file = C.trips_path(year, month)
    gps = pd.read_parquet(data_file, columns=["trip_key", "timestamp", "latitude", "longitude"])
    print(f"\n{year}/{month:02d}: {gps['trip_key'].nunique():,} trips, {len(gps):,} points")
    if gps.empty:
        return {"month": label, "trips": 0}
    cache_dir = (C.CACHE_DIR / f"{variant}_{settings_tag(model_file, model.config)}" / label) \
        if use_cache else None
    seg_gps, feats, cleaning = segment_features(model, gps, cache_dir, data_file)

    seg = predict_segments(model, feats)
    pts = tag_points(seg_gps, seg)
    segs = segment_stats(pts)

    for sub in ("segments", "points", "months"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    segs.to_parquet(out / "segments" / f"{label}.parquet", index=False)
    pts.to_parquet(out / "points" / f"{label}.parquet", index=False)
    info = {
        "month": label, "cleaning": cleaning,
        "trips": int(segs["trip_key"].nunique()), "segments": int(len(segs)),
        "devices": int(segs["aid"].nunique()), "points": int(len(pts)),
        "multi_modal_trips": round(float((segs.groupby("trip_key").size() > 1).mean()), 4),
        "segments_by_mode": segs["predicted_mode"].value_counts().to_dict(),
    }
    (out / "months" / f"{label}.json").write_text(json.dumps(info, indent=2, default=str))
    split = segs["predicted_mode"].value_counts(normalize=True)
    print(f"  {info['trips']:,} trips, {info['segments']:,} segments "
          f"({info['multi_modal_trips']:.0%} of trips have >1 segment); segments: "
          + ", ".join(f"{m} {v:.0%}" for m, v in split.items()))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.MAIN_VARIANT)
    ap.add_argument("--postprocess", action="store_true", help="apply the post-processing rules")
    ap.add_argument("--pelt-min-size", type=int, default=None,
                    help=f"minimum segment length in points (default {C.CPH_SETTINGS['pelt_min_size']})")
    ap.add_argument("--pelt-penalty", type=int, default=None,
                    help=f"PELT penalty (default {C.NC.PELT_SETTINGS['pelt_penalty']}; "
                         "predict_copenhagen.py used 20)")
    ap.add_argument("--tag", default=None, help="suffix for the output folder (e.g. the GTFS used)")
    ap.add_argument("--years", nargs="+", type=int, default=None)
    ap.add_argument("--months", nargs="+", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="skip months that already have output")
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
          f"penalty {cfg.pelt_penalty}, zigzag {cfg.clean_zigzag_angle_deg}°")

    months = C.available_months(args.years, args.months)
    if args.resume:
        months = [ym for ym in months if not (out / "segments" / f"{C.month_label(*ym)}.parquet").exists()]
    if not months:
        raise SystemExit("No months to predict (run prepare_data.py first, or drop --resume).")
    print(f"  {len(months)} months: {C.month_label(*months[0])} to {C.month_label(*months[-1])}")

    (out / "run.json").write_text(json.dumps({
        "run": name, "variant": args.variant, "description": C.VARIANTS[args.variant],
        "postprocess": args.postprocess, "model": str(model_file), "modedetect": MD_VERSION,
        "settings": {"pelt_min_size": cfg.pelt_min_size, "pelt_penalty": cfg.pelt_penalty,
                     "pelt_fallback_penalties": cfg.pelt_fallback_penalties, "pelt_jump": cfg.pelt_jump,
                     "clean_zigzag_angle_deg": cfg.clean_zigzag_angle_deg,
                     "clean_max_jump_m": cfg.clean_max_jump_m,
                     "gtfs_dir": str(cfg.gtfs_dir), "osm_routes_dir": str(cfg.osm_routes_dir)},
    }, indent=2))

    t0 = time.time()
    for y, m in months:
        predict_month(model, model_file, args.variant, y, m, out, use_cache=not args.no_cache)
    print(f"\nDone: {len(months)} months in {(time.time() - t0) / 60:.0f} min. Wrote {out}")


if __name__ == "__main__":
    main()
