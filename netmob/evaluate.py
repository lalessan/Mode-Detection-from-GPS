"""Step 3: evaluate a trained model — validate_pipeline's Level 3 and Level 4.

Level 3 — single-mode classification (per-mode F1, confusion matrix,
confidence analysis, feature importance), plus the aggregate modal split.
Level 4 — multi-modal: every trip is segmented blindly; predicted mode sets
are compared with labelled mode sets (Jaccard, exact match, with and without
walking), plus segment-confidence analysis and mode-set confusion.

Two ways to run it:

  --split all      Reproduces validate_pipeline.py exactly: Level 3 from the
                   out-of-fold predictions; Level 4 runs _predict_segmented on
                   the GPS preprocessed during fit (fit checkpoint), with the
                   same PELT settings.
  --split heldout  Same metrics on the held-out people (never seen in
                   training). Level 3 uses predict_proba per trip; Level 4 uses
                   predict(segment=True), i.e. the path used on Copenhagen data.

Features are computed once per model and cached in
``models/eval_cache/<variant>_<split>_<model hash>/``: Level 3 and Level 4 share
the preprocessed GPS, and a rerun (e.g. with --postprocess) skips feature
extraction. Retraining the model changes its hash, so stale caches are never used.

Outputs go to ``outputs/<variant>[_alltrain][_pp]/``. Figures are drawn by
``figures.py`` from the CSVs (rerun ``python figures.py`` to restyle).

Usage:
    python evaluate.py --variant full [--split heldout|all] [--postprocess] [--skip-level4] [--no-cache]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import common as C
import figures
from modedetect import ModeDetector

THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]   # as in validate_pipeline.py
N_BOOT = 500


def ordered_modes(labels) -> list[str]:
    present = set(labels)
    return [m for m in C.MODES if m in present] + sorted(present - set(C.MODES))


# ── Level 3 inputs ────────────────────────────────────────────────────

def level3_from_oof(variant: str) -> pd.DataFrame:
    path = C.fit_cache_dir(variant, "all") / "05_oof_predictions.parquet"
    if not path.exists():
        raise SystemExit(f"No OOF predictions at {path}; run train.py --split all first.")
    oof = pd.read_parquet(path)
    return pd.DataFrame({"trip_key": oof["trip_key"].astype(str), "true": oof["true_label"],
                         "pred": oof["pred_label"], "confidence": oof["confidence"]})


# ── Feature extraction, once per model ────────────────────────────────

# Bump when modedetect's predict-side preprocessing changes, so cached features
# are rebuilt. "clean-gps": motion features recomputed after the speed ceiling filter.
# "clean-gps-2": short trips dropped after that filter; *_clean variants skip
# predict()'s gap split and speed ceiling.
PREDICT_VERSION = "clean-gps-2"


class FeatureCache:
    """Feature tables for one trained model; keyed by the model file and package version."""

    def __init__(self, variant: str, split: str, model_file: Path, enabled: bool = True):
        h = hashlib.sha1(Path(model_file).read_bytes())
        h.update(PREDICT_VERSION.encode())
        tag = h.hexdigest()[:12]
        self.dir = C.MODELS_DIR / "eval_cache" / f"{variant}_{split}_{tag}"
        self.enabled = enabled

    def get(self, name: str, build) -> pd.DataFrame:
        path = self.dir / name
        if self.enabled and path.exists():
            print(f"  using cached features: {path}")
            return pd.read_parquet(path)
        t0 = time.time()
        df = build()
        print(f"  features computed in {time.time() - t0:.0f}s")
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
        return df


@contextmanager
def all_candidate_columns(model):
    """Keep every percentile column when extracting features.

    The package drops non-selected percentile columns while merging; the
    classifier only reads ``model._feature_list`` anyway, so keeping them
    changes nothing except making the cached table model-agnostic.
    """
    saved = (model._optimal_percentiles, model._optimal_stop_percentiles)
    model._optimal_percentiles = model._optimal_stop_percentiles = None
    try:
        yield
    finally:
        model._optimal_percentiles, model._optimal_stop_percentiles = saved


class PreparedGPS:
    """predict()-style preprocessing of the test GPS, done at most once."""

    def __init__(self, model, gps: pd.DataFrame):
        self.model, self.gps, self._prepared = model, gps, None

    def get(self, keys: set[str] | None = None) -> pd.DataFrame:
        if self._prepared is None:
            t0 = time.time()
            self._prepared = self.model._prepare_predict_gps(self.gps)
            self._base = C.base_trip_key(self._prepared[C.TRIP_KEY])
            print(f"  GPS preprocessed in {time.time() - t0:.0f}s "
                  f"({self._prepared[C.TRIP_KEY].nunique():,} trip parts)")
        if keys is None:
            return self._prepared
        return self._prepared[self._base.isin(keys).to_numpy()]


def classify(model, feats: pd.DataFrame) -> np.ndarray:
    X = feats.reindex(columns=model._feature_list, fill_value=0)
    return model._model.predict_proba(X)


def predict_segments(model, feats: pd.DataFrame) -> pd.DataFrame:
    """Same as ModeDetector._predict_segmented, from precomputed segment features."""
    proba = classify(model, feats)
    classes = list(model._encoder.classes_)
    result = pd.DataFrame({
        "trip_key": feats["trip_key"].values,
        "segment": feats["segment"].values,
        "predicted_mode": np.array(classes)[proba.argmax(axis=1)],
        "confidence": proba.max(axis=1),
    })
    if model.config.postprocess_enabled:
        from modedetect.postprocessing import postprocess_segments
        # Postprocessing merges segments and drops per-segment confidence;
        # keep each trip's confidence from before the rules were applied.
        trip_conf = result.groupby("trip_key")["confidence"].agg(trip_conf_min="min", trip_conf_mean="mean")
        result = postprocess_segments(result, feats, model.config, proba=proba, class_names=classes)
        result = result.merge(trip_conf, left_on="trip_key", right_index=True, how="left")
    return result


def pelt_tag(cfg) -> str:
    fb = "_".join(str(v) for v in cfg.pelt_fallback_penalties)
    return f"{cfg.pelt_model}_p{cfg.pelt_penalty}_j{cfg.pelt_jump}_m{cfg.pelt_min_size}_f{fb}"


def level3_heldout(model, prepared: PreparedGPS, trips, cache: FeatureCache) -> pd.DataFrame:
    """Single-mode test trips, one prediction per trip (same trip definition as fit())."""
    extra = [c for c in C.GT_MODE_COLS[2:] if c in trips.columns]   # Mode_2..Mode_5
    single = trips[~trips[extra].notna().any(axis=1)] if extra else trips
    label = single[C.MAIN_MODE].replace(C.MODE_REMAP)
    single = single.assign(true=label)[~label.isin(C.MODE_DROP) & label.notna()]
    keys = set(single[C.TRIP_KEY].astype(str))
    print(f"\nLevel 3 (held-out): {len(single):,} single-mode test trips")

    def build():
        with all_candidate_columns(model):
            return model._extract_trip_features(prepared.get(), model.config)
    feats = cache.get("trip_features.parquet", build)
    feats = feats[C.base_trip_key(feats["trip_key"]).isin(keys).to_numpy()]
    print(f"  {C.base_trip_key(feats['trip_key']).nunique():,} trips with features")

    # Trips split at long GPS gaps come back in parts: average their probabilities.
    classes = list(model._encoder.classes_)
    proba = pd.DataFrame(classify(model, feats), columns=classes)
    proba["base"] = C.base_trip_key(feats["trip_key"]).values
    per_trip = proba.groupby("base")[classes].mean()
    pred = pd.DataFrame({"trip_key": per_trip.index, "pred": per_trip.idxmax(axis=1).values,
                         "confidence": per_trip.max(axis=1).values})
    truth = pd.DataFrame({"trip_key": single[C.TRIP_KEY].astype(str), "true": single["true"]})
    return truth.merge(pred, on="trip_key", how="inner")


# ── Level 3 analysis ──────────────────────────────────────────────────

def _macro_f1_from_cm(cm: np.ndarray) -> float:
    """Macro F1 over labels present in truth or prediction (same as sklearn)."""
    tp = np.diag(cm)
    denom = cm.sum(axis=1) + cm.sum(axis=0)          # 2tp + fp + fn
    present = denom > 0
    return float(np.mean(2 * tp[present] / denom[present]))


def person_bootstrap(res: pd.DataFrame, seed: int = 0) -> dict:
    """95% intervals for macro F1 and accuracy, resampling people (not trips).

    Each person's trips are summarised as a confusion matrix once; a bootstrap
    sample is then a weighted sum of those matrices, so 500 resamples take seconds.
    """
    labels = sorted(set(res["true"]) | set(res["pred"]))
    idx = {m: i for i, m in enumerate(labels)}
    people, p_code = np.unique(res["person"].to_numpy(), return_inverse=True)
    cms = np.zeros((len(people), len(labels), len(labels)))
    np.add.at(cms, (p_code, res["true"].map(idx).to_numpy(), res["pred"].map(idx).to_numpy()), 1)

    rng = np.random.default_rng(seed)
    f1s, accs = [], []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        cm = np.tensordot(w, cms, axes=1)
        f1s.append(_macro_f1_from_cm(cm))
        accs.append(np.trace(cm) / cm.sum())
    q = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    return {"macro_f1_ci95": q(f1s), "accuracy_ci95": q(accs)}


def level3_analysis(res, model, gps, trips, out) -> dict:
    res = res.copy()
    # trips_dataset.csv can repeat a KEY; one person per key is enough for the lookup
    first = trips.drop_duplicates(C.TRIP_KEY)
    person = first.assign(k=first[C.TRIP_KEY].astype(str)).set_index("k")[C.PERSON_ID].astype(str)
    res["person"] = res["trip_key"].map(person)
    res["distance_m"] = res["trip_key"].map(C.trip_length_m(gps[gps[C.TRIP_KEY].astype(str).isin(set(res["trip_key"]))]))
    res.to_parquet(out / "level3_predictions.parquet", index=False)

    modes = ordered_modes(pd.concat([res["true"], res["pred"]]))
    rep = classification_report(res["true"], res["pred"], labels=modes, output_dict=True, zero_division=0)
    per_mode = pd.DataFrame({m: rep[m] for m in modes}).T
    per_mode = per_mode.rename(columns={"f1-score": "f1", "support": "n_trips"})[["precision", "recall", "f1", "n_trips"]]
    per_mode["n_trips"] = per_mode["n_trips"].astype(int)
    per_mode.round(4).to_csv(out / "level3_per_mode.csv", index_label="mode")

    cm = confusion_matrix(res["true"], res["pred"], labels=modes)
    pd.DataFrame(cm, index=modes, columns=modes).to_csv(out / "level3_confusion_counts.csv", index_label="true")

    # Confidence analysis (as _confidence_analysis)
    correct = (res["true"] == res["pred"]).to_numpy()
    conf = res["confidence"].to_numpy()
    rows = []
    for t in THRESHOLDS:
        m = conf >= t
        if m.sum() == 0:
            continue
        rows.append({"threshold": t, "kept": int(m.sum()), "coverage": round(m.mean(), 4),
                     "accuracy": round(correct[m].mean(), 4),
                     "macro_f1": round(f1_score(res["true"][m], res["pred"][m], average="macro"), 4),
                     "correct_dropped": int(correct[~m].sum())})
    pd.DataFrame(rows).to_csv(out / "level3_confidence.csv", index=False)

    gap_rows = []
    for mode in sorted(set(res["true"])):
        mm = (res["true"] == mode).to_numpy()
        c, w = mm & correct, mm & ~correct
        med_c = float(np.median(conf[c])) if c.any() else 0.0
        med_w = float(np.median(conf[w])) if w.any() else 0.0
        gap_rows.append({"mode": mode, "n_correct": int(c.sum()), "median_conf_correct": round(med_c, 3),
                         "n_wrong": int(w.sum()), "median_conf_wrong": round(med_w, 3),
                         "gap": round(med_c - med_w, 3)})
    pd.DataFrame(gap_rows).to_csv(out / "level3_confidence_by_mode.csv", index=False)

    # Feature importance (gain), all features
    if getattr(model, "_model", None) is not None and model._feature_list:
        imp = model._model.get_booster().get_score(importance_type="gain")
        names = model._feature_list
        named = {(names[int(k[1:])] if k.startswith("f") and k[1:].isdigit() and int(k[1:]) < len(names) else k): v
                 for k, v in imp.items()}
        (pd.Series(named, name="gain").sort_values(ascending=False)
         .rename_axis("feature").reset_index().to_csv(out / "feature_importance.csv", index=False))

    # Aggregate modal split: labels vs predictions, by trips and by distance
    d = res.dropna(subset=["distance_m"])
    split = pd.DataFrame({
        "trips_true": res["true"].value_counts(normalize=True),
        "trips_pred": res["pred"].value_counts(normalize=True),
        "distance_true": d.groupby("true")["distance_m"].sum() / d["distance_m"].sum(),
        "distance_pred": d.groupby("pred")["distance_m"].sum() / d["distance_m"].sum(),
    }).reindex(modes).fillna(0.0)
    split.round(4).to_csv(out / "modal_split.csv", index_label="mode")

    summary = {
        "trips": int(len(res)),
        "people": int(res["person"].nunique()),
        "accuracy": round(accuracy_score(res["true"], res["pred"]), 4),
        "macro_f1": round(f1_score(res["true"], res["pred"], average="macro"), 4),
        **person_bootstrap(res.dropna(subset=["person"])),
        "modal_split_error_pp": {
            "trips": round(float((split["trips_pred"] - split["trips_true"]).abs().sum() * 50), 2),
            "distance": round(float((split["distance_pred"] - split["distance_true"]).abs().sum() * 50), 2),
        },
    }
    print(per_mode.round(4).to_string())
    print(f"  MACRO F1 {summary['macro_f1']} (95% CI {summary['macro_f1_ci95']}), accuracy {summary['accuracy']}")
    return summary


# ── Level 4 ───────────────────────────────────────────────────────────

def level4_segment_all(model, variant, gt_df, cache: FeatureCache) -> pd.DataFrame:
    """validate_pipeline.level4_multimodal(): fit-checkpoint GPS + _predict_segmented."""
    ckpt = C.fit_cache_dir(variant, "all")
    gps_motion_ckpt = ckpt / "01_gps_motion.parquet"
    if not gps_motion_ckpt.exists():
        raise SystemExit(f"No fit checkpoint at {gps_motion_ckpt}; run train.py --split all first.")
    gps_key = model.config.col_trip_key
    labelled = set(gt_df["TRIP_KEY"])

    full_gps = pd.read_parquet(gps_motion_ckpt)
    rsig_ckpt = ckpt / "04_route_signals.parquet"
    if rsig_ckpt.exists():
        rsig = pd.read_parquet(rsig_ckpt)
        if len(rsig) == len(full_gps):
            for c in [c for c in rsig.columns if c.startswith("_rsig_")]:
                full_gps[c] = rsig[c].values
        else:
            print("  WARNING: route signal checkpoint size mismatch — skipping")
    eval_gps = full_gps[full_gps[gps_key].astype(str).isin(labelled)]
    del full_gps

    n_mm = gt_df.loc[gt_df["IS_MULTIMODAL"], "TRIP_KEY"].isin(set(eval_gps[gps_key].astype(str))).sum()
    print(f"  GPS points: {len(eval_gps):,} ({eval_gps[gps_key].nunique():,} trips; {n_mm:,} multi-modal)")
    if n_mm == 0:
        print("  WARNING: the fit checkpoint holds no multi-modal trips (fit() drops them before\n"
              "  preprocessing), so Level 4 here only covers single-mode trips.")

    model._ckpt_dir = ckpt

    def build():
        with all_candidate_columns(model):
            return model._extract_segmented_features(eval_gps, model.config)
    feats = cache.get(f"segment_features_fitgps_{pelt_tag(model.config)}.parquet", build)
    return predict_segments(model, feats)


def level4_heldout(model, prepared: PreparedGPS, gt_df, cache: FeatureCache) -> pd.DataFrame:
    """All in-scope test trips segmented, as predict(segment=True) does."""
    keys = set(gt_df.loc[~gt_df["OOS"], "TRIP_KEY"])

    def build():
        with all_candidate_columns(model):
            return model._extract_segmented_features(prepared.get(keys), model.config)
    feats = cache.get(f"segment_features_{pelt_tag(model.config)}.parquet", build)
    return predict_segments(model, feats)


def level4_analysis(seg, gt_df, out) -> dict:
    seg = seg.copy()
    seg["TRIP_KEY"] = C.base_trip_key(seg["trip_key"])
    seg.to_parquet(out / "level4_segment_predictions.parquet", index=False)

    seg["_seg_id"] = seg["trip_key"].astype(str) + "#" + seg["segment"].astype(str)
    conf_min_col, conf_mean_col = (("trip_conf_min", "trip_conf_mean") if "trip_conf_min" in seg.columns
                                   else ("confidence", "confidence"))
    trip_agg = seg.groupby("TRIP_KEY").agg(
        PRED_SET=("predicted_mode", lambda s: set(s.dropna())),
        n_segments=("_seg_id", "nunique"),
        conf_min=(conf_min_col, "min"),
        conf_mean=(conf_mean_col, "mean"),
    ).reset_index()

    # Mode changes ignoring walking: drop walking segments, merge consecutive
    # segments with the same mode. Walk-bus-walk and bus|bus both count as 1 run,
    # since the survey does not list access/egress walks as separate modes.
    ordered = seg.sort_values(["TRIP_KEY", "trip_key", "segment"])
    nw = ordered[ordered["predicted_mode"].notna() & (ordered["predicted_mode"] != "WALKING")]
    new_run = (nw["TRIP_KEY"] != nw["TRIP_KEY"].shift()) | (nw["predicted_mode"] != nw["predicted_mode"].shift())
    runs = new_run.groupby(nw["TRIP_KEY"]).sum().rename("n_runs_no_walk")
    trip_agg = trip_agg.merge(runs, left_on="TRIP_KEY", right_index=True, how="left")
    trip_agg["n_runs_no_walk"] = trip_agg["n_runs_no_walk"].fillna(0).astype(int)

    merged = trip_agg.merge(gt_df, on="TRIP_KEY", how="inner")
    non_oos = merged[~merged["OOS"]].copy()
    non_oos["JACCARD"] = [C.jaccard(p, g) for p, g in zip(non_oos["PRED_SET"], non_oos["GT_SET"])]
    non_oos["JACCARD_NO_WALK"] = [C.jaccard_excl_walking(p, g) for p, g in zip(non_oos["PRED_SET"], non_oos["GT_SET"])]
    sm, mm = non_oos[~non_oos["IS_MULTIMODAL"]], non_oos[non_oos["IS_MULTIMODAL"]]

    def stats(df):
        if df.empty:
            return {"trips": 0}
        return {
            "trips": int(len(df)),
            "mean_jaccard": round(df["JACCARD"].mean(), 4),
            "mean_jaccard_no_walk": round(df["JACCARD_NO_WALK"].mean(), 4),
            "exact_match": round((df["JACCARD"] == 1).mean(), 4),
            "exact_match_no_walk": round((df["JACCARD_NO_WALK"] == 1).mean(), 4),
            "falsely_segmented": round((df["n_segments"] > 1).mean(), 4),
            # > 1 run of non-walking modes (walk-bus-walk is not a false split)
            "falsely_segmented_no_walk": round((df["n_runs_no_walk"] > 1).mean(), 4),
            "avg_gt_modes": round(df["GT_SET"].apply(len).mean(), 2),
            "avg_segments": round(df["n_segments"].mean(), 2),
            "avg_pred_modes": round(df["PRED_SET"].apply(len).mean(), 2),
            "avg_mode_runs_no_walk": round(df["n_runs_no_walk"].mean(), 2),
        }

    summary = {"single_modal": stats(sm), "multi_modal": stats(mm), "all": stats(non_oos)}
    pd.DataFrame(summary).T.to_csv(out / "level4_summary.csv", index_label="trips")

    # Mode-set confusion: top 15 labelled combos -> top 5 predicted (walking ignored)
    fmt = lambda s: "+".join(sorted(m for m in s if m != "WALKING")) or "(walk-only)"
    non_oos["gt_key"], non_oos["pred_key"] = non_oos["GT_SET"].map(fmt), non_oos["PRED_SET"].map(fmt)
    top = non_oos["gt_key"].value_counts().head(15)
    rows = []
    for gt_key, n in top.items():
        dist = non_oos.loc[non_oos["gt_key"] == gt_key, "pred_key"].value_counts(normalize=True).head(5)
        rows += [{"gt_set": gt_key, "n": int(n), "pred_set": k, "share": round(v, 4)} for k, v in dist.items()]
    pd.DataFrame(rows).to_csv(out / "level4_mode_set_confusion.csv", index=False)

    # Segment confidence analysis (min and mean per trip)
    conf_rows = []
    for agg in ("conf_min", "conf_mean"):
        for t in THRESHOLDS:
            sub = non_oos[non_oos[agg] >= t]
            if sub.empty:
                continue
            conf_rows.append({"trip_confidence": agg, "threshold": t, "kept": len(sub),
                              "coverage": round(len(sub) / len(non_oos), 4),
                              "jaccard": round(sub["JACCARD"].mean(), 4),
                              "jaccard_no_walk": round(sub["JACCARD_NO_WALK"].mean(), 4),
                              "exact": round((sub["JACCARD"] == 1).mean(), 4),
                              "exact_no_walk": round((sub["JACCARD_NO_WALK"] == 1).mean(), 4)})
    pd.DataFrame(conf_rows).to_csv(out / "level4_confidence.csv", index=False)

    print(pd.DataFrame(summary).T.to_string())
    return summary


# ── main ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default="full")
    ap.add_argument("--split", choices=["heldout", "all"], default="heldout")
    ap.add_argument("--postprocess", action="store_true",
                    help="apply the consistency rules after segment classification (off in validate_pipeline)")
    ap.add_argument("--skip-level4", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="recompute features instead of using the cache")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s — %(message)s")

    out = C.output_dir(args.variant, args.split, args.postprocess)
    out.mkdir(parents=True, exist_ok=True)

    model_file = C.model_path(args.variant, args.split)
    model = ModeDetector.load(model_file)
    C.apply_eval_settings(model, args.variant, postprocess=args.postprocess)
    if model._hierarchical:
        raise SystemExit("evaluate.py supports the flat model only (train without --hierarchical).")
    cache = FeatureCache(args.variant, args.split, model_file, enabled=not args.no_cache)

    gps, trips = C.load_data("test" if args.split == "heldout" else "all")
    n_dup = int(trips[C.TRIP_KEY].duplicated().sum())
    if n_dup:
        n_keys = int(trips.loc[trips[C.TRIP_KEY].duplicated(keep=False), C.TRIP_KEY].nunique())
        print(f"  NOTE: trips_dataset.csv has {n_dup:,} extra rows for {n_keys:,} repeated KEYs "
              f"(kept as in validate_pipeline.py)")
    gt_df = C.build_gt_sets(trips)
    gt_df["TRIP_KEY"] = gt_df["TRIP_KEY"].astype(str)
    print(f"[{args.variant}/{args.split}] {trips[C.PERSON_ID].nunique():,} people, "
          f"{gps[C.TRIP_KEY].nunique():,} trips with GPS")

    metrics = {"variant": args.variant, "split": args.split, "description": C.VARIANTS[args.variant],
               "postprocess": args.postprocess}

    # Preprocess the in-scope test GPS once; Level 3 and Level 4 both use it.
    scope = set(gt_df.loc[~gt_df["OOS"], "TRIP_KEY"])
    prepared = PreparedGPS(model, gps[gps[C.TRIP_KEY].astype(str).isin(scope)])

    print("\n" + "=" * 60 + "\nLEVEL 3: single-mode classification\n" + "=" * 60)
    res = (level3_from_oof(args.variant) if args.split == "all"
           else level3_heldout(model, prepared, trips, cache))
    metrics["level3"] = level3_analysis(res, model, gps, trips, out)

    if not args.skip_level4:
        print("\n" + "=" * 60 + "\nLEVEL 4: multi-modal (all trips segmented)\n" + "=" * 60)
        t0 = time.time()
        if args.split == "all":
            seg = level4_segment_all(model, args.variant, gt_df, cache)
        else:
            seg = level4_heldout(model, prepared, gt_df, cache)
        print(f"  segmented + predicted in {time.time() - t0:.0f}s")
        metrics["level4"] = level4_analysis(seg, gt_df, out)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    figures.make_run_figures(out)
    print(f"\nWrote results and figures to {out}")


if __name__ == "__main__":
    main()
