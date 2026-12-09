"""Debug why SUBWAY endpoint constraint is not firing in Copenhagen predictions.

Loads the existing output + checkpoint, picks a few trips that were predicted
as SUBWAY, re-runs prediction on just those trips, and traces every step:
feature extraction → endpoint features → postprocess_proba.

Usage:
    python debug_postprocessing.py \
        --output output_copenhagen/copenhagen_2023_03.parquet \
        --model models/netmob25_modedetect.zip \
        --gtfs-dir data_copenhagen/gtfs_historical \
        --osm-dir data_copenhagen/osm_routes \
        --year 2023 --month 3
"""

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")
logger = logging.getLogger("debug_pp")


def select_gtfs_dir(gtfs_base, year, month):
    if gtfs_base is None:
        return None
    manifest_path = gtfs_base / "manifest.json"
    if not manifest_path.exists():
        if list(gtfs_base.glob("*.zip")):
            return gtfs_base
        return None
    with open(manifest_path) as f:
        manifest = json.load(f)
    target = date(year, month, 1)
    for feed in manifest.get("feeds", []):
        for v in feed.get("versions", []):
            try:
                p_start = date.fromisoformat(v["period_start"])
                p_end = date.fromisoformat(v["period_end"])
            except (KeyError, ValueError):
                continue
            if p_start <= target <= p_end:
                period_dir = gtfs_base / v["period"].split("/")[0]
                if period_dir.exists():
                    return period_dir
    return gtfs_base if list(gtfs_base.glob("*.zip")) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Existing prediction parquet")
    parser.add_argument("--model", required=True)
    parser.add_argument("--gtfs-dir", required=True)
    parser.add_argument("--osm-dir", default=None)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=3)
    parser.add_argument("--n-trips", type=int, default=5, help="Number of SUBWAY trips to debug")
    args = parser.parse_args()

    # ── Step 1: Find SUBWAY trips in existing output ──────────────────
    logger.info("Loading existing predictions: %s", args.output)
    df = pd.read_parquet(args.output)
    subway = df[df["predicted_mode"] == "SUBWAY"]
    subway_trips = subway["trip_id"].unique()
    logger.info("Found %d SUBWAY segments across %d trip_ids", len(subway), len(subway_trips))

    # Pick a few trips that have SUBWAY predictions
    sample_trip_ids = subway_trips[:args.n_trips]
    logger.info("Debugging trips: %s", sample_trip_ids)

    # Get ALL points for these trips (move + stop)
    sample_df = df[df["trip_id"].isin(sample_trip_ids)].copy()
    move_df = sample_df[sample_df["state"] == "move"].copy()
    logger.info("Sample: %d total points, %d move points, %d aids",
                len(sample_df), len(move_df), move_df["aid"].nunique())

    # Build trip_key the same way predict_copenhagen does
    move_df["trip_key"] = (
        move_df["aid"].astype(str) + "_trip_" + move_df["trip_id"].astype(int).astype(str)
    )
    move_df["timestamp"] = move_df["t"]

    trip_keys = move_df["trip_key"].unique()
    logger.info("Trip keys: %s", trip_keys)
    for tk in trip_keys:
        tk_df = move_df[move_df["trip_key"] == tk]
        logger.info("  %s: %d points, modes in existing output: %s",
                    tk, len(tk_df), tk_df["predicted_mode"].value_counts().to_dict())

    # ── Step 2: Load model and configure (same as predict_copenhagen) ─
    from modedetect import ModeDetector, ModeDetectConfig

    logger.info("\nLoading model: %s", args.model)
    model = ModeDetector.load(args.model)

    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None
    model.config.postprocess_enabled = True
    model.config.pelt_min_size = 10

    logger.info("postprocess_enabled BEFORE config rebuild: %s", model.config.postprocess_enabled)

    gtfs_dir = select_gtfs_dir(Path(args.gtfs_dir), args.year, args.month)
    if gtfs_dir:
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": gtfs_dir}
        )
        logger.info("GTFS dir: %s", gtfs_dir)

    if args.osm_dir and Path(args.osm_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(args.osm_dir)}
        )

    cfg = model.config
    logger.info("postprocess_enabled AFTER config rebuild: %s", cfg.postprocess_enabled)
    logger.info("gtfs_dir: %s", cfg.gtfs_dir)
    logger.info("osm_routes_dir: %s", cfg.osm_routes_dir)

    # ── Step 3: Run predict_proba on the sample ──────────────────────
    gps_for_model = move_df[["trip_key", "timestamp", "latitude", "longitude"]].copy()
    logger.info("\nRunning predict_proba(segment=True) on %d points...", len(gps_for_model))

    # --- Manually replicate predict_proba to inspect intermediate state ---
    from modedetect.validation import validate_predict_inputs
    validate_predict_inputs(gps_for_model, cfg)
    gps = model._prepare_predict_gps(gps_for_model)
    logger.info("After preprocessing: %d points, %d trip_keys",
                len(gps), gps["trip_key"].nunique())

    # Extract segmented features
    features_df = model._extract_segmented_features(gps, cfg)
    logger.info("\nFeatures shape: %s", features_df.shape)

    # Check endpoint columns
    ep_cols = ["METRO_DIST_START_M", "METRO_DIST_END_M", "METRO_DIST_EP_MAX_M",
               "TRAIN_DIST_START_M", "TRAIN_DIST_END_M", "TRAIN_DIST_EP_MAX_M",
               "TRAM_DIST_START_M", "TRAM_DIST_END_M", "TRAM_DIST_EP_MAX_M"]
    present = [c for c in ep_cols if c in features_df.columns]
    missing = [c for c in ep_cols if c not in features_df.columns]

    logger.info("\n=== ENDPOINT FEATURES ===")
    logger.info("PRESENT: %s", present)
    logger.info("MISSING: %s", missing)

    if present:
        logger.info("\nEndpoint feature values per segment:")
        id_cols = ["trip_key", "segment"]
        print(features_df[id_cols + present].to_string())
    else:
        logger.error("NO endpoint features computed! This is why the constraint doesn't fire.")
        logger.info("All columns: %s", sorted(features_df.columns.tolist()))

    # ── Step 4: Run XGBoost classification ────────────────────────────
    X = features_df.reindex(columns=model._feature_list, fill_value=0)
    proba = model._model.predict_proba(X)
    class_names = list(model._encoder.classes_)
    logger.info("\nClass names: %s", class_names)

    # Show raw XGBoost predictions
    pred_raw = [class_names[i] for i in proba.argmax(axis=1)]
    logger.info("\nXGBoost predictions BEFORE postprocessing:")
    for i, row in features_df[["trip_key", "segment"]].iterrows():
        subway_idx = class_names.index("SUBWAY") if "SUBWAY" in class_names else None
        subway_p = f"{proba[i, subway_idx]:.3f}" if subway_idx is not None else "N/A"
        ep_val = features_df.loc[i, "METRO_DIST_EP_MAX_M"] if "METRO_DIST_EP_MAX_M" in features_df.columns else "N/A"
        logger.info("  %s seg %s → %s (SUBWAY prob=%.3f, METRO_DIST_EP_MAX_M=%s)",
                    row["trip_key"], row["segment"], pred_raw[i],
                    float(subway_p) if subway_p != "N/A" else 0,
                    f"{ep_val:.0f}m" if ep_val != "N/A" and pd.notna(ep_val) else "N/A")

    # ── Step 5: Apply postprocessing ──────────────────────────────────
    logger.info("\n=== APPLYING POSTPROCESSING ===")
    from modedetect.postprocessing import postprocess_proba, EP_THRESHOLDS

    for mode, (ep_col, max_dist) in EP_THRESHOLDS.items():
        if ep_col in features_df.columns:
            too_far = (features_df[ep_col] > max_dist) & features_df[ep_col].notna()
            logger.info("  %s: %s in features, %d/%d segments too far (>%.0fm)",
                       mode, ep_col, too_far.sum(), len(features_df), max_dist)
        else:
            logger.info("  %s: %s NOT in features — constraint will be SKIPPED", mode, ep_col)

    proba_post = postprocess_proba(proba, features_df, class_names)

    # Show predictions AFTER postprocessing
    pred_post = [class_names[i] for i in proba_post.argmax(axis=1)]
    logger.info("\nPredictions AFTER postprocessing:")
    n_changed = 0
    for i, row in features_df[["trip_key", "segment"]].iterrows():
        changed = " ← CHANGED" if pred_raw[i] != pred_post[i] else ""
        if changed:
            n_changed += 1
        subway_idx = class_names.index("SUBWAY") if "SUBWAY" in class_names else None
        subway_p_before = proba[i, subway_idx] if subway_idx is not None else 0
        subway_p_after = proba_post[i, subway_idx] if subway_idx is not None else 0
        logger.info("  %s seg %s: %s → %s  (SUBWAY prob %.3f → %.3f)%s",
                    row["trip_key"], row["segment"],
                    pred_raw[i], pred_post[i],
                    subway_p_before, subway_p_after,
                    changed)

    logger.info("\n=== SUMMARY ===")
    logger.info("Total segments: %d", len(features_df))
    logger.info("SUBWAY before postprocessing: %d", pred_raw.count("SUBWAY"))
    logger.info("SUBWAY after postprocessing: %d", pred_post.count("SUBWAY"))
    logger.info("Segments changed: %d", n_changed)


if __name__ == "__main__":
    main()
