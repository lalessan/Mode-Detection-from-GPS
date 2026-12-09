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

logging.basicConfig(level=logging.WARNING, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")
logger = logging.getLogger("debug_pp")
logger.setLevel(logging.INFO)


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
    print(f"Loading existing predictions: {args.output}")
    df = pd.read_parquet(args.output)
    subway = df[df["predicted_mode"] == "SUBWAY"]
    subway_trips = subway["trip_id"].unique()
    print(f"Found {len(subway)} SUBWAY points across {len(subway_trips)} trip_ids")

    sample_trip_ids = subway_trips[:args.n_trips]
    sample_df = df[df["trip_id"].isin(sample_trip_ids)].copy()
    move_df = sample_df[sample_df["state"] == "move"].copy()

    move_df["trip_key"] = (
        move_df["aid"].astype(str) + "_trip_" + move_df["trip_id"].astype(int).astype(str)
    )
    move_df["timestamp"] = move_df["t"]

    print(f"Sample: {args.n_trips} trips, {len(move_df)} move points")
    for tk in move_df["trip_key"].unique():
        tk_df = move_df[move_df["trip_key"] == tk]
        print(f"  {tk}: {len(tk_df)} pts, existing modes: {tk_df['predicted_mode'].value_counts().to_dict()}")

    # ── Step 2: Load model and configure (same as predict_copenhagen) ─
    from modedetect import ModeDetector, ModeDetectConfig

    print(f"\nLoading model: {args.model}")
    logging.getLogger("modedetect").setLevel(logging.WARNING)
    model = ModeDetector.load(args.model)

    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None
    model.config.postprocess_enabled = True
    model.config.pelt_min_size = 10

    pp_before = model.config.postprocess_enabled

    gtfs_dir = select_gtfs_dir(Path(args.gtfs_dir), args.year, args.month)
    if gtfs_dir:
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": gtfs_dir}
        )

    if args.osm_dir and Path(args.osm_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(args.osm_dir)}
        )

    cfg = model.config
    print(f"postprocess_enabled: {pp_before} → {cfg.postprocess_enabled} (after config rebuilds)")
    print(f"gtfs_dir: {cfg.gtfs_dir}")
    print(f"osm_routes_dir: {cfg.osm_routes_dir}")

    # ── Step 3: Run predict_proba on the sample ──────────────────────
    gps_for_model = move_df[["trip_key", "timestamp", "latitude", "longitude"]].copy()
    print(f"\nRunning predict_proba(segment=True) on {len(gps_for_model)} points...")

    from modedetect.validation import validate_predict_inputs
    validate_predict_inputs(gps_for_model, cfg)
    gps = model._prepare_predict_gps(gps_for_model)
    print(f"After preprocessing: {len(gps)} points, {gps['trip_key'].nunique()} trip_keys")

    # Quiet library logging during feature extraction
    logging.getLogger("modedetect").setLevel(logging.WARNING)
    features_df = model._extract_segmented_features(gps, cfg)
    logging.getLogger("modedetect").setLevel(logging.INFO)
    print(f"Features: {features_df.shape[0]} segments, {features_df.shape[1]} columns")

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

    # ── Step 4: Run XGBoost + postprocessing ─────────────────────────
    X = features_df.reindex(columns=model._feature_list, fill_value=0)
    proba = model._model.predict_proba(X)
    class_names = list(model._encoder.classes_)
    pred_raw = [class_names[i] for i in proba.argmax(axis=1)]

    from modedetect.postprocessing import postprocess_proba, EP_THRESHOLDS

    # Check constraint applicability
    print("\n" + "="*60)
    print("ENDPOINT CONSTRAINT CHECK")
    print("="*60)
    for mode, (ep_col, max_dist) in EP_THRESHOLDS.items():
        if ep_col in features_df.columns:
            too_far = (features_df[ep_col] > max_dist) & features_df[ep_col].notna()
            print(f"  {mode}: {ep_col} PRESENT, {too_far.sum()}/{len(features_df)} segments >{max_dist:.0f}m")
        else:
            print(f"  {mode}: {ep_col} MISSING — constraint SKIPPED")

    proba_post = postprocess_proba(proba, features_df, class_names)
    pred_post = [class_names[i] for i in proba_post.argmax(axis=1)]

    # Build per-segment summary table
    subway_idx = class_names.index("SUBWAY") if "SUBWAY" in class_names else None
    rows = []
    for i in range(len(features_df)):
        ep_val = features_df.iloc[i].get("METRO_DIST_EP_MAX_M", np.nan)
        rows.append({
            "trip_key": features_df.iloc[i]["trip_key"],
            "segment": features_df.iloc[i]["segment"],
            "xgb_pred": pred_raw[i],
            "post_pred": pred_post[i],
            "changed": pred_raw[i] != pred_post[i],
            "subway_prob_before": proba[i, subway_idx] if subway_idx else 0,
            "subway_prob_after": proba_post[i, subway_idx] if subway_idx else 0,
            "METRO_EP_MAX_M": ep_val,
        })
    summary = pd.DataFrame(rows)

    # Print only SUBWAY-related segments (compact)
    subway_segs = summary[(summary["xgb_pred"] == "SUBWAY") | (summary["post_pred"] == "SUBWAY")]

    print("\n" + "="*60)
    print(f"SUBWAY SEGMENTS ({len(subway_segs)} of {len(summary)} total)")
    print("="*60)
    if len(subway_segs) > 0:
        print(subway_segs[["trip_key", "segment", "xgb_pred", "post_pred",
                           "subway_prob_before", "subway_prob_after",
                           "METRO_EP_MAX_M", "changed"]].to_string(index=False))
    else:
        print("  No SUBWAY segments at all in this sample!")

    n_changed = summary["changed"].sum()
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  Total segments:                 {len(summary)}")
    print(f"  SUBWAY before postprocessing:   {pred_raw.count('SUBWAY')}")
    print(f"  SUBWAY after postprocessing:    {pred_post.count('SUBWAY')}")
    print(f"  Segments changed by constraint: {n_changed}")
    print(f"  postprocess_enabled:            {cfg.postprocess_enabled}")
    print(f"  Endpoint features present:      {bool(present)}")

    # Write full details to file for later inspection
    detail_path = Path("debug_postprocessing_details.csv")
    summary.to_csv(detail_path, index=False)
    print(f"\n  Full details saved to: {detail_path}")


if __name__ == "__main__":
    main()
