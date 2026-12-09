"""Check whether endpoint features are actually computed during prediction.

Loads the model, configures GTFS/OSM as predict_copenhagen.py does,
runs feature extraction on a tiny synthetic trip, and reports whether
METRO_DIST_EP_MAX_M and other endpoint columns are present.

Usage:
    python check_endpoint_features.py \
        --model models/netmob25_modedetect.zip \
        --gtfs-dir data_copenhagen/gtfs_historical \
        --osm-dir data_copenhagen/osm_routes
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gtfs-dir", required=True)
    parser.add_argument("--osm-dir", default=None)
    args = parser.parse_args()

    from modedetect import ModeDetector, ModeDetectConfig

    # Load model exactly as predict_copenhagen.py does
    logger.info("Loading model...")
    model = ModeDetector.load(args.model)

    logger.info("Original config.gtfs_dir: %s", model.config.gtfs_dir)
    logger.info("Original config.osm_routes_dir: %s", model.config.osm_routes_dir)

    # Find a GTFS subdir (like predict_copenhagen.py does)
    gtfs_base = Path(args.gtfs_dir)
    gtfs_dir = None
    for d in sorted(gtfs_base.iterdir()):
        if d.is_dir() and list(d.glob("*.zip")):
            gtfs_dir = d
            break
    if gtfs_dir is None and list(gtfs_base.glob("*.zip")):
        gtfs_dir = gtfs_base

    if gtfs_dir:
        logger.info("Using GTFS dir: %s", gtfs_dir)
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": gtfs_dir}
        )
    else:
        logger.error("No GTFS zips found in %s", gtfs_base)

    if args.osm_dir and Path(args.osm_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(args.osm_dir)}
        )

    cfg = model.config
    logger.info("Config gtfs_dir: %s", cfg.gtfs_dir)
    logger.info("Config osm_routes_dir: %s", cfg.osm_routes_dir)

    # Check internal state
    logger.info("model._stop_tree: %s", model._stop_tree)
    logger.info("model._stop_df: %s", type(model._stop_df))

    # Force load stop resources
    logger.info("\n--- Loading stop resources ---")
    ok = model._ensure_stop_resources(cfg)
    logger.info("Stop resources loaded: %s", ok)
    if model._stop_df is not None:
        logger.info("Stop df: %d rows, columns=%s", len(model._stop_df), list(model._stop_df.columns))
        if "route_type_set" in model._stop_df.columns:
            for rt, name in [(0, "TRAM"), (1, "METRO"), (2, "TRAIN"), (3, "BUS")]:
                mask = model._stop_df["route_type_set"].apply(
                    lambda s: rt in s if isinstance(s, list) else False)
                logger.info("  route_type %d (%s): %d stops", rt, name, mask.sum())
        else:
            logger.warning("  NO route_type_set column!")
    else:
        logger.error("  _stop_df is None — endpoint features WILL NOT be computed")

    # Create a fake trip near Copenhagen metro (Norreport: 55.6835, 12.5713)
    logger.info("\n--- Extracting features for a fake trip ---")
    n = 50
    np.random.seed(42)
    gps = pd.DataFrame({
        cfg.col_trip_key: "test_trip",
        cfg.col_timestamp: pd.date_range("2024-03-15 08:00", periods=n, freq="15s"),
        cfg.col_latitude: np.linspace(55.6835, 55.6710, n) + np.random.normal(0, 0.0002, n),
        cfg.col_longitude: np.linspace(12.5713, 12.5230, n) + np.random.normal(0, 0.0002, n),
    })

    # Run the FULL prediction pipeline up to feature extraction
    from modedetect.validation import validate_predict_inputs
    validate_predict_inputs(gps, cfg)
    gps_prepared = model._prepare_predict_gps(gps)

    if len(gps_prepared) == 0:
        logger.error("All GPS points filtered out during preprocessing!")
        return

    logger.info("GPS after preprocessing: %d points", len(gps_prepared))

    # Extract trip-level features (simpler than segmented)
    features = model._extract_trip_features(gps_prepared, cfg)

    logger.info("\n--- Feature columns ---")
    all_cols = sorted(features.columns.tolist())
    ep_cols = [c for c in all_cols if "DIST" in c and ("METRO" in c or "TRAIN" in c or "TRAM" in c)]
    stop_cols = [c for c in all_cols if "STOP" in c or "DURATION" in c or "MIN_DIST" in c]

    if ep_cols:
        logger.info("ENDPOINT features found: %s", ep_cols)
        logger.info("Values:\n%s", features[ep_cols].to_string())
    else:
        logger.error("NO endpoint features found!")
        logger.info("All feature columns (%d): %s", len(all_cols), all_cols)

    if stop_cols:
        logger.info("\nStop-related features: %s", stop_cols)
    else:
        logger.warning("No stop-related features at all!")

    # Check if endpoint cols are in the XGBoost feature list
    logger.info("\n--- XGBoost feature list check ---")
    xgb_features = model._feature_list
    xgb_ep = [c for c in xgb_features if "METRO" in c or "TRAIN_DIST" in c or "TRAM_DIST" in c]
    logger.info("Endpoint features in XGBoost: %s", xgb_ep if xgb_ep else "NONE (expected — they're only for post-processing)")

    # Now test postprocess_proba
    logger.info("\n--- Testing postprocess_proba ---")
    from modedetect.postprocessing import postprocess_proba, EP_THRESHOLDS

    for mode, (ep_col, max_dist) in EP_THRESHOLDS.items():
        present = ep_col in features.columns
        logger.info("  %s → %s: %s (threshold %.0fm)",
                    mode, ep_col,
                    f"PRESENT, value={features[ep_col].iloc[0]:.0f}m" if present else "MISSING",
                    max_dist)

    logger.info("\nDone. If endpoint features are MISSING, the constraint cannot fire.")


if __name__ == "__main__":
    main()
