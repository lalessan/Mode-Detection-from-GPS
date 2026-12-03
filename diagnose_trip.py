"""Diagnose why a specific trip got its prediction.

Loads the trained model + checkpoint data for a single trip, extracts features,
and shows which features drove the classification decision using XGBoost's
built-in feature contributions (SHAP-like tree path decomposition).

Usage:
    python diagnose_trip.py trip_1095 --city copenhagen
    python diagnose_trip.py trip_1095 --ckpt checkpoints_timeline_copenhagen
    python diagnose_trip.py trip_1095 --model models/netmob25_modedetect.zip
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modedetect.detector import ModeDetector
from modedetect.config import ModeDetectConfig


def main():
    parser = argparse.ArgumentParser(description="Diagnose a trip prediction")
    parser.add_argument("trip_key", help="Trip key to investigate (e.g. trip_1095)")
    parser.add_argument("--ckpt", default=None,
                        help="Checkpoint directory (default: checkpoints_timeline_<city>)")
    parser.add_argument("--city", default="copenhagen",
                        help="City name (for auto-detecting data paths)")
    parser.add_argument("--model", default="models/netmob25_modedetect.zip",
                        help="Trained model path")
    parser.add_argument("--top", type=int, default=15,
                        help="Number of top contributing features to show")
    args = parser.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else Path(f"checkpoints_timeline_{args.city}")
    data_dir = Path(f"data_{args.city}")
    tk = args.trip_key

    # ── Load model ──
    print(f"Loading model from {args.model}...")
    model = ModeDetector.load(args.model)

    # Configure GTFS/OSM (same as predict_google_timeline.py)
    gtfs_dir = data_dir / "gtfs"
    osm_routes_dir = data_dir / "osm_routes"

    if gtfs_dir.exists() and list(gtfs_dir.glob("*.zip")):
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": gtfs_dir}
        )
        print(f"  GTFS configured: {gtfs_dir}")

    if osm_routes_dir.exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": osm_routes_dir}
        )
        print(f"  OSM routes configured: {osm_routes_dir}")

    # Override column names to match Google Timeline GPS format
    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None  # compute from coords
    model.config.postprocess_enabled = True

    classes = list(model._encoder.classes_)
    feature_list = model._feature_list
    print(f"  Classes: {classes}")
    print(f"  Features: {len(feature_list)}")

    # ── Load predictions checkpoint ──
    preds_path = ckpt / "predictions_segmented.parquet"
    if preds_path.exists():
        preds = pd.read_parquet(preds_path)
        trip_preds = preds[preds["trip_key"] == tk]
        if len(trip_preds) == 0:
            print(f"\nERROR: {tk} not found in predictions. Available trips:")
            all_trips = sorted(preds["trip_key"].unique())
            print(f"  {len(all_trips)} trips total. First 10: {all_trips[:10]}")
            sys.exit(1)

        print(f"\n{'='*70}")
        print(f"PREDICTIONS for {tk} (from checkpoint)")
        print(f"{'='*70}")
        cols = ["trip_key", "segment", "predicted_mode", "confidence"]
        if "google_activity_raw" in trip_preds.columns:
            cols += ["google_activity_raw", "google_label"]
        print(trip_preds[cols].to_string(index=False))
    else:
        print(f"No predictions checkpoint at {preds_path}")

    # ── Load GPS and extract features ──
    gps_path = ckpt / "gps_filtered.parquet"
    if not gps_path.exists():
        gps_path = ckpt / "gps_infostop.parquet"
    if not gps_path.exists():
        print(f"\nNo GPS data found in {ckpt}/")
        sys.exit(1)

    print(f"\nLoading GPS from {gps_path}...")
    gps_all = pd.read_parquet(gps_path)
    gps_trip = gps_all[gps_all["trip_key"] == tk].copy()
    print(f"  GPS points for {tk}: {len(gps_trip)}")

    if len(gps_trip) == 0:
        print("ERROR: No GPS points for this trip")
        sys.exit(1)

    # Show GPS summary
    print(f"\n{'='*70}")
    print(f"GPS SUMMARY for {tk}")
    print(f"{'='*70}")
    print(f"  Duration: {gps_trip['timestamp'].min()} → {gps_trip['timestamp'].max()}")
    dur_s = (gps_trip["timestamp"].max() - gps_trip["timestamp"].min()).total_seconds()
    print(f"  Duration: {dur_s:.0f}s = {dur_s/60:.1f}min")
    print(f"  Lat: {gps_trip['latitude'].min():.5f} → {gps_trip['latitude'].max():.5f}")
    print(f"  Lon: {gps_trip['longitude'].min():.5f} → {gps_trip['longitude'].max():.5f}")

    if "speed_kmh" in gps_trip.columns:
        print(f"  Speed (km/h): median={gps_trip['speed_kmh'].median():.1f}, "
              f"max={gps_trip['speed_kmh'].max():.1f}, "
              f"mean={gps_trip['speed_kmh'].mean():.1f}")

    # ── Extract features via model's pipeline ──
    print(f"\nExtracting features via model pipeline...")
    try:
        proba_df = model.predict_proba(gps_trip, segment=True)
        seg_gps = model.segmented_gps()

        # Get features — re-extract to access the feature matrix
        cfg = model.config
        prepared = model._prepare_predict_gps(gps_trip)
        features_df = model._extract_segmented_features(prepared, cfg)
    except Exception as e:
        print(f"  Feature extraction failed: {e}")
        import traceback
        traceback.print_exc()
        print("  Falling back to prediction-only analysis")
        features_df = None

    if features_df is not None and len(features_df) > 0:
        X = features_df.reindex(columns=feature_list, fill_value=0)

        print(f"\n{'='*70}")
        print(f"FEATURE VALUES (per segment)")
        print(f"{'='*70}")

        for _, row in features_df.iterrows():
            seg = row.get("segment", 0)
            print(f"\n--- Segment {seg} ---")

            x_row = X.loc[row.name]
            # Show non-zero features sorted by absolute value
            nonzero = x_row[x_row != 0].sort_values(key=abs, ascending=False)
            print(f"  Non-zero features: {len(nonzero)} / {len(feature_list)}")
            print(f"  Top features by value:")
            for feat, val in nonzero.head(20).items():
                print(f"    {feat:45s} = {val:12.4f}")

        # ── Feature contributions (XGBoost SHAP) ──
        print(f"\n{'='*70}")
        print(f"FEATURE CONTRIBUTIONS (what pushed the prediction)")
        print(f"{'='*70}")

        try:
            booster = model._model.get_booster()
            import xgboost as xgb
            dmat = xgb.DMatrix(X, feature_names=feature_list)
            contribs = booster.predict(dmat, pred_contribs=True)
            # contribs shape: (n_samples, n_classes, n_features+1)
            # last column is bias

            for i, (_, row) in enumerate(features_df.iterrows()):
                seg = row.get("segment", 0)
                pred_mode = proba_df.iloc[i][classes].idxmax()
                pred_conf = proba_df.iloc[i][classes].max()
                pred_class_idx = classes.index(pred_mode)

                print(f"\n--- Segment {seg}: predicted={pred_mode} (conf={pred_conf:.3f}) ---")

                # Show probabilities for all classes
                print(f"  Class probabilities:")
                for cls in classes:
                    p = proba_df.iloc[i][cls]
                    marker = " ◄" if cls == pred_mode else ""
                    print(f"    {cls:15s}: {p:.4f}{marker}")

                # contribs for this sample
                if contribs.ndim == 3:
                    # Multi-class: shape (n_samples, n_classes, n_features+1)
                    sample_contribs = contribs[i]  # (n_classes, n_features+1)
                    bias = sample_contribs[:, -1]
                    feat_contribs = sample_contribs[:, :-1]  # (n_classes, n_features)

                    # For the predicted class, show top contributing features
                    pc = feat_contribs[pred_class_idx]
                    top_idx = np.argsort(np.abs(pc))[::-1][:args.top]

                    print(f"\n  Top {args.top} features pushing toward {pred_mode}:")
                    print(f"    {'Feature':45s} {'Contribution':>12s} {'Value':>12s}")
                    print(f"    {'-'*45} {'-'*12} {'-'*12}")
                    for j in top_idx:
                        fname = feature_list[j]
                        c = pc[j]
                        v = X.iloc[i, j]
                        direction = "↑" if c > 0 else "↓"
                        print(f"    {fname:45s} {c:+12.4f} {direction} {v:12.4f}")

                    # Also show what other classes were competing
                    runner_up_idx = np.argsort([proba_df.iloc[i][c] for c in classes])[-2]
                    runner_up = classes[runner_up_idx]
                    rc = feat_contribs[runner_up_idx]
                    top_ru = np.argsort(np.abs(rc))[::-1][:args.top]

                    print(f"\n  Top {args.top} features pushing toward runner-up {runner_up}:")
                    print(f"    {'Feature':45s} {'Contribution':>12s} {'Value':>12s}")
                    print(f"    {'-'*45} {'-'*12} {'-'*12}")
                    for j in top_ru:
                        fname = feature_list[j]
                        c = rc[j]
                        v = X.iloc[i, j]
                        direction = "↑" if c > 0 else "↓"
                        print(f"    {fname:45s} {c:+12.4f} {direction} {v:12.4f}")

                else:
                    # Binary or single-output
                    sample_c = contribs[i]
                    bias = sample_c[-1]
                    fc = sample_c[:-1]
                    top_idx = np.argsort(np.abs(fc))[::-1][:args.top]
                    print(f"\n  Top contributing features:")
                    for j in top_idx:
                        fname = feature_list[j]
                        print(f"    {fname:45s} {fc[j]:+.4f}  (value={X.iloc[i, j]:.4f})")

        except Exception as e:
            print(f"\n  Could not compute feature contributions: {e}")
            import traceback
            traceback.print_exc()

        # ── Show segment GPS stats ──
        if seg_gps is not None and len(seg_gps) > 0:
            print(f"\n{'='*70}")
            print(f"SEGMENT GPS DETAILS")
            print(f"{'='*70}")
            trip_seg = seg_gps[seg_gps["trip_key"] == tk]
            for seg_id in sorted(trip_seg["segment"].unique()):
                sg = trip_seg[trip_seg["segment"] == seg_id]
                dur = (sg["timestamp"].max() - sg["timestamp"].min()).total_seconds()
                print(f"\n  Segment {seg_id}: {len(sg)} points, {dur:.0f}s = {dur/60:.1f}min")
                if "speed_kmh" in sg.columns:
                    print(f"    Speed: median={sg['speed_kmh'].median():.1f}, "
                          f"max={sg['speed_kmh'].max():.1f} km/h")
                # Spatial extent
                from math import radians, sin, cos, sqrt, atan2
                lat1, lat2 = radians(sg["latitude"].min()), radians(sg["latitude"].max())
                lon1, lon2 = radians(sg["longitude"].min()), radians(sg["longitude"].max())
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
                extent_m = 2 * 6371000 * atan2(sqrt(a), sqrt(1-a))
                print(f"    Spatial extent: ~{extent_m:.0f}m")


if __name__ == "__main__":
    main()
