"""Predict transport modes for large-scale Copenhagen GPS data.

Pipeline per user_group file:
  1. For each aid: run infostop → label points as stop/move
  2. Extract move segments as trips
  3. Run modedetect on trips → predicted_mode per segment
  4. Output: one parquet per input file with all GPS points tagged

Input:  parquet files with columns: aid, latitude, longitude, t
Output: parquet files with added columns: trip_id, state, predicted_mode, segment, confidence, stop_id

Usage:
    python predict_copenhagen.py \
        --input-dir /path/to/gps_data/ \
        --model checkpoints/modedetect_model.zip \
        --output-dir /path/to/output/ \
        --gtfs-dir /path/to/copenhagen_gtfs/ \
        --osm-dir /path/to/copenhagen_osm_routes/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import infostop
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict_cph")


# ── Infostop stop/move detection ─────────────────────────────────────

def detect_stops_and_trips(
    df: pd.DataFrame,
    r1: float = 30.0,
    min_staying_time: float = 300.0,
    min_trip_points: int = 10,
    min_trip_duration_s: float = 180.0,
    gap_max_s: float = 300.0,
    max_range_threshold_m: float = 150.0,
) -> pd.DataFrame:
    """Run infostop on a single user's GPS data.

    Tags every point with:
      - state: "stop" or "move"
      - stop_id: infostop location ID (for stops), NaN for moves
      - trip_id: sequential trip index (for moves), NaN for stops
    """
    df = df.sort_values("t").reset_index(drop=True)

    # Remove invalid coordinates
    valid = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["latitude"].notna()
        & df["longitude"].notna()
        & ~((df["latitude"] == 0) & (df["longitude"] == 0))
    )
    if (~valid).any():
        df = df[valid].reset_index(drop=True)

    if len(df) < 2:
        df["state"] = "unknown"
        df["stop_id"] = np.nan
        df["trip_id"] = np.nan
        return df

    # Prepare infostop input: [lat, lon, timestamp_seconds]
    ts_seconds = (df["t"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    coords = np.column_stack([
        df["latitude"].values,
        df["longitude"].values,
        ts_seconds.values,
    ])

    model = infostop.Infostop(
        r1=r1,
        r2=r1,
        min_staying_time=min_staying_time,
        min_size=2,
        distance_metric="haversine",
    )
    labels = model.fit_predict(coords)

    # labels: -1 = moving, >=0 = stop location ID
    df["_infostop_label"] = labels
    df["state"] = np.where(labels >= 0, "stop", "move")
    df["stop_id"] = np.where(labels >= 0, labels, np.nan)

    # Assign trip IDs to contiguous blocks of moving points,
    # splitting on time gaps within moving segments.
    is_moving = labels == -1
    dt = df["t"].diff().dt.total_seconds().fillna(0)
    is_time_gap = dt > gap_max_s

    # Trip boundary: start of a moving block, or time gap within moving
    boundary = (is_moving & ~np.roll(is_moving, 1)) | (is_moving & is_time_gap)
    if len(boundary) > 0:
        boundary.iloc[0] = is_moving.iloc[0] if isinstance(is_moving, pd.Series) else is_moving[0]
    raw_trip_id = boundary.cumsum()

    # Only assign trip_id to moving points
    df["trip_id"] = np.where(is_moving, raw_trip_id, np.nan)

    # Mark trips that are too short/brief/stationary as unfilterable
    if is_moving.any():
        move_df = df[is_moving]
        trip_stats = move_df.groupby("trip_id").agg(
            n_points=("t", "count"),
            duration=("t", lambda s: (s.max() - s.min()).total_seconds()),
        )

        # Max range: furthest point from centroid
        centroids = move_df.groupby("trip_id").agg(
            lat_mean=("latitude", "mean"),
            lon_mean=("longitude", "mean"),
        )
        merged = move_df[["trip_id", "latitude", "longitude"]].merge(
            centroids, on="trip_id", how="left",
        )
        merged["_dist"] = _haversine_m(
            merged["latitude"].values, merged["longitude"].values,
            merged["lat_mean"].values, merged["lon_mean"].values,
        )
        max_range = merged.groupby("trip_id")["_dist"].max()
        trip_stats["max_range_m"] = max_range

        # Filter: trips that don't meet criteria keep trip_id but won't be classified
        too_short = (
            (trip_stats["n_points"] < min_trip_points)
            | (trip_stats["duration"] < min_trip_duration_s)
            | (trip_stats["max_range_m"] < max_range_threshold_m)
        )
        short_trip_ids = set(trip_stats[too_short].index)
        if short_trip_ids:
            df.loc[df["trip_id"].isin(short_trip_ids), "state"] = "move_short"

    # Renumber trip_ids to be sequential (0, 1, 2, ...)
    valid_trips = df.loc[df["state"] == "move", "trip_id"].unique()
    if len(valid_trips) > 0:
        trip_remap = {old: new for new, old in enumerate(sorted(valid_trips))}
        df["trip_id"] = df["trip_id"].map(trip_remap)
    # move_short points keep NaN trip_id
    df.loc[df["state"] == "move_short", "trip_id"] = np.nan

    df.drop(columns=["_infostop_label"], inplace=True)
    return df


def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ── Main pipeline ────────────────────────────────────────────────────

def process_file(
    input_path: Path,
    model,
    output_dir: Path,
):
    """Process one user_group parquet file end-to-end."""
    logger.info("Processing %s ...", input_path.name)
    t0 = time.time()

    df = pd.read_parquet(input_path)
    df["t"] = pd.to_datetime(df["t"])
    logger.info("  Loaded %d points, %d users", len(df), df["aid"].nunique())

    # Step 1: infostop per user
    all_users = []
    for aid, user_df in df.groupby("aid", sort=False):
        user_df = user_df.copy()
        tagged = detect_stops_and_trips(user_df)
        all_users.append(tagged)

    df = pd.concat(all_users, ignore_index=True)

    n_stops = (df["state"] == "stop").sum()
    n_moves = (df["state"] == "move").sum()
    n_short = (df["state"] == "move_short").sum()
    n_trips = df.loc[df["state"] == "move", "trip_id"].nunique()
    logger.info("  Infostop: %d stop pts, %d move pts (%d trips), %d short-move pts",
                n_stops, n_moves, n_trips, n_short)

    # Initialize output columns
    df["predicted_mode"] = np.nan
    df["segment"] = np.nan
    df["confidence"] = np.nan

    # Step 2: prepare trips for modedetect
    move_mask = df["state"] == "move"
    if move_mask.any() and n_trips > 0:
        trips_df = df[move_mask].copy()

        # Build trip_key: "{aid}_trip_{trip_id}"
        trips_df["trip_key"] = (
            trips_df["aid"].astype(str) + "_trip_" + trips_df["trip_id"].astype(int).astype(str)
        )

        # Rename columns for modedetect
        gps_for_model = trips_df.rename(columns={
            "t": "timestamp",
        })[["trip_key", "timestamp", "latitude", "longitude"]].copy()

        # Add speed column if available, otherwise modedetect computes from coords
        # (modedetect expects col_speed_kmh=None to auto-compute)

        # Step 3: predict
        logger.info("  Running modedetect on %d trips (%d points)...",
                     n_trips, len(gps_for_model))
        try:
            proba = model.predict_proba(gps_for_model, segment=True)
            proba_cols = [c for c in proba.columns if c not in ("trip_key", "segment")]
            proba["predicted_mode"] = proba[proba_cols].idxmax(axis=1)
            proba["confidence"] = proba[proba_cols].max(axis=1)

            # Get segmented GPS to recover segment assignments
            seg_gps = model.segmented_gps()

            # Map predictions back to original points via trip_key + segment
            seg_gps = seg_gps[["trip_key", "timestamp", "segment"]].copy()
            seg_preds = seg_gps.merge(
                proba[["trip_key", "segment", "predicted_mode", "confidence"]],
                on=["trip_key", "segment"],
                how="left",
            )

            # Merge back into trips_df by trip_key + timestamp
            trips_df["timestamp"] = trips_df["t"]
            trips_df = trips_df.merge(
                seg_preds[["trip_key", "timestamp", "segment", "predicted_mode", "confidence"]],
                on=["trip_key", "timestamp"],
                how="left",
                suffixes=("", "_pred"),
            )

            # Write predictions back to main df
            df.loc[move_mask, "predicted_mode"] = trips_df["predicted_mode"].values
            df.loc[move_mask, "segment"] = trips_df["segment"].values
            df.loc[move_mask, "confidence"] = trips_df["confidence"].values

            n_classified = trips_df["predicted_mode"].notna().sum()
            logger.info("  Classified %d/%d move points", n_classified, move_mask.sum())

            # Log mode distribution
            mode_counts = trips_df["predicted_mode"].value_counts()
            for mode, count in mode_counts.items():
                logger.info("    %s: %d points", mode, count)

        except Exception as e:
            logger.error("  Prediction failed: %s", e)
            import traceback
            traceback.print_exc()

    # Step 4: save output
    # Keep original columns + new ones
    out_cols = ["aid", "latitude", "longitude", "t",
                "state", "stop_id", "trip_id", "segment", "predicted_mode", "confidence"]
    # Keep any extra columns from the input
    extra_cols = [c for c in df.columns if c not in out_cols and c not in ("trip_key", "timestamp")]
    out_df = df[out_cols + extra_cols]

    output_path = output_dir / input_path.name
    out_df.to_parquet(output_path, index=False)
    elapsed = time.time() - t0
    logger.info("  Saved %s (%d rows, %.1fs)", output_path.name, len(out_df), elapsed)

    return len(out_df), n_trips


def main():
    parser = argparse.ArgumentParser(
        description="Predict transport modes for Copenhagen GPS data",
    )
    parser.add_argument("--input-dir", required=True, help="Directory with input parquet files")
    parser.add_argument("--model", required=True, help="Path to trained modedetect model .zip")
    parser.add_argument("--output-dir", required=True, help="Directory for output parquet files")
    parser.add_argument("--gtfs-dir", default=None, help="Path to Copenhagen GTFS directory")
    parser.add_argument("--osm-dir", default=None, help="Path to Copenhagen OSM routes directory")
    parser.add_argument("--pattern", default="*.parquet", help="Glob pattern for input files (default: *.parquet)")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel workers for modedetect (default: 1)")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N files (for testing)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(input_dir.glob(args.pattern))
    if args.limit:
        input_files = input_files[:args.limit]

    if not input_files:
        print(f"No files matching '{args.pattern}' in {input_dir}")
        sys.exit(1)

    logger.info("Found %d input files", len(input_files))

    # Skip files that already have output
    todo = [f for f in input_files if not (output_dir / f.name).exists()]
    logger.info("  %d already processed, %d to do", len(input_files) - len(todo), len(todo))

    if not todo:
        logger.info("All files already processed. Use a different --output-dir to re-run.")
        return

    # Load model once
    from modedetect import ModeDetector, ModeDetectConfig

    logger.info("Loading model: %s", args.model)
    model = ModeDetector.load(args.model)

    # Configure for Copenhagen data
    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None  # compute from coordinates
    model.config.n_jobs = args.n_jobs

    if args.gtfs_dir and Path(args.gtfs_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": Path(args.gtfs_dir)}
        )
        logger.info("GTFS configured: %s", args.gtfs_dir)

    if args.osm_dir and Path(args.osm_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(args.osm_dir)}
        )
        logger.info("OSM routes configured: %s", args.osm_dir)

    logger.info("Model: %d features, classes: %s",
                len(model._feature_list), list(model._encoder.classes_))

    # Process files
    total_points = 0
    total_trips = 0
    t_start = time.time()

    for i, input_path in enumerate(todo):
        logger.info("[%d/%d] %s", i + 1, len(todo), input_path.name)
        n_pts, n_trips = process_file(input_path, model, output_dir)
        total_points += n_pts
        total_trips += n_trips

    elapsed = time.time() - t_start
    logger.info("Done: %d files, %d points, %d trips in %.0fs",
                len(todo), total_points, total_trips, elapsed)


if __name__ == "__main__":
    main()
