"""Predict transport modes for large-scale Copenhagen GPS data.

Pipeline per month:
  1. Load all csv.gz files for the month
  2. For each user (aid): run infostop → label points as stop/move
  3. GPS cleaning: spike fix + temporal thinning
  4. Run modedetect on trips → predicted_mode per segment
  5. Output: one parquet per month with all GPS points tagged

Input:  /data/COLINE_data/copenhague/{year}/{month}/{day}/location-*.csv.gz
Output: parquet files with added columns: trip_id, state, predicted_mode, segment, confidence, stop_id

Usage:
    python predict_copenhagen.py \
        --data-dir /data/COLINE_data/copenhague/ \
        --model models/netmob25_modedetect.zip \
        --output-dir /path/to/output/ \
        --gtfs-dir data_copenhagen/gtfs_historical \
        --osm-dir data_copenhagen/osm_routes \
        --n-workers 4 --n-infostop-workers 8
"""

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict_cph")

# Columns to keep from the CSV (saves memory)
USE_COLS = ["timestamp", "aid", "latitude", "longitude", "horizontal_accuracy"]


# ── Data loading ──────────────────────────────────────────────────────


def load_month(data_dir: Path, year: int, month: int, max_acc: float = 10.0) -> pd.DataFrame:
    """Load all csv.gz files for a given year/month, filtered by accuracy."""
    month_dir = data_dir / str(year) / f"{month:02d}"
    if not month_dir.exists():
        logger.warning("Directory not found: %s", month_dir)
        return pd.DataFrame()

    files = sorted(month_dir.rglob("location-*.csv.gz"))
    if not files:
        logger.warning("No csv.gz files in %s", month_dir)
        return pd.DataFrame()

    logger.info("Loading %d files from %s/%02d ...", len(files), year, month)

    chunks = []
    for f in tqdm(files, desc=f"Loading {year}/{month:02d}", unit="file"):
        try:
            df = pd.read_csv(f, compression="gzip", sep="\t",
                             usecols=USE_COLS, dtype={"aid": str})
            chunks.append(df)
        except Exception as e:
            logger.warning("Failed to read %s: %s", f.name, e)

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)

    # Column mapping
    df = df.rename(columns={
        "timestamp": "t",
        "horizontal_accuracy": "accuracy",
    })
    df["t"] = pd.to_datetime(df["t"], unit="s", errors="coerce")
    df = df.dropna(subset=["t", "latitude", "longitude"])

    n_before = len(df)
    df = df[df["accuracy"] <= max_acc].reset_index(drop=True)
    logger.info("  Loaded %d points → %d after acc<=%g, %d users",
                n_before, len(df), max_acc, df["aid"].nunique())
    return df


# ── GTFS selection by time period ─────────────────────────────────────


def select_gtfs_dir(gtfs_base: Path, year: int, month: int) -> Path | None:
    """Select the right GTFS subdirectory for a given year/month.

    Uses manifest.json if available, otherwise picks the period directory
    whose date range covers the target month.
    """
    if gtfs_base is None:
        return None

    manifest_path = gtfs_base / "manifest.json"

    # If there's no manifest, check for period subdirectories or use the base dir
    if not manifest_path.exists():
        # Check if gtfs_base itself contains zips (non-historical setup)
        if list(gtfs_base.glob("*.zip")):
            return gtfs_base
        return None

    with open(manifest_path) as f:
        manifest = json.load(f)

    target = date(year, month, 1)
    best_dir = None
    best_distance = None

    for feed in manifest.get("feeds", []):
        for v in feed.get("versions", []):
            try:
                p_start = date.fromisoformat(v["period_start"])
                p_end = date.fromisoformat(v["period_end"])
            except (KeyError, ValueError):
                continue

            if p_start <= target <= p_end:
                # Exact match — use this period's directory
                period_dir = gtfs_base / v["period"].split("/")[0]
                if period_dir.exists():
                    return period_dir

            # Track closest if no exact match
            mid = p_start + (p_end - p_start) / 2
            dist = abs((target - mid).days)
            if best_distance is None or dist < best_distance:
                best_distance = dist
                period_label = v["period"].split("/")[0]
                best_dir = gtfs_base / period_label

    if best_dir and best_dir.exists():
        return best_dir

    # Fallback: use base dir if it has zips
    if list(gtfs_base.glob("*.zip")):
        return gtfs_base
    return None


# ── Infostop stop/move detection ─────────────────────────────────────


def detect_stops_single_user(
    user_df: pd.DataFrame,
    r1: float = 30.0,
    min_staying_time: float = 300.0,
    min_trip_points: int = 10,
    min_trip_duration_s: float = 180.0,
    gap_max_s: float = 300.0,
    max_range_threshold_m: float = 150.0,
) -> pd.DataFrame:
    """Run infostop on a single user's GPS data.

    Tags every point with:
      - state: "stop" or "move" or "move_short"
      - stop_id: infostop location ID (for stops), NaN for moves
      - trip_id: sequential trip index (for moves), NaN for stops
    """
    import infostop

    user_df = user_df.sort_values("t").reset_index(drop=True)

    # Remove invalid coordinates
    valid = (
        user_df["latitude"].between(-90, 90)
        & user_df["longitude"].between(-180, 180)
        & user_df["latitude"].notna()
        & user_df["longitude"].notna()
        & ~((user_df["latitude"] == 0) & (user_df["longitude"] == 0))
    )
    if (~valid).any():
        user_df = user_df[valid].reset_index(drop=True)

    if len(user_df) < 2:
        user_df["state"] = "unknown"
        user_df["stop_id"] = np.nan
        user_df["trip_id"] = np.nan
        return user_df

    # Prepare infostop input: [lat, lon, timestamp_seconds]
    ts_seconds = (user_df["t"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    coords = np.column_stack([
        user_df["latitude"].values,
        user_df["longitude"].values,
        ts_seconds.values,
    ])

    try:
        model = infostop.Infostop(
            r1=r1, r2=r1,
            min_staying_time=min_staying_time,
            min_size=2,
            distance_metric="haversine",
        )
        labels = model.fit_predict(coords)
    except Exception:
        user_df["state"] = "unknown"
        user_df["stop_id"] = np.nan
        user_df["trip_id"] = np.nan
        return user_df

    # labels: -1 = moving, >=0 = stop location ID
    user_df["state"] = np.where(labels >= 0, "stop", "move")
    user_df["stop_id"] = np.where(labels >= 0, labels, np.nan)

    # Assign trip IDs to contiguous blocks of moving points
    is_moving = labels == -1
    dt = user_df["t"].diff().dt.total_seconds().fillna(0)
    is_time_gap = dt > gap_max_s
    boundary = (is_moving & ~np.roll(is_moving, 1)) | (is_moving & is_time_gap)
    if len(boundary) > 0:
        boundary.iloc[0] = is_moving.iloc[0] if isinstance(is_moving, pd.Series) else is_moving[0]
    raw_trip_id = boundary.cumsum()
    user_df["trip_id"] = np.where(is_moving, raw_trip_id, np.nan)

    # Filter trips that are too short/brief/stationary
    if is_moving.any():
        move_df = user_df[is_moving]
        trip_stats = move_df.groupby("trip_id").agg(
            n_points=("t", "count"),
            duration=("t", lambda s: (s.max() - s.min()).total_seconds()),
        )
        centroids = move_df.groupby("trip_id").agg(
            lat_mean=("latitude", "mean"), lon_mean=("longitude", "mean"),
        )
        merged = move_df[["trip_id", "latitude", "longitude"]].merge(
            centroids, on="trip_id", how="left",
        )
        merged["_dist"] = _haversine_m(
            merged["latitude"].values, merged["longitude"].values,
            merged["lat_mean"].values, merged["lon_mean"].values,
        )
        trip_stats["max_range_m"] = merged.groupby("trip_id")["_dist"].max()

        too_short = (
            (trip_stats["n_points"] < min_trip_points)
            | (trip_stats["duration"] < min_trip_duration_s)
            | (trip_stats["max_range_m"] < max_range_threshold_m)
        )
        short_trip_ids = set(trip_stats[too_short].index)
        if short_trip_ids:
            user_df.loc[user_df["trip_id"].isin(short_trip_ids), "state"] = "move_short"

    # Renumber trip_ids to be sequential
    valid_trips = user_df.loc[user_df["state"] == "move", "trip_id"].unique()
    if len(valid_trips) > 0:
        trip_remap = {old: new for new, old in enumerate(sorted(valid_trips))}
        user_df["trip_id"] = user_df["trip_id"].map(trip_remap)
    user_df.loc[user_df["state"] == "move_short", "trip_id"] = np.nan

    return user_df


def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ── GPS cleaning ─────────────────────────────────────────────────────


def fix_zigzag(df: pd.DataFrame, angle_threshold: float = 150,
               min_dist_m: float = 10, max_passes: int = 10) -> pd.DataFrame:
    """Remove zigzag points caused by interleaved data streams with offset clocks.

    A point B is a zigzag if the bearing from A→B reverses relative to B→C
    (angle > angle_threshold) AND the detour is at least min_dist_m.
    Runs iteratively until stable.
    """
    from modedetect._geo import haversine_m as _hav

    total_removed = 0
    results = []
    for tk, grp in df.groupby("trip_key"):
        grp = grp.sort_values("timestamp")
        idx = grp.index.values
        lats = grp["latitude"].values.copy()
        lons = grp["longitude"].values.copy()

        for _pass in range(max_passes):
            n = len(lats)
            if n < 3:
                break

            dlat = np.radians(lats[1:] - lats[:-1])
            dlon = np.radians(lons[1:] - lons[:-1])
            lat1r = np.radians(lats[:-1])
            lat2r = np.radians(lats[1:])
            x = np.sin(dlon) * np.cos(lat2r)
            y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
            bearings = np.degrees(np.arctan2(x, y)) % 360

            if len(bearings) < 2:
                break
            delta = np.abs(bearings[1:] - bearings[:-1])
            delta = np.minimum(delta, 360 - delta)

            dists_ab = _hav(lats[:-2], lons[:-2], lats[1:-1], lons[1:-1])
            dists_bc = _hav(lats[1:-1], lons[1:-1], lats[2:], lons[2:])

            zigzag = (delta > angle_threshold) & (dists_ab > min_dist_m) & (dists_bc > min_dist_m)

            if not zigzag.any():
                break

            keep = np.ones(n, dtype=bool)
            i = 0
            while i < len(zigzag):
                if zigzag[i]:
                    keep[i + 1] = False
                    i += 2
                else:
                    i += 1

            n_remove = (~keep).sum()
            total_removed += n_remove
            idx = idx[keep]
            lats = lats[keep]
            lons = lons[keep]

            if n_remove == 0:
                break

        results.append(grp.loc[idx])

    result = pd.concat(results)
    if total_removed > 0:
        logger.info("Zigzag fix: removed %d points (%.1f%%)",
                    total_removed, 100 * total_removed / len(df))
    return result


def fix_gps_spikes(df: pd.DataFrame,
                   detour_ratio: float = 2.5,
                   min_detour_m: float = 50.0) -> pd.DataFrame:
    """Fix GPS spikes by interpolating coordinates. See predict_google_timeline.py."""
    from modedetect._geo import haversine_m as _hav

    total_fixed = 0
    trips_with_fixes = 0
    results = []
    for tk, grp in df.groupby("trip_key"):
        grp = grp.sort_values("timestamp")
        n = len(grp)
        if n < 4:
            results.append(grp)
            continue

        lats = grp["latitude"].values.copy()
        lons = grp["longitude"].values.copy()
        ts = grp["timestamp"].values
        trip_fixed = 0

        # Endpoint spikes
        all_dists = _hav(lats[:-1], lons[:-1], lats[1:], lons[1:])
        med_dist = np.median(all_dists) if len(all_dists) > 0 else 0
        endpoint_threshold = max(med_dist * detour_ratio, min_detour_m)
        if len(all_dists) > 0 and all_dists[-1] > endpoint_threshold:
            lats[-1], lons[-1] = lats[-2], lons[-2]
            trip_fixed += 1
        if len(all_dists) > 0 and all_dists[0] > endpoint_threshold:
            lats[0], lons[0] = lats[1], lons[1]
            trip_fixed += 1

        # Interior spikes (iterate up to 3 times)
        for _ in range(3):
            n_fixed = 0
            for i in range(1, n - 1):
                d_ab = _hav(np.array([lats[i-1]]), np.array([lons[i-1]]),
                            np.array([lats[i]]), np.array([lons[i]]))[0]
                d_bc = _hav(np.array([lats[i]]), np.array([lons[i]]),
                            np.array([lats[i+1]]), np.array([lons[i+1]]))[0]
                d_ac = _hav(np.array([lats[i-1]]), np.array([lons[i-1]]),
                            np.array([lats[i+1]]), np.array([lons[i+1]]))[0]
                detour = d_ab + d_bc - d_ac
                is_spike = (detour > min_detour_m and
                            (d_ac < 1.0 or (d_ab + d_bc) / d_ac > detour_ratio))
                if is_spike:
                    dt_before = max((ts[i].astype("int64") - ts[i-1].astype("int64")) / 1e9, 1e-3)
                    dt_after = max((ts[i+1].astype("int64") - ts[i].astype("int64")) / 1e9, 1e-3)
                    w = dt_before / (dt_before + dt_after)
                    lats[i] = lats[i-1] + w * (lats[i+1] - lats[i-1])
                    lons[i] = lons[i-1] + w * (lons[i+1] - lons[i-1])
                    n_fixed += 1
            if n_fixed == 0:
                break
            trip_fixed += n_fixed

        if trip_fixed > 0:
            trips_with_fixes += 1
            total_fixed += trip_fixed
        grp = grp.copy()
        grp["latitude"] = lats
        grp["longitude"] = lons
        results.append(grp)

    result = pd.concat(results)
    logger.info("GPS spike fix: %d points interpolated in %d/%d trips",
                total_fixed, trips_with_fixes, df["trip_key"].nunique())
    return result


def thin_subsecond_points(df: pd.DataFrame,
                          min_interval_s: float = 5.0) -> pd.DataFrame:
    """Remove GPS points that are too close in time."""
    has_acc = "accuracy" in df.columns
    drop_indices = set()

    for _tk, grp in df.groupby("trip_key"):
        grp = grp.sort_values("timestamp")
        idx = grp.index.values
        ts = grp["timestamp"].values
        acc = grp["accuracy"].values if has_acc else None

        i = 0
        while i < len(idx) - 1:
            dt = (ts[i + 1] - ts[i]) / np.timedelta64(1, "s")
            if dt < min_interval_s:
                if acc is not None:
                    drop = i if acc[i] > acc[i + 1] else i + 1
                else:
                    drop = i + 1
                drop_indices.add(idx[drop])
            i += 1

    if drop_indices:
        logger.info("Temporal thinning: dropped %d points (%.1f%%)",
                    len(drop_indices), 100 * len(drop_indices) / len(df))
        return df.drop(index=drop_indices)
    return df


# ── Main pipeline ────────────────────────────────────────────────────


def process_month(
    year: int, month: int,
    data_dir: Path, model_path: Path, output_dir: Path,
    gtfs_base: Path | None, osm_dir: Path | None,
    n_infostop_workers: int = 4,
    max_acc: float = 10.0,
) -> tuple[int, int]:
    """Process one month of GPS data end-to-end.

    Automatically resumes from the latest available checkpoint:
      ckpt2 exists → skip to prediction
      ckpt1 exists → skip to GPS cleaning
      neither      → start from raw data

    Delete a checkpoint to force re-running from that stage onward.
    """
    t0 = time.time()
    out_path = output_dir / f"copenhagen_{year}_{month:02d}.parquet"
    ckpt_dir = Path("/work/lauale/copenhagen_infostop")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt1_path = ckpt_dir / f"ckpt1_infostop_{year}_{month:02d}.parquet"
    ckpt2_path = ckpt_dir / f"ckpt2_cleaned_{year}_{month:02d}.parquet"

    # ── Determine where to resume from ────────────────────────────────
    if ckpt2_path.exists():
        logger.info("  Resuming from ckpt2 (cleaned trips): %s", ckpt2_path.name)
        trips_df = pd.read_parquet(ckpt2_path)
        n_trips_after = trips_df["trip_key"].nunique()
        logger.info("  Loaded %d cleaned trips (%d points)", n_trips_after, len(trips_df))

        # Load ckpt1 for final output merge (stop + move_short points)
        if ckpt1_path.exists():
            df = pd.read_parquet(ckpt1_path)
            df["predicted_mode"] = pd.array([pd.NA] * len(df), dtype="string")
            df["segment"] = np.nan
            df["confidence"] = np.nan
        else:
            logger.warning("  ckpt1 not found — output will contain only move points")
            df = None

    elif ckpt1_path.exists():
        logger.info("  Resuming from ckpt1 (infostop): %s", ckpt1_path.name)
        df = pd.read_parquet(ckpt1_path)
        df["predicted_mode"] = pd.array([pd.NA] * len(df), dtype="string")
        df["segment"] = np.nan
        df["confidence"] = np.nan

        move_mask = df["state"] == "move"
        n_trips = df.loc[move_mask, "trip_id"].nunique() if move_mask.any() else 0
        if not move_mask.any() or n_trips == 0:
            df.to_parquet(out_path, index=False)
            logger.info("  No trips — saved empty result")
            return len(df), 0

        trips_df = df[move_mask].copy()
        trips_df["trip_key"] = (
            trips_df["aid"].astype(str) + "_trip_" + trips_df["trip_id"].astype(int).astype(str)
        )
        trips_df["timestamp"] = trips_df["t"]

        # GPS cleaning
        trips_df = fix_zigzag(trips_df)
        trips_df = fix_gps_spikes(trips_df)
        trips_df = thin_subsecond_points(trips_df, min_interval_s=5.0)

        # Recheck stationary trips after spike fix
        for tk, grp in tqdm(trips_df.groupby("trip_key"), desc="Stationary check", unit="trip"):
            lats, lons = grp["latitude"].values, grp["longitude"].values
            centroid_lat, centroid_lon = lats.mean(), lons.mean()
            dists = _haversine_m(lats, lons,
                                 np.full_like(lats, centroid_lat),
                                 np.full_like(lons, centroid_lon))
            if dists.max() < 150:
                trips_df.loc[grp.index, "_drop"] = True

        if "_drop" in trips_df.columns:
            n_drop = trips_df["_drop"].sum() if trips_df["_drop"].any() else 0
            if n_drop > 0:
                logger.info("  Dropped %d newly-stationary points after spike fix", n_drop)
                trips_df = trips_df[trips_df.get("_drop", False) != True]
            trips_df.drop(columns=["_drop"], errors="ignore", inplace=True)

        n_trips_after = trips_df["trip_key"].nunique()
        logger.info("  Trips after cleaning: %d", n_trips_after)

        # Save checkpoint 2
        trips_df.to_parquet(ckpt2_path, index=False)
        logger.info("  Checkpoint 2 (cleaned trips): %s", ckpt2_path.name)

    else:
        # ── Full pipeline from raw data ───────────────────────────────
        # Step 1: Load data
        df = load_month(data_dir, year, month, max_acc=max_acc)
        if df.empty:
            return 0, 0

        # Step 2: Per-user infostop (parallelized)
        user_groups = [group.copy() for _, group in df.groupby("aid", sort=False)]
        logger.info("Running infostop on %d users (%d workers)...",
                    len(user_groups), n_infostop_workers)

        if n_infostop_workers > 1 and len(user_groups) > 1:
            with ProcessPoolExecutor(max_workers=n_infostop_workers) as pool:
                tagged = list(tqdm(
                    pool.map(detect_stops_single_user, user_groups,
                             chunksize=max(1, len(user_groups) // (n_infostop_workers * 4))),
                    total=len(user_groups), desc="Infostop", unit="user"))
        else:
            tagged = [detect_stops_single_user(g) for g in tqdm(user_groups, desc="Infostop", unit="user")]

        df = pd.concat(tagged, ignore_index=True)

        n_stops = (df["state"] == "stop").sum()
        n_moves = (df["state"] == "move").sum()
        n_short = (df["state"] == "move_short").sum()
        n_trips = df.loc[df["state"] == "move", "trip_id"].nunique()
        logger.info("  Infostop: %d stop, %d move (%d trips), %d short-move",
                    n_stops, n_moves, n_trips, n_short)

        # Save checkpoint 1
        df.to_parquet(ckpt1_path, index=False)
        logger.info("  Checkpoint 1 (infostop): %s", ckpt1_path.name)

        # Initialize output columns
        df["predicted_mode"] = pd.array([pd.NA] * len(df), dtype="string")
        df["segment"] = np.nan
        df["confidence"] = np.nan

        move_mask = df["state"] == "move"
        if not move_mask.any() or n_trips == 0:
            df.to_parquet(out_path, index=False)
            logger.info("  No trips — saved empty result")
            return len(df), 0

        # Step 3: Prepare trips for cleaning and prediction
        trips_df = df[move_mask].copy()
        trips_df["trip_key"] = (
            trips_df["aid"].astype(str) + "_trip_" + trips_df["trip_id"].astype(int).astype(str)
        )
        trips_df["timestamp"] = trips_df["t"]

        # GPS cleaning
        trips_df = fix_zigzag(trips_df)
        trips_df = fix_gps_spikes(trips_df)
        trips_df = thin_subsecond_points(trips_df, min_interval_s=5.0)

        # Recheck stationary trips after spike fix
        for tk, grp in tqdm(trips_df.groupby("trip_key"), desc="Stationary check", unit="trip"):
            lats, lons = grp["latitude"].values, grp["longitude"].values
            centroid_lat, centroid_lon = lats.mean(), lons.mean()
            dists = _haversine_m(lats, lons,
                                 np.full_like(lats, centroid_lat),
                                 np.full_like(lons, centroid_lon))
            if dists.max() < 150:
                trips_df.loc[grp.index, "_drop"] = True

        if "_drop" in trips_df.columns:
            n_drop = trips_df["_drop"].sum() if trips_df["_drop"].any() else 0
            if n_drop > 0:
                logger.info("  Dropped %d newly-stationary points after spike fix", n_drop)
                trips_df = trips_df[trips_df.get("_drop", False) != True]
            trips_df.drop(columns=["_drop"], errors="ignore", inplace=True)

        n_trips_after = trips_df["trip_key"].nunique()
        logger.info("  Trips after cleaning: %d", n_trips_after)

        # Save checkpoint 2
        trips_df.to_parquet(ckpt2_path, index=False)
        logger.info("  Checkpoint 2 (cleaned trips): %s", ckpt2_path.name)

    # Step 4: Load model and predict
    from modedetect import ModeDetector, ModeDetectConfig

    logger.info("  Loading model: %s", model_path.name)
    model = ModeDetector.load(model_path)

    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None
    model.config.postprocess_enabled = True
    model.config.pelt_min_size = 10

    # Select GTFS for this time period
    gtfs_dir = select_gtfs_dir(gtfs_base, year, month)
    if gtfs_dir:
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "gtfs_dir": gtfs_dir}
        )
        logger.info("  GTFS: %s", gtfs_dir)

    if osm_dir and Path(osm_dir).exists():
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(osm_dir)}
        )

    # Predict
    gps_for_model = trips_df[["trip_key", "timestamp", "latitude", "longitude"]].copy()
    logger.info("  Predicting %d trips (%d points)...", n_trips_after, len(gps_for_model))

    try:
        proba = model.predict_proba(gps_for_model, segment=True)
        proba_cols = [c for c in proba.columns if c not in ("trip_key", "segment")]
        proba["predicted_mode"] = proba[proba_cols].idxmax(axis=1)
        proba["confidence"] = proba[proba_cols].max(axis=1)

        seg_gps = model.segmented_gps()
        seg_gps = seg_gps[["trip_key", "timestamp", "segment"]].copy()
        seg_preds = seg_gps.merge(
            proba[["trip_key", "segment", "predicted_mode", "confidence"]],
            on=["trip_key", "segment"], how="left",
        )

        # Make segment numbers unique across gap-split sub-trips.
        # The model splits "aid_trip_5" into "aid_trip_5__0", "aid_trip_5__1",
        # each with segments starting at 0. Without renumbering, they collide
        # in the output (both map back to trip_id=5, segment=0).
        orig_trip = seg_preds["trip_key"].str.replace(r"__\d+$", "", regex=True)
        seg_key = seg_preds["trip_key"].astype(str) + "_s" + seg_preds["segment"].astype(int).astype(str)
        new_seg = pd.Series(np.nan, index=seg_preds.index)
        for _, idx in orig_trip.groupby(orig_trip, sort=False):
            codes, _ = pd.factorize(seg_key.loc[idx.index], sort=False)
            new_seg.loc[idx.index] = codes
        seg_preds["segment"] = new_seg

        # Map back to original df via timestamp.
        pred_map = seg_preds.set_index("timestamp")[
            ["segment", "predicted_mode", "confidence"]
        ]
        pred_map = pred_map[~pred_map.index.duplicated(keep="first")]
        trips_idx = trips_df.set_index("timestamp").index
        matched = pred_map.reindex(trips_idx)

        # Convert to numpy to avoid ArrowStringArray vs float64 dtype clash
        pred_vals = matched["predicted_mode"].to_numpy(dtype=object, na_value=pd.NA)
        seg_vals = matched["segment"].to_numpy(dtype=float)
        conf_vals = matched["confidence"].to_numpy(dtype=float)

        if df is not None:
            # Map predictions back to df (ckpt1) via (aid, timestamp) join.
            # Must scope by aid — timestamp alone causes cross-user leakage
            # because different users share the same second.
            trips_df["_pos"] = np.arange(len(trips_df))
            lookup = trips_df[["aid", "t", "_pos"]].drop_duplicates(
                subset=["aid", "t"], keep="first"
            )
            merged = df[["aid", "t"]].reset_index().merge(
                lookup, on=["aid", "t"], how="left",
            )
            has_match = merged["_pos"].notna().values
            positions = merged["_pos"].values[has_match].astype(int)

            df.loc[has_match, "predicted_mode"] = pred_vals[positions]
            df.loc[has_match, "segment"] = seg_vals[positions]
            df.loc[has_match, "confidence"] = conf_vals[positions]
            trips_df.drop(columns=["_pos"], inplace=True)
        else:
            # No ckpt1 — build output from trips_df directly
            trips_df["predicted_mode"] = pred_vals
            trips_df["segment"] = seg_vals
            trips_df["confidence"] = conf_vals

        n_classified = matched["predicted_mode"].notna().sum()
        logger.info("  Classified %d/%d move points", n_classified, len(trips_df))

        mode_counts = matched["predicted_mode"].value_counts()
        for mode, count in mode_counts.head(7).items():
            logger.info("    %s: %d points", mode, count)

    except Exception as e:
        logger.error("  Prediction failed: %s", e)
        import traceback
        traceback.print_exc()

    # Step 5: Save
    out_cols = ["aid", "latitude", "longitude", "t", "accuracy",
                "state", "stop_id", "trip_id", "segment", "predicted_mode", "confidence"]
    extra_cols = [c for c in df.columns if c not in out_cols
                  and c not in ("trip_key", "timestamp", "_drop")]
    out_df = df[[c for c in out_cols + extra_cols if c in df.columns]]

    out_df.to_parquet(out_path, index=False)
    elapsed = time.time() - t0
    logger.info("  Saved %s (%d rows, %d trips, %.0fs)",
                out_path.name, len(out_df), n_trips_after, elapsed)
    return len(out_df), n_trips_after


# ── CLI ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Predict transport modes for Copenhagen GPS data",
    )
    parser.add_argument("--data-dir", required=True,
                        help="Base directory with GPS data (year/month/day structure)")
    parser.add_argument("--model", required=True, help="Path to trained modedetect model .zip")
    parser.add_argument("--output-dir", required=True, help="Directory for output parquet files")
    parser.add_argument("--gtfs-dir", default=None,
                        help="GTFS directory (with manifest.json for historical, or just zips)")
    parser.add_argument("--osm-dir", default=None, help="OSM routes directory")
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="Filter to these years (default: all)")
    parser.add_argument("--months", nargs="+", type=int, default=None,
                        help="Filter to these months (default: all)")
    parser.add_argument("--n-workers", type=int, default=1,
                        help="Parallel workers for month-level processing (default: 1)")
    parser.add_argument("--n-infostop-workers", type=int, default=4,
                        help="Parallel workers for per-user infostop (default: 4)")
    parser.add_argument("--max-acc", type=float, default=10.0,
                        help="Max horizontal accuracy in meters (default: 10)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip months that already have output parquet")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N months (for testing)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    gtfs_base = Path(args.gtfs_dir) if args.gtfs_dir else None
    osm_dir = Path(args.osm_dir) if args.osm_dir else None

    # Discover year/month combinations
    year_months = []
    for year_dir in sorted(data_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        try:
            year = int(year_dir.name)
        except ValueError:
            continue
        if args.years and year not in args.years:
            continue
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            try:
                month = int(month_dir.name)
            except ValueError:
                continue
            if args.months and month not in args.months:
                continue
            year_months.append((year, month))

    logger.info("Found %d year/month combinations", len(year_months))

    # Resume: skip already processed
    if args.resume:
        todo = [(y, m) for y, m in year_months
                if not (output_dir / f"copenhagen_{y}_{m:02d}.parquet").exists()]
        logger.info("  %d already processed, %d to do",
                    len(year_months) - len(todo), len(todo))
    else:
        todo = year_months

    if args.limit:
        todo = todo[:args.limit]

    if not todo:
        logger.info("All months already processed.")
        return

    total_points = 0
    total_trips = 0
    t_start = time.time()

    if args.n_workers > 1 and len(todo) > 1:
        # Parallel month processing — each worker loads its own model
        with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
            futures = {
                pool.submit(
                    process_month, y, m,
                    data_dir, model_path, output_dir,
                    gtfs_base, osm_dir,
                    args.n_infostop_workers,
                    max_acc=args.max_acc,
                ): (y, m)
                for y, m in todo
            }
            for future in as_completed(futures):
                y, m = futures[future]
                try:
                    n_pts, n_trips = future.result()
                    total_points += n_pts
                    total_trips += n_trips
                except Exception as e:
                    logger.error("[%d/%02d] FAILED: %s", y, m, e)
    else:
        for i, (y, m) in enumerate(todo):
            logger.info("[%d/%d] Processing %d/%02d", i + 1, len(todo), y, m)
            n_pts, n_trips = process_month(
                y, m, data_dir, model_path, output_dir,
                gtfs_base, osm_dir, args.n_infostop_workers,
                max_acc=args.max_acc,
            )
            total_points += n_pts
            total_trips += n_trips

    elapsed = time.time() - t_start
    logger.info("Done: %d months, %d points, %d trips in %.0fs",
                len(todo), total_points, total_trips, elapsed)


if __name__ == "__main__":
    main()
