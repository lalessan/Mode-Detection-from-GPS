"""Compare features computed by student's code vs modedetect on the SAME data.

Isolates code differences from data differences.

Usage:
    python compare_code_paths.py

Requires:
    - GPS checkpoint:  checkpoints/gps_linked.parquet
    - Trips CSV:       $TRIPS_PATH  (from .env)
    - GTFS dir:        $GTFS_DIR    (from .env, for stop features)
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
from sklearn.neighbors import BallTree
from dotenv import load_dotenv

load_dotenv()
TRIPS_PATH = Path(os.environ["TRIPS_PATH"])
GTFS_DIR = Path(os.environ.get("GTFS_DIR", "")) if os.environ.get("GTFS_DIR") else None
GPS_CKPT = Path("checkpoints/gps_linked.parquet")

# =====================================================================
# STUDENT'S CODE — copied verbatim from the student's scripts
# =====================================================================

GEOD = pyproj.Geod(ellps="WGS84")


def student_extract_motion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Student's extract_motion_features_gps_data.py — adapted to work
    on an already-concatenated DataFrame (instead of per-user files).
    """
    df = df.copy()
    df = df.sort_values(["KEY", "timestamp"], kind="mergesort")
    # Student's original dedup runs per-user file; here we dedup per-trip
    df = df.drop_duplicates(subset=["KEY", "timestamp"], keep="first")

    df["SPEED_MS"] = df["SPEED"] / 3.6
    df["LAT_RAD"] = np.radians(df["LATITUDE"].to_numpy())
    df["LON_RAD"] = np.radians(df["LONGITUDE"].to_numpy())

    df = _student_acceleration(df, gap_offset=13)
    df = _student_bearing_rate(df)
    return df


def _student_acceleration(df: pd.DataFrame, gap_offset: int = 13) -> pd.DataFrame:
    """Verbatim from student's calculate_acceleration()."""
    temp_list_trips = []
    for _, df_trip in df.groupby("KEY", sort=False):
        df_trip = df_trip.copy()
        df_trip["dt"] = df_trip["timestamp"].diff().dt.total_seconds()

        dt_vals = df_trip["dt"].to_numpy(dtype="float64", copy=True)
        dt_vals[~np.isfinite(dt_vals)] = np.nan
        MAX_GAP = (np.nanmedian(dt_vals) + gap_offset) if np.isfinite(dt_vals).any() else gap_offset

        df_trip["segment"] = (df_trip["dt"] > MAX_GAP).cumsum()

        segments = []
        for _, segment in df_trip.groupby("segment", sort=False):
            segment = segment.copy()
            dv = segment["SPEED_MS"].diff()
            dt = segment["dt"]
            acc = np.divide(dv, dt, out=np.full(len(dv), np.nan), where=(dt > 0) & ~np.isnan(dt))
            segment["ACC_MS2"] = acc

            da = segment["ACC_MS2"].diff()
            jerk = np.divide(da, dt, out=np.full(len(da), np.nan), where=(dt > 0) & ~np.isnan(dt))
            segment["JERK_MS3"] = jerk

            segments.append(segment)

        temp_list_trips.append(pd.concat(segments, ignore_index=True))

    return pd.concat(temp_list_trips, ignore_index=True)


def _student_bearing_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Verbatim from student's calculate_bearing_rate()."""
    global GEOD

    def _shortest_turn_deg(delta):
        return (delta + 180.0) % 360.0 - 180.0

    def _haversine_m(lat1, lon1, lat2, lon2):
        R = 6371000
        lat1, lon1, lat2, lon2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return R * c

    segments = []
    for _, df_trip in df.groupby("KEY", sort=False):
        for _, segment in df_trip.groupby("segment", sort=False):
            segment = segment.copy()

            lat0 = segment["LAT_RAD"].shift(1)
            lon0 = segment["LON_RAD"].shift(1)
            lat1 = segment["LAT_RAD"]
            lon1 = segment["LON_RAD"]

            # Spherical bearing
            dlon = lon1 - lon0
            x = np.sin(dlon) * np.cos(lat1)
            y = np.cos(lat0) * np.sin(lat1) - np.sin(lat0) * np.cos(lat1) * np.cos(dlon)
            bearing_deg = np.degrees(np.arctan2(x, y))
            bearing_deg = (bearing_deg + 360) % 360
            segment["BEARING_DEG"] = bearing_deg

            # WGS84 bearing + distance
            lon0_d = np.degrees(lon0.values)
            lat0_d = np.degrees(lat0.values)
            lon1_d = np.degrees(lon1.values)
            lat1_d = np.degrees(lat1.values)
            fwd_azimuth, back_azimuth, distance = GEOD.inv(
                lon0_d, lat0_d, lon1_d, lat1_d
            )
            fwd_azimuth = (fwd_azimuth + 360) % 360
            segment["BEARING_DEG_WGS84"] = fwd_azimuth

            segment["DIST_BP"] = _haversine_m(lat0_d, lon0_d, lat1_d, lon1_d)
            segment["DIST_BP_WGS84"] = distance

            # Null out stacked coords and first row
            mask_stacked = (lon0.eq(lon1)) & (lat0.eq(lat1))
            first_mask = segment.index == segment.index.min()
            for col in ("BEARING_DEG", "BEARING_DEG_WGS84", "DIST_BP", "DIST_BP_WGS84"):
                segment.loc[mask_stacked | first_mask, col] = np.nan

            dt = segment["dt"]

            # Bearing change + rate (spherical)
            beta_next = segment["BEARING_DEG"].shift(-1)
            d_beta = _shortest_turn_deg(beta_next - segment["BEARING_DEG"])
            rate = np.divide(np.abs(d_beta), dt, out=np.full(len(dt), np.nan),
                             where=np.isfinite(dt) & (dt > 0))
            segment["BEARING_RATE_DEG"] = rate
            segment["BEARING_CHANGE_DEG"] = np.abs(
                (beta_next - segment["BEARING_DEG"] + 180.0) % 360.0 - 180.0
            )

            # Bearing change + rate (WGS84)
            beta_next_w = segment["BEARING_DEG_WGS84"].shift(-1)
            d_beta_w = _shortest_turn_deg(beta_next_w - segment["BEARING_DEG_WGS84"])
            rate_w = np.divide(np.abs(d_beta_w), dt, out=np.full(len(dt), np.nan),
                               where=np.isfinite(dt) & (dt > 0))
            segment["BEARING_RATE_DEG_WGS84"] = rate_w
            segment["BEARING_CHANGE_DEG_WGS84"] = np.abs(
                (beta_next_w - segment["BEARING_DEG_WGS84"] + 180.0) % 360.0 - 180.0
            )

            segments.append(segment)

    return pd.concat(segments, ignore_index=True)


def student_trip_statistics(gps: pd.DataFrame, trips_df: pd.DataFrame) -> pd.DataFrame:
    """Student's statistical_summary_motionfeatures.py — adapted."""
    def _safe(x):
        return pd.to_numeric(x, errors="coerce")

    def smean(x):
        s = _safe(x)
        return float(s.mean()) if not s.empty and not s.isnull().all() else np.nan

    def smedian(x):
        s = _safe(x)
        return float(s.median()) if not s.empty and not s.isnull().all() else np.nan

    def sstd(x):
        s = _safe(x)
        return float(s.std()) if not s.empty and not s.isnull().all() else np.nan

    def squantile(x, q):
        s = _safe(x)
        return float(s.quantile(q)) if not s.empty and not s.isnull().all() else np.nan

    rows = []
    for trip_key, df_trip in gps.groupby("KEY", sort=False):
        rows.append({
            "TRIP_KEY": trip_key,
            "TOTAL_TIME": (df_trip["timestamp"].max() - df_trip["timestamp"].min()).total_seconds(),
            "GPS_POINTS": len(df_trip),
            "AVG_PT_DIST_WGS84": smean(df_trip["DIST_BP_WGS84"]),
            "MED_PT_DIST_WGS84": smedian(df_trip["DIST_BP_WGS84"]),
            "DIST_TOTAL_WGS84": df_trip["DIST_BP_WGS84"].sum(min_count=1),
            "SPEED_AVG": smean(df_trip["SPEED_MS"]),
            "SPEED_MED": smedian(df_trip["SPEED_MS"]),
            "SPEED_STD": sstd(df_trip["SPEED_MS"]),
            "ACC_AVG": smean(df_trip["ACC_MS2"]),
            "ACC_MED": smedian(df_trip["ACC_MS2"]),
            "ACC_STD": sstd(df_trip["ACC_MS2"]),
            "JERK_AVG": smean(df_trip["JERK_MS3"]),
            "JERK_MED": smedian(df_trip["JERK_MS3"]),
            "JERK_STD": sstd(df_trip["JERK_MS3"]),
            "BC_AVG_WGS84": smean(df_trip["BEARING_CHANGE_DEG_WGS84"]),
            "BC_MED_WGS84": smedian(df_trip["BEARING_CHANGE_DEG_WGS84"]),
            "BC_STD_WGS84": sstd(df_trip["BEARING_CHANGE_DEG_WGS84"]),
            "BR_AVG_WGS84": smean(df_trip["BEARING_RATE_DEG_WGS84"]),
            "BR_MED_WGS84": smedian(df_trip["BEARING_RATE_DEG_WGS84"]),
            "BR_STD_WGS84": sstd(df_trip["BEARING_RATE_DEG_WGS84"]),
        })

    return pd.DataFrame(rows)


def student_stop_features(
    gps: pd.DataFrame, tree: BallTree, stops_df: pd.DataFrame,
    search_radius_m: int = 250,
) -> pd.DataFrame:
    """Student's stop feature logic from generate_statistical_summary_stops.py.

    Uses the same BallTree + stops as modedetect, but applies the student's
    aggregation: iterate ALL stops (not just top-5) for STOPS_CLOSEST,
    top-5 for MIN_DIST and DURATION, NaN when duration==0.
    """
    QUANTILES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]

    # Build mode masks
    mode_mask = {}
    if "route_type_set" in stops_df.columns:
        for mc in (0, 1, 2, 3):
            mode_mask[mc] = stops_df["route_type_set"].apply(lambda s: mc in s).values

    # Query BallTree for ALL stops within radius for every GPS point
    gps_rad = np.radians(np.column_stack([
        gps["LATITUDE"].astype("float64").values,
        gps["LONGITUDE"].astype("float64").values,
    ]))
    rad = search_radius_m / 6_371_000.0
    print(f"    Querying BallTree for {len(gps_rad)} GPS points...")
    idx_arrays, dist_arrays = tree.query_radius(gps_rad, r=rad, return_distance=True, sort_results=True)
    dist_arrays_m = [d * 6_371_000.0 for d in dist_arrays]

    # Build per-point "nearest_stops" list matching the student's format
    # Each element: list of dicts with 'dist_m' and 'r_type'
    print(f"    Building per-point stop lists...")
    nearest_stops = []
    for j in range(len(idx_arrays)):
        idx_arr = idx_arrays[j]
        if len(idx_arr) == 0:
            nearest_stops.append([])
        else:
            dist_m = dist_arrays_m[j]
            stops_list = []
            for k in range(len(idx_arr)):
                r_types = []
                if mode_mask:
                    for mc in (0, 1, 2, 3):
                        if mode_mask[mc][idx_arr[k]]:
                            r_types.append(mc)
                stops_list.append({"dist_m": dist_m[k], "r_type": r_types})
            nearest_stops.append(stops_list)

    # Attach to GPS dataframe
    gps_with_stops = gps.copy()
    gps_with_stops["_nearest_stops"] = nearest_stops

    # Also need dt for duration
    gps_with_stops = gps_with_stops.sort_values(["KEY", "timestamp"])
    gps_with_stops["_dt"] = gps_with_stops.groupby("KEY")["timestamp"].diff().dt.total_seconds()

    # Student's three aggregation functions (verbatim logic)
    def _calc_min_dist_mode(df_trip):
        stops_col = df_trip["_nearest_stops"].values
        mode_dists = {0: [], 1: [], 2: [], 3: []}
        for stops_array in stops_col:
            if isinstance(stops_array, list) and len(stops_array) > 0:
                top_stops = stops_array[:5]
                for stop in top_stops:
                    dist = stop["dist_m"]
                    for rt in stop["r_type"]:
                        if rt > 3:
                            continue
                        mode_dists[rt].append(dist)
        return {
            0: np.min(mode_dists[0]) if mode_dists[0] else np.nan,
            1: np.min(mode_dists[1]) if mode_dists[1] else np.nan,
            2: np.min(mode_dists[2]) if mode_dists[2] else np.nan,
            3: np.min(mode_dists[3]) if mode_dists[3] else np.nan,
        }

    def _calc_duration_near_mode(df_trip):
        stops_col = df_trip["_nearest_stops"].values
        dt_values = df_trip["_dt"].values
        mode_durations = {0: 0, 1: 0, 2: 0, 3: 0}
        for i in range(1, len(stops_col) - 1):
            if isinstance(stops_col[i], list) and len(stops_col[i]) > 0:
                closest_stops = stops_col[i][:5]
                time_delta = dt_values[i]
                unique_modes = set()
                for stop in closest_stops:
                    for rt in stop["r_type"]:
                        if rt <= 3:
                            unique_modes.add(rt)
                for rt in unique_modes:
                    mode_durations[rt] += time_delta
        return {
            0: mode_durations[0] if mode_durations[0] > 0 else np.nan,
            1: mode_durations[1] if mode_durations[1] > 0 else np.nan,
            2: mode_durations[2] if mode_durations[2] > 0 else np.nan,
            3: mode_durations[3] if mode_durations[3] > 0 else np.nan,
        }

    def _calc_stop_mode_over_journey(df_trip):
        """Student iterates ALL stops (not just top-5) per GPS point."""
        stops_col = df_trip["_nearest_stops"].values
        mode_dists = {0: [], 1: [], 2: [], 3: []}
        for stops_array in stops_col:
            if isinstance(stops_array, list) and len(stops_array) > 0:
                rt_found = {0: False, 1: False, 2: False, 3: False}
                for stop in stops_array:
                    if all(rt_found.values()):
                        break
                    dist = stop["dist_m"]
                    for rt in stop["r_type"]:
                        if rt > 3:
                            continue
                        if not rt_found[rt]:
                            rt_found[rt] = True
                            mode_dists[rt].append(dist)
        return mode_dists

    MODE_NAMES = {0: "TRAM", 1: "METRO", 2: "RAIL", 3: "BUS"}
    rows = []
    print(f"    Aggregating stop features per trip...")
    for trip_key, df_trip in gps_with_stops.groupby("KEY", sort=False):
        min_dists = _calc_min_dist_mode(df_trip)
        durations = _calc_duration_near_mode(df_trip)
        closest = _calc_stop_mode_over_journey(df_trip)

        row = {"TRIP_KEY": trip_key}
        # Overall stop stats
        all_min_dist = [s[0]["dist_m"] for s in df_trip["_nearest_stops"].values
                        if isinstance(s, list) and len(s) > 0]
        all_counts = [len(s) for s in df_trip["_nearest_stops"].values]
        row["STOPS_NUM_AVG"] = np.mean(all_counts)
        row["STOPS_MINDIST_AVG"] = np.mean(all_min_dist) if all_min_dist else np.nan

        for mc, name in MODE_NAMES.items():
            row[f"MIN_DIST_{name}"] = min_dists[mc]
            row[f"DURATION_{name}"] = durations[mc]
            # STOPS_CLOSEST percentiles
            dists_list = closest[mc]
            for q in QUANTILES:
                if dists_list:
                    row[f"STOPS_CLOSEST_{name}_P{q}"] = pd.Series(dists_list, dtype="float64").quantile(q / 100)
                else:
                    row[f"STOPS_CLOSEST_{name}_P{q}"] = np.nan

        # Overall STOPS_MINDIST percentiles
        for q in QUANTILES:
            row[f"STOPS_MINDIST_P{q}"] = (
                pd.Series(all_min_dist, dtype="float64").quantile(q / 100)
                if all_min_dist else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def student_percentile_map(gps: pd.DataFrame) -> pd.DataFrame:
    """Student's percentile_map.py — adapted."""
    FEATURES = {
        "SPEED_MS": "SPEED",
        "ACC_MS2": "ACC",
        "JERK_MS3": "JERK",
        "BEARING_CHANGE_DEG_WGS84": "BC_WGS84",
        "BEARING_RATE_DEG_WGS84": "BR_WGS84",
    }
    PERCENTILES = list(range(5, 100, 5))  # P5, P10, ..., P95

    rows = []
    for trip_key, grp in gps.groupby("KEY", sort=False):
        row = {"TRIP_KEY": trip_key}
        for src_col, prefix in FEATURES.items():
            vals = grp[src_col].astype("float64")
            for p in PERCENTILES:
                q = p / 100.0
                row[f"{prefix}_P{p}"] = float(vals.quantile(q)) if not vals.dropna().empty else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


# =====================================================================
# MODEDETECT CODE PATH
# =====================================================================

def modedetect_features(gps_df: pd.DataFrame, trips_df: pd.DataFrame):
    """Run modedetect's feature extraction on the same data."""
    from modedetect.config import ModeDetectConfig
    from modedetect.features.motion import extract_point_features
    from modedetect.features.percentiles import compute_percentile_map
    from modedetect.features.statistics import compute_trip_statistics
    from modedetect.preprocessing import remove_invalid_coordinates

    config = ModeDetectConfig(
        col_latitude="LATITUDE",
        col_longitude="LONGITUDE",
        col_timestamp="timestamp",
        col_trip_key="KEY",
        col_speed_kmh="SPEED",
        col_main_mode="Main_Mode",
        gap_offset_s=13.0,
    )

    gps = remove_invalid_coordinates(gps_df, config)
    gps = extract_point_features(gps, config)
    stats = compute_trip_statistics(gps, config, trips_df=trips_df)
    pct = compute_percentile_map(gps, config)

    return gps, stats, pct, config


# =====================================================================
# COMPARISON
# =====================================================================

def compare_features(student_df, modedetect_df, col_mapping, label):
    """Compare two DataFrames feature by feature."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")

    common_keys = set(student_df["TRIP_KEY"]) & set(modedetect_df["TRIP_KEY"])
    print(f"  Common trips: {len(common_keys)}")
    if not common_keys:
        print("  NO COMMON TRIPS — cannot compare")
        return

    s = student_df[student_df["TRIP_KEY"].isin(common_keys)].set_index("TRIP_KEY").sort_index()
    m = modedetect_df[modedetect_df["TRIP_KEY"].isin(common_keys)].set_index("TRIP_KEY").sort_index()

    print(f"\n  {'Feature':<30} {'Corr':>8} {'MeanDiff':>12} {'MaxDiff':>12} {'NaN_S':>7} {'NaN_M':>7}")
    print(f"  {'-'*78}")

    for s_col, m_col in col_mapping.items():
        if s_col not in s.columns or m_col not in m.columns:
            print(f"  {s_col:<30} MISSING in one side")
            continue

        sv = s[s_col].astype("float64")
        mv = m[m_col].astype("float64")

        nan_s = sv.isna().sum()
        nan_m = mv.isna().sum()

        # Correlation on non-NaN overlap
        both_valid = sv.notna() & mv.notna()
        if both_valid.sum() < 10:
            print(f"  {s_col:<30} {'N/A':>8} {'':>12} {'':>12} {nan_s:>7} {nan_m:>7}  (< 10 valid pairs)")
            continue

        corr = sv[both_valid].corr(mv[both_valid])
        diff = (sv[both_valid] - mv[both_valid]).abs()
        mean_diff = diff.mean()
        max_diff = diff.max()

        flag = " <<<" if corr < 0.99 else ""
        print(f"  {s_col:<30} {corr:>8.4f} {mean_diff:>12.4f} {max_diff:>12.4f} {nan_s:>7} {nan_m:>7}{flag}")


def main():
    if not GPS_CKPT.exists():
        print(f"ERROR: GPS checkpoint not found: {GPS_CKPT}")
        print("Run validate_pipeline.py first to create it.")
        sys.exit(1)

    # ── Load data ──
    print("Loading GPS data...")
    gps_raw = pd.read_parquet(GPS_CKPT)
    trips_df = pd.read_csv(TRIPS_PATH)
    print(f"  GPS: {gps_raw.shape}, Trips: {trips_df.shape}")
    print(f"  Unique trips in GPS: {gps_raw['KEY'].nunique()}")

    # ── Sample for speed (optional — remove to run on full data) ──
    SAMPLE = int(os.environ.get("COMPARE_SAMPLE", 0))
    if SAMPLE > 0:
        keys = gps_raw["KEY"].unique()
        np.random.seed(42)
        sample_keys = set(np.random.choice(keys, min(SAMPLE, len(keys)), replace=False))
        gps_raw = gps_raw[gps_raw["KEY"].isin(sample_keys)].copy()
        trips_df = trips_df[trips_df["KEY"].isin(sample_keys)].copy()
        print(f"  Sampled {len(sample_keys)} trips for comparison")

    gps_raw["timestamp"] = pd.to_datetime(gps_raw["timestamp"])

    # ── Student code path ──
    print("\n" + "=" * 60)
    print("STUDENT CODE PATH")
    print("=" * 60)
    t0 = time.time()
    student_gps = student_extract_motion_features(gps_raw)
    print(f"  Motion features: {time.time() - t0:.1f}s")

    t0 = time.time()
    student_stats = student_trip_statistics(student_gps, trips_df)
    print(f"  Trip statistics: {time.time() - t0:.1f}s, shape: {student_stats.shape}")

    t0 = time.time()
    student_pct = student_percentile_map(student_gps)
    print(f"  Percentile map:  {time.time() - t0:.1f}s, shape: {student_pct.shape}")

    # ── Modedetect code path ──
    print("\n" + "=" * 60)
    print("MODEDETECT CODE PATH")
    print("=" * 60)
    t0 = time.time()
    md_gps, md_stats, md_pct, cfg = modedetect_features(gps_raw, trips_df)
    print(f"  All features: {time.time() - t0:.1f}s")
    print(f"  Stats shape: {md_stats.shape}, Pct shape: {md_pct.shape}")

    # Rename modedetect columns to match
    md_stats = md_stats.rename(columns={"trip_key": "TRIP_KEY"})
    md_pct = md_pct.rename(columns={"trip_key": "TRIP_KEY"})

    # ── Compare trip statistics ──
    stats_mapping = {
        "TOTAL_TIME": "TOTAL_TIME",
        "GPS_POINTS": "GPS_POINTS",
        "SPEED_AVG": "SPEED_AVG",
        "SPEED_MED": "SPEED_MED",
        "SPEED_STD": "SPEED_STD",
        "ACC_AVG": "ACC_AVG",
        "ACC_MED": "ACC_MED",
        "ACC_STD": "ACC_STD",
        "JERK_AVG": "JERK_AVG",
        "JERK_MED": "JERK_MED",
        "JERK_STD": "JERK_STD",
        "BC_AVG_WGS84": "BC_WGS84_AVG",
        "BC_MED_WGS84": "BC_WGS84_MED",
        "BC_STD_WGS84": "BC_WGS84_STD",
        "BR_AVG_WGS84": "BR_WGS84_AVG",
        "BR_MED_WGS84": "BR_WGS84_MED",
        "BR_STD_WGS84": "BR_WGS84_STD",
        "DIST_TOTAL_WGS84": "DIST_TOTAL_WGS84",
    }
    compare_features(student_stats, md_stats, stats_mapping, "TRIP STATISTICS")

    # ── Compare percentile map ──
    pct_cols = sorted(c for c in student_pct.columns if c != "TRIP_KEY")
    pct_mapping = {c: c for c in pct_cols if c in md_pct.columns}
    compare_features(student_pct, md_pct, pct_mapping, "PERCENTILE MAP")

    # ── Compare stop features ──
    if GTFS_DIR and GTFS_DIR.exists():
        print("\n" + "=" * 60)
        print("STOP FEATURES (same BallTree, two aggregation logics)")
        print("=" * 60)
        from modedetect.features.stops import (
            build_stop_balltree, compute_stop_features, load_gtfs_stops,
        )
        from modedetect.config import ModeDetectConfig as _MC

        stops_raw = load_gtfs_stops(GTFS_DIR)
        tree, stops_df = build_stop_balltree(stops_raw)
        print(f"  BallTree: {len(stops_df)} stops")

        # Student path
        t0 = time.time()
        print("  Student stop features...")
        student_stops = student_stop_features(student_gps, tree, stops_df, search_radius_m=250)
        print(f"    Done in {time.time() - t0:.1f}s, shape: {student_stops.shape}")

        # Modedetect path
        t0 = time.time()
        print("  Modedetect stop features...")
        stop_cfg = _MC(
            col_latitude="LATITUDE", col_longitude="LONGITUDE",
            col_timestamp="timestamp", col_trip_key="KEY",
            col_speed_kmh="SPEED", col_main_mode="Main_Mode",
            stop_search_radius_m=250, bus_stop_radius_m=250,
            metro_stop_radius_m=250, rail_stop_radius_m=250,
            tram_stop_radius_m=250,
        )
        md_stops = compute_stop_features(md_gps, tree, stops_df, stop_cfg)
        md_stops = md_stops.rename(columns={"trip_key": "TRIP_KEY"})
        print(f"    Done in {time.time() - t0:.1f}s, shape: {md_stops.shape}")

        # Build mapping
        stop_mapping = {
            "MIN_DIST_TRAM": "MIN_DIST_TRAM",
            "MIN_DIST_METRO": "MIN_DIST_METRO",
            "MIN_DIST_RAIL": "MIN_DIST_RAIL",
            "MIN_DIST_BUS": "MIN_DIST_BUS",
            "DURATION_TRAM": "DURATION_TRAM",
            "DURATION_METRO": "DURATION_METRO",
            "DURATION_RAIL": "DURATION_RAIL",
            "DURATION_BUS": "DURATION_BUS",
            "STOPS_MINDIST_AVG": "STOPS_MINDIST_AVG",
        }
        # Add percentile columns
        for mode in ("TRAM", "METRO", "RAIL", "BUS"):
            for q in range(5, 100, 5):
                col = f"STOPS_CLOSEST_{mode}_P{q}"
                if col in student_stops.columns and col in md_stops.columns:
                    stop_mapping[col] = col
        for q in range(5, 100, 5):
            col = f"STOPS_MINDIST_P{q}"
            if col in student_stops.columns and col in md_stops.columns:
                stop_mapping[col] = col

        compare_features(student_stops, md_stops, stop_mapping, "STOP FEATURES")
    else:
        print("\n  Skipping stop features (GTFS_DIR not set or not found)")

    # ── Point-level spot check: compare a few trips' raw motion values ──
    print(f"\n{'=' * 60}")
    print("  POINT-LEVEL SPOT CHECK (5 random trips)")
    print(f"{'=' * 60}")
    sample_trips = student_stats["TRIP_KEY"].sample(min(5, len(student_stats)), random_state=42)
    for tk in sample_trips:
        sg = student_gps[student_gps["KEY"] == tk].sort_values("timestamp").reset_index(drop=True)
        mg = md_gps[md_gps["KEY"] == tk].sort_values("timestamp").reset_index(drop=True)

        print(f"\n  Trip {tk}: student {len(sg)} pts, modedetect {len(mg)} pts")
        if len(sg) != len(mg):
            print(f"    POINT COUNT MISMATCH!")
            continue

        for col_s, col_m in [
            ("SPEED_MS", "speed_ms"),
            ("ACC_MS2", "acc_ms2"),
            ("JERK_MS3", "jerk_ms3"),
            ("BEARING_CHANGE_DEG_WGS84", "bearing_change_deg_wgs84"),
            ("BEARING_RATE_DEG_WGS84", "bearing_rate_deg_wgs84"),
            ("DIST_BP_WGS84", "dist_bp_wgs84"),
        ]:
            if col_s in sg.columns and col_m in mg.columns:
                sv = sg[col_s].astype("float64")
                mv = mg[col_m].astype("float64")
                both = sv.notna() & mv.notna()
                if both.sum() > 0:
                    max_d = (sv[both] - mv[both]).abs().max()
                    corr = sv[both].corr(mv[both]) if both.sum() > 1 else float("nan")
                    print(f"    {col_s:<35} corr={corr:.6f}  max_diff={max_d:.6f}")


if __name__ == "__main__":
    main()
