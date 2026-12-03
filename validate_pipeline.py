"""Validation script: compare modedetect package output against the original pipeline.

Run this on the server where the data lives. Proceeds in 3 levels:
  Level 1 — Feature comparison (are the pre-generated features reproducible?)
  Level 2 — Classification comparison (train both ways, compare F1)
  Level 3 — Confusion matrix comparison (same error patterns?)

Requires:
  - Pre-generated feature parquets in DATA_Feature_sets/
  - Raw GPS CSVs in gps_dataset/
  - trips_dataset.csv
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ─────────────────────────────────────────────────────────────────────
# CONFIGURATION — loaded from .env file (see .env.example)
# ─────────────────────────────────────────────────────────────────────

load_dotenv()

CHECKPOINT_DIR = Path("checkpoints/")
DATA_FEATURES = Path(os.environ.get("DATA_FEATURES_DIR", "DATA_Feature_sets/"))
GPS_DIR = Path(os.environ["GPS_DIR"])
TRIPS_PATH = Path(os.environ["TRIPS_PATH"])
GTFS_DIR = Path(os.environ["GTFS_DIR"]) if os.environ.get("GTFS_DIR") else None
OSM_ROUTES_DIR = Path(os.environ["OSM_ROUTES_DIR"]) if os.environ.get("OSM_ROUTES_DIR") else None

# ─────────────────────────────────────────────────────────────────────
# ORIGINAL PIPELINE: Mode filtering and speed thresholds
# ─────────────────────────────────────────────────────────────────────

MODE_REMAP = {
    "PRIV_CAR_DRIVER": "CAR",
    "PRIV_CAR_PASSENGER": "CAR",
    "LIGHT_COMM_VEHICLE": "CAR",
    "TAXI": "CAR",
    "TRAIN_EXPRESS": "TRAIN",
}
MODE_DROP = ["OTHER", "PLANE", "ON_DEMAND", "ELECT_BIKE", "ELECT_SCOOTER", "TWO_WHEELER"]

SPEED_THRESHOLDS = {
    "WALKING": 6.5, "BIKE": 10, "CAR": 39, "BUS": 14,
    "TRAMWAY": 19.5, "SUBWAY": 11.1, "TRAIN": 61,
}


# ─────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────

def _remap_and_drop(df, mode_col="MAIN_MODE"):
    """Apply mode consolidation and drop rare modes."""
    df = df.copy()
    df[mode_col] = df[mode_col].replace(MODE_REMAP)
    df = df[~df[mode_col].isin(MODE_DROP)]
    return df


def _print_cm(cm, labels, signed=False):
    """Pretty-print a confusion matrix as row-normalized percentages."""
    header = "  " + " " * 12 + "".join(f"{l:>9s}" for l in labels)
    print(header)
    for i, label in enumerate(labels):
        row_sum = cm[i].sum()
        if row_sum > 0:
            pcts = cm[i] / row_sum * 100
            row = f"  {label:<12}" + "".join(f"{v:>8.1f}%" for v in pcts)
        else:
            row = f"  {label:<12}" + "".join(f"{'0.0%':>9s}" for _ in labels)
        print(row)


# ─────────────────────────────────────────────────────────────────────
# Load and filter pre-generated features (original pipeline output)
# ─────────────────────────────────────────────────────────────────────

def load_original_features():
    """Load pre-generated feature parquets and apply the original notebook's filtering."""
    print("=" * 60)
    print("Loading pre-generated features from DATA_Feature_sets/")
    print("=" * 60)

    df_stats = pd.read_parquet(DATA_FEATURES / "base_motion_feature_set.parquet")
    df_pct = pd.read_parquet(DATA_FEATURES / "motion_feature_percentile_map.parquet")
    df_stops = pd.read_parquet(DATA_FEATURES / "stop_feature_set_1000m.parquet")
    df_routes = pd.read_parquet(DATA_FEATURES / "route_match_feature_set.parquet")

    print(f"  stats: {df_stats.shape}, pct: {df_pct.shape}, stops: {df_stops.shape}, routes: {df_routes.shape}")

    # Identify key column name (TRIP_KEY or KEY)
    trip_key_col = "TRIP_KEY" if "TRIP_KEY" in df_stats.columns else "KEY"
    mode_col = "MAIN_MODE" if "MAIN_MODE" in df_stats.columns else "main_mode"
    multi_col = "MULTI_MODAL" if "MULTI_MODAL" in df_stats.columns else None

    print(f"\n  Using trip key: '{trip_key_col}', mode: '{mode_col}', multi: '{multi_col}'")

    # Filter: single-modal only
    if multi_col and multi_col in df_stats.columns:
        df_stats = df_stats[df_stats[multi_col] == False].copy()
        if multi_col in df_pct.columns:
            df_pct = df_pct[df_pct[multi_col] == False].copy()
        if multi_col in df_stops.columns:
            df_stops = df_stops[df_stops[multi_col] == False].copy()
    print(f"  After single-modal filter: {len(df_stats)} trips")

    # Mode remap + drop
    df_stats = _remap_and_drop(df_stats, mode_col)
    df_pct = _remap_and_drop(df_pct, mode_col) if mode_col in df_pct.columns else df_pct
    df_stops = _remap_and_drop(df_stops, mode_col) if mode_col in df_stops.columns else df_stops

    # Temporal filter (>180s)
    time_col = "TOTAL_TIME" if "TOTAL_TIME" in df_stats.columns else None
    if time_col:
        df_stats = df_stats[df_stats[time_col] > 180]
        print(f"  After temporal filter: {len(df_stats)} trips")

    # Speed filter on average speed
    speed_avg_col = "SPEED_AVG" if "SPEED_AVG" in df_stats.columns else None
    if speed_avg_col:
        per_row_thr = df_stats[mode_col].map(SPEED_THRESHOLDS)
        df_stats = df_stats[~(df_stats[speed_avg_col] > per_row_thr)]
        print(f"  After avg speed filter: {len(df_stats)} trips")

    # Sync keys across all datasets
    keep_keys = set(df_stats[trip_key_col])
    df_pct = df_pct[df_pct[trip_key_col].isin(keep_keys)]
    df_stops = df_stops[df_stops[trip_key_col].isin(keep_keys)]

    # Speed filter on P85
    if "SPEED_P85" in df_pct.columns and mode_col in df_pct.columns:
        per_row_thr_p85 = df_pct[mode_col].map(SPEED_THRESHOLDS)
        df_pct = df_pct[~(df_pct["SPEED_P85"] > per_row_thr_p85)]
        keep_keys_p = set(df_pct[trip_key_col])
        df_stats = df_stats[df_stats[trip_key_col].isin(keep_keys_p)]
        df_stops = df_stops[df_stops[trip_key_col].isin(keep_keys_p)]
        print(f"  After P85 speed filter: {len(df_stats)} trips")

    return df_stats, df_pct, df_stops, df_routes, trip_key_col, mode_col


def build_original_feature_matrix(df_stats, df_pct, df_stops_250m, df_stops_1000m, df_routes, trip_key_col, mode_col):
    """Merge features exactly as the original notebook does for the final model.

    Uses hybrid stop features: 250m for basic proximity, 1000m for optimal percentiles.
    This matches the student's best model (F1=0.7815).
    """
    print("\n  Building original feature matrix (hybrid: 250m basic + 1000m percentiles)...")

    # Motion features
    motion_cols = [
        trip_key_col, mode_col, "TOTAL_TIME",
        "AVG_PT_DIST_WGS84", "MED_PT_DIST_WGS84", "DIST_TOTAL_WGS84", "GPS_POINTS",
        "SPEED_AVG", "SPEED_MED", "SPEED_STD",
        "ACC_AVG", "ACC_MED", "ACC_STD",
        "JERK_AVG", "JERK_MED", "JERK_STD",
        "BC_AVG_WGS84", "BC_MED_WGS84", "BC_STD_WGS84",
        "BR_AVG_WGS84", "BR_MED_WGS84", "BR_STD_WGS84",
    ]
    df_motion = df_stats[[c for c in motion_cols if c in df_stats.columns]].copy()

    # Optimal percentiles (from original notebook's JS divergence selection)
    optimal_pct_cols = [trip_key_col, "ACC_P95", "BC_WGS84_P50", "BR_WGS84_P50", "JERK_P95", "SPEED_P95"]
    available_pct = [c for c in optimal_pct_cols if c in df_pct.columns]
    df_opt_pct = df_pct[available_pct].copy()

    merged = df_motion.merge(df_opt_pct, on=trip_key_col, how="left", validate="one_to_one")

    # Stop basic features from 250m (matching student's best model)
    stop_basic_cols = [
        trip_key_col, "STOPS_NUM_AVG", "STOPS_NUM_MAX", "STOPS_NUM_MIN", "STOPS_MINDIST_AVG",
        "DURATION_TRAM", "DURATION_METRO", "DURATION_RAIL", "DURATION_BUS",
        "MIN_DIST_TRAM", "MIN_DIST_METRO", "MIN_DIST_RAIL", "MIN_DIST_BUS",
    ]
    # Stop optimal percentiles from 1000m (matching student's best model)
    stop_pct_cols = [
        trip_key_col, "STOPS_CLOSEST_BUS_P95", "STOPS_CLOSEST_METRO_P95",
        "STOPS_CLOSEST_RAIL_P20", "STOPS_CLOSEST_TRAM_P15",
        "STOPS_MINDIST_P95", "STOPS_NUM_P5",
    ]

    available_stop_basic = [c for c in stop_basic_cols if c in df_stops_250m.columns]
    available_stop_pct = [c for c in stop_pct_cols if c in df_stops_1000m.columns]

    if len(available_stop_basic) > 1:
        df_stop_basic = df_stops_250m[available_stop_basic].copy()
        merged = merged.merge(df_stop_basic, on=trip_key_col, how="left", validate="one_to_one")

    if len(available_stop_pct) > 1:
        df_stop_pct = df_stops_1000m[available_stop_pct].copy()
        merged = merged.merge(df_stop_pct, on=trip_key_col, how="left", validate="one_to_one")

    # Route matching
    route_match_cols = ["bus_match_pct", "tram_match_pct", "train_match_pct", "subway_match_pct"]
    route_key = trip_key_col if trip_key_col in df_routes.columns else "TRIP_KEY"
    available_route = [route_key] + [c for c in route_match_cols if c in df_routes.columns]

    if len(available_route) > 1:
        df_rt = df_routes[available_route].copy()
        if route_key != trip_key_col:
            df_rt = df_rt.rename(columns={route_key: trip_key_col})
        merged = merged.merge(df_rt, on=trip_key_col, how="left")
        for c in route_match_cols:
            if c in merged.columns:
                merged[c] = merged[c].fillna(0)

    # Fill NaN for stop/route features (trips not covered by those datasets)
    fill_cols = [c for c in merged.columns if c not in [trip_key_col, mode_col]]
    n_any_nan = merged[fill_cols].isna().any(axis=1).sum()
    if n_any_nan > 0:
        print(f"  {n_any_nan} rows have NaN in some feature columns — filling with 0")
        merged[fill_cols] = merged[fill_cols].fillna(0)

    feat_cols = [c for c in merged.columns if c not in [trip_key_col, mode_col]]
    print(f"  Final merged shape: {merged.shape} ({len(feat_cols)} features)")
    return merged


def train_original_model(merged, trip_key_col, mode_col):
    """Train XGBoost exactly like the original notebook (single 80/20 split)."""
    print("\n  Training original-style XGBoost (80/20 split)...")

    X = merged.drop(columns=[trip_key_col, mode_col])
    le = LabelEncoder()
    y = le.fit_transform(merged[mode_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0
    )

    clf = XGBClassifier(
        objective="multi:softprob",
        num_class=len(le.classes_),
        tree_method="hist",
        n_jobs=-1,
        random_state=0,
        eval_metric="mlogloss",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"  Original-style model: macro F1 = {f1:.4f}")
    print(f"  Classes: {list(le.classes_)}")
    print(f"  Features: {X.shape[1]}")

    return clf, le, X_test, y_test, y_pred, list(X.columns)


# ─────────────────────────────────────────────────────────────────────
# MODEDETECT PIPELINE: Run on the same raw data
# ─────────────────────────────────────────────────────────────────────

def link_gps_to_trips(gps_df, trips_df):
    """Assign trip KEY to each GPS point by matching person ID + time windows.

    Replicates the logic from 1_Intial_Setup_Motion_Features/link_netmob25_gps.py
    using per-person groupby + vectorized NumPy searchsorted for speed.
    """
    print("  Linking GPS points to trips via person ID + time windows...")

    # Build start/end times from trips (using Date_EMG as authoritative date)
    trips = trips_df.copy()
    trips["start_time"] = pd.to_datetime(
        trips["Date_EMG"].astype(str) + " " + trips["Time_O"].astype(str),
        format="mixed", dayfirst=False, errors="coerce",
    )
    trips["end_time"] = pd.to_datetime(
        trips["Date_EMG"].astype(str) + " " + trips["Time_D"].astype(str),
        format="mixed", dayfirst=False, errors="coerce",
    )
    trips = trips.dropna(subset=["start_time", "end_time"])

    # Fix trips crossing midnight
    mask = trips["end_time"] < trips["start_time"]
    trips.loc[mask, "end_time"] += pd.Timedelta(days=1)

    # Parse GPS timestamps
    gps_df = gps_df.copy()
    gps_df["timestamp"] = pd.to_datetime(
        gps_df["LOCAL DATETIME"], format="mixed", dayfirst=False, errors="coerce",
    )
    n_before = len(gps_df)
    gps_df = gps_df.dropna(subset=["timestamp"])
    if len(gps_df) < n_before:
        print(f"  Dropped {n_before - len(gps_df)} rows with unparseable timestamps")

    # Pre-index trips by person ID for fast lookup
    trips_by_person = trips.groupby("ID")[["KEY", "start_time", "end_time"]].apply(
        lambda x: x.values.tolist()
    ).to_dict()

    # Process per person using groupby (much faster than filtering full DF)
    gps_df["KEY"] = pd.NA
    t0 = time.time()
    n_linked = 0
    n_persons = 0

    for pid, grp_idx in gps_df.groupby("FILE_NAME", sort=False).groups.items():
        pid_trips = trips_by_person.get(pid)
        if not pid_trips:
            continue
        n_persons += 1
        ts = gps_df.loc[grp_idx, "timestamp"]
        for key, start, end in pid_trips:
            match_mask = (ts >= start) & (ts <= end)
            matched_idx = grp_idx[match_mask]
            if len(matched_idx) > 0:
                gps_df.loc[matched_idx, "KEY"] = key
                n_linked += len(matched_idx)

    # Drop unlinked points
    n_total = len(gps_df)
    gps_df = gps_df[gps_df["KEY"].notna()].copy()

    print(f"  Linked {n_linked:,} of {n_total:,} GPS points ({n_linked/n_total:.1%})")
    print(f"  Matched {n_persons} persons with trips")
    print(f"  Unique trips with GPS data: {gps_df['KEY'].nunique()}")
    print(f"  Linking took {time.time() - t0:.1f}s")

    return gps_df


def load_raw_gps(max_files=None):
    """Load raw GPS CSVs and trips dataset, with trip key linking."""
    print("\n  Loading raw GPS CSVs...")
    csv_files = sorted(GPS_DIR.glob("*.csv"))
    if max_files:
        csv_files = csv_files[:max_files]

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if df.empty:
                continue
            df["FILE_NAME"] = f.stem
            dfs.append(df)
        except pd.errors.EmptyDataError:
            continue
    gps_df = pd.concat(dfs, ignore_index=True)

    trips_df = pd.read_csv(TRIPS_PATH)
    print(f"  GPS: {gps_df.shape} from {len(csv_files)} files")
    print(f"  Trips: {trips_df.shape}")
    print(f"  GPS columns: {list(gps_df.columns)}")
    print(f"  Trips columns: {list(trips_df.columns[:15])}...")

    # Link GPS points to trips
    gps_df = link_gps_to_trips(gps_df, trips_df)

    return gps_df, trips_df


def run_modedetect_pipeline(gps_df, trips_df, hierarchical=False):
    """Run the modedetect package on the raw GPS data.

    Expects gps_df to already have KEY and timestamp columns
    (from link_gps_to_trips).
    """
    print()
    print("=" * 60)
    model_type = "hierarchical" if hierarchical else "flat"
    print(f"Running modedetect pipeline ({model_type})...")
    print("=" * 60)

    from modedetect import ModeDetector, ModeDetectConfig

    config = ModeDetectConfig(
        col_latitude="LATITUDE",
        col_longitude="LONGITUDE",
        col_timestamp="timestamp",
        col_trip_key="KEY",
        col_speed_kmh="SPEED",
        col_main_mode="Main_Mode",
        gtfs_dir=GTFS_DIR,
        osm_routes_dir=OSM_ROUTES_DIR,
        gap_offset_s=13.0,
        gap_threshold_s=300.0,
        min_trip_duration_s=180,
        min_gps_points=10,
        stop_search_radius_m=50,
        route_search_radius_m=20,
        route_densify_spacing_m=10,
        n_folds=5,
        n_jobs=15,
        random_state=0,
        hierarchical=hierarchical,
    )

    print(f"  GPS: {gps_df.shape}, Trips: {trips_df.shape}")

    model = ModeDetector(config)

    t0 = time.time()
    model.fit(gps_df, trips_df, checkpoint_dir=CHECKPOINT_DIR / "fit_steps")
    t_fit = time.time() - t0
    print(f"  fit() completed in {t_fit:.1f}s")

    model.save("models/netmob25_modedetect.zip")
    print("  Model saved to models/netmob25_modedetect.zip")

    return model


# ─────────────────────────────────────────────────────────────────────
# LEVEL 1: Feature comparison
# ─────────────────────────────────────────────────────────────────────

def _compare_table(orig_sub, new_sub, col_mapping, label="Feature", compact=False):
    """Print a comparison table for aligned DataFrames.

    If compact=True, only print a summary line (count, worst/avg correlation)
    instead of one row per feature.
    """
    results = []
    for orig_col, new_col in col_mapping.items():
        if orig_col in orig_sub.columns and new_col in new_sub.columns:
            aligned = orig_sub[[orig_col]].join(new_sub[[new_col]], how="inner",
                                                  suffixes=("_orig", "_new"))
            diff = (aligned.iloc[:, 0] - aligned.iloc[:, 1]).abs()
            corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
            results.append((orig_col, diff.max(), diff.mean(), corr))

    if not results:
        print(f"  No comparable columns found.")
        return

    if compact:
        corrs = [r[3] for r in results]
        worst = min(corrs)
        avg = np.mean(corrs)
        n_low = sum(1 for c in corrs if c < 0.95)
        print(f"  {label}: {len(results)} features compared — "
              f"avg corr={avg:.4f}, worst={worst:.4f}, {n_low} below 0.95")
        if n_low > 0:
            low = [(r[0], r[3]) for r in results if r[3] < 0.95]
            for name, c in sorted(low, key=lambda x: x[1]):
                print(f"    {name:<30} corr={c:.4f}")
    else:
        print(f"\n  {label:<30} {'Max Diff':>12} {'Mean Diff':>12} {'Correlation':>12}")
        print("  " + "-" * 68)
        for orig_col, max_d, mean_d, corr in results:
            print(f"  {orig_col:<30} {max_d:>12.4f} {mean_d:>12.4f} {corr:>12.4f}")


def level1_compare_features(gps_df, trips_df, df_stats_orig, df_pct_orig,
                            df_stops_orig, df_routes_orig, trip_key_col, mode_col):
    """Compare feature values produced by modedetect vs original pipeline."""
    print()
    print("=" * 60)
    print("LEVEL 1: Feature value comparison")
    print("=" * 60)

    from modedetect.config import ModeDetectConfig
    from modedetect.features.motion import extract_point_features
    from modedetect.features.percentiles import compute_percentile_map
    from modedetect.features.statistics import compute_trip_statistics

    config = ModeDetectConfig(
        col_latitude="LATITUDE",
        col_longitude="LONGITUDE",
        col_timestamp="timestamp",
        col_trip_key="KEY",
        col_speed_kmh="SPEED",
        col_main_mode="Main_Mode",
        gap_offset_s=13.0,
        gap_threshold_s=300.0,
    )

    # ── Load modedetect features from checkpoints ──────────────────────
    ckpt_dir = CHECKPOINT_DIR / "fit_steps"
    stats_ckpt = ckpt_dir / "02_stats.parquet"
    pct_ckpt = ckpt_dir / "02_pct_map.parquet"
    stop_ckpt = ckpt_dir / "03_stop_features_1000m.parquet"
    route_ckpt = ckpt_dir / "04_route_features.parquet"

    t0 = time.time()
    if stats_ckpt.exists() and pct_ckpt.exists():
        print("  Loading modedetect features from fit checkpoints...")
        new_stats = pd.read_parquet(stats_ckpt)
        new_pct = pd.read_parquet(pct_ckpt)
    else:
        print("  Extracting motion features via modedetect (no checkpoint found)...")
        gps_feat = extract_point_features(gps_df, config)
        new_stats = compute_trip_statistics(gps_feat, config, trips_df=trips_df)
        new_pct = compute_percentile_map(gps_feat, config)

    new_stops = pd.read_parquet(stop_ckpt) if stop_ckpt.exists() else None
    new_routes = pd.read_parquet(route_ckpt) if route_ckpt.exists() else None
    print(f"  Feature loading took {time.time() - t0:.1f}s")

    print(f"  modedetect stats: {new_stats.shape}, pct: {new_pct.shape}")
    if new_stops is not None:
        print(f"  modedetect stops: {new_stops.shape}")
    if new_routes is not None:
        print(f"  modedetect routes: {new_routes.shape}")

    # Align column names
    new_stats = new_stats.rename(columns={"trip_key": trip_key_col, "main_mode": mode_col})
    new_pct = new_pct.rename(columns={"trip_key": trip_key_col})
    if new_stops is not None:
        new_stops = new_stops.rename(columns={"trip_key": trip_key_col})
    if new_routes is not None:
        new_routes = new_routes.rename(columns={"trip_key": trip_key_col})

    # ── 1A: Trip Statistics ────────────────────────────────────────────
    print("\n  --- 1A: Trip Statistics ---")
    common_keys = set(df_stats_orig[trip_key_col]) & set(new_stats[trip_key_col])
    print(f"  Common trips: {len(common_keys)} "
          f"(orig: {len(df_stats_orig)}, modedetect: {len(new_stats)})")

    if len(common_keys) == 0:
        print("  WARNING: No common trips found!")
        return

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

    orig_sub = df_stats_orig[df_stats_orig[trip_key_col].isin(common_keys)].set_index(trip_key_col)
    new_sub = new_stats[new_stats[trip_key_col].isin(common_keys)].set_index(trip_key_col)
    _compare_table(orig_sub, new_sub, stats_mapping, label="Feature")

    # ── 1B: Percentile Map (ALL columns) ──────────────────────────────
    print("\n  --- 1B: Percentile Map ---")
    common_pct_keys = set(df_pct_orig[trip_key_col]) & set(new_pct[trip_key_col])
    print(f"  Common trips: {len(common_pct_keys)}")

    if len(common_pct_keys) > 0:
        pct_cols = sorted(c for c in df_pct_orig.columns
                          if re.search(r"_P\d+$", c) and c in new_pct.columns)
        if pct_cols:
            orig_pct_sub = df_pct_orig[df_pct_orig[trip_key_col].isin(common_pct_keys)].set_index(trip_key_col)
            new_pct_sub = new_pct[new_pct[trip_key_col].isin(common_pct_keys)].set_index(trip_key_col)
            pct_mapping = {c: c for c in pct_cols}
            _compare_table(orig_pct_sub, new_pct_sub, pct_mapping, label="Percentiles", compact=True)

    # ── 1C: Stop Proximity Features ───────────────────────────────────
    print("\n  --- 1C: Stop Proximity Features ---")
    if new_stops is not None and df_stops_orig is not None:
        common_stop_keys = set(df_stops_orig[trip_key_col]) & set(new_stops[trip_key_col])
        print(f"  Common trips: {len(common_stop_keys)} "
              f"(orig: {len(df_stops_orig)}, modedetect: {len(new_stops)})")

        if len(common_stop_keys) > 0:
            orig_stop_sub = df_stops_orig[df_stops_orig[trip_key_col].isin(common_stop_keys)].set_index(trip_key_col)
            new_stop_sub = new_stops[new_stops[trip_key_col].isin(common_stop_keys)].set_index(trip_key_col)

            # Find all numeric columns that exist in both
            stop_compare = {}
            for col in orig_stop_sub.columns:
                if col in new_stop_sub.columns and orig_stop_sub[col].dtype in ("float64", "float32", "int64", "int32"):
                    stop_compare[col] = col
            # Also check common names with different case/format
            name_map = {
                "STOPS_NUM_AVG": "STOPS_NUM_AVG",
                "STOPS_NUM_MAX": "STOPS_NUM_MAX",
                "STOPS_NUM_MIN": "STOPS_NUM_MIN",
                "STOPS_MINDIST_AVG": "STOPS_MINDIST_AVG",
                "MIN_DIST_TRAM": "MIN_DIST_TRAM",
                "MIN_DIST_METRO": "MIN_DIST_METRO",
                "MIN_DIST_RAIL": "MIN_DIST_RAIL",
                "MIN_DIST_BUS": "MIN_DIST_BUS",
                "DURATION_TRAM": "DURATION_TRAM",
                "DURATION_METRO": "DURATION_METRO",
                "DURATION_RAIL": "DURATION_RAIL",
                "DURATION_BUS": "DURATION_BUS",
            }
            for orig_c, new_c in name_map.items():
                if orig_c in orig_stop_sub.columns and new_c in new_stop_sub.columns:
                    stop_compare[orig_c] = new_c

            # Add stop percentile columns
            for col in sorted(orig_stop_sub.columns):
                if re.search(r"_P\d+$", col) and col in new_stop_sub.columns:
                    stop_compare[col] = col

            _compare_table(orig_stop_sub, new_stop_sub, stop_compare, label="Stop features", compact=True)
    else:
        print("  Skipped (checkpoint not available)")

    # ── 1D: Route Matching Features ───────────────────────────────────
    print("\n  --- 1D: Route Matching Features ---")
    if new_routes is not None and df_routes_orig is not None:
        common_route_keys = set(df_routes_orig[trip_key_col]) & set(new_routes[trip_key_col])
        print(f"  Common trips: {len(common_route_keys)} "
              f"(orig: {len(df_routes_orig)}, modedetect: {len(new_routes)})")

        if len(common_route_keys) > 0:
            orig_route_sub = df_routes_orig[df_routes_orig[trip_key_col].isin(common_route_keys)].set_index(trip_key_col)
            new_route_sub = new_routes[new_routes[trip_key_col].isin(common_route_keys)].set_index(trip_key_col)

            route_compare = {}
            for col in orig_route_sub.columns:
                if col in new_route_sub.columns and orig_route_sub[col].dtype in ("float64", "float32"):
                    route_compare[col] = col

            _compare_table(orig_route_sub, new_route_sub, route_compare, label="Route Feature")
    else:
        print("  Skipped (checkpoint not available)")


# ─────────────────────────────────────────────────────────────────────
# LEVEL 2: Classification comparison
# ─────────────────────────────────────────────────────────────────────

def _load_oof_predictions():
    """Load out-of-fold predictions from fit checkpoint."""
    oof_path = CHECKPOINT_DIR / "fit_steps" / "05_oof_predictions.parquet"
    if oof_path.exists():
        return pd.read_parquet(oof_path)
    return None


def level2_compare_classification(merged_orig, orig_clf, orig_le, orig_feature_cols,
                                  trip_key_col, mode_col, model_new):
    """Compare classification performance: original-style vs modedetect (OOF)."""
    print()
    print("=" * 60)
    print("LEVEL 2: Classification comparison")
    print("=" * 60)

    # ── Original model: 80/20 split ──
    X_orig = merged_orig[orig_feature_cols]
    y_true = merged_orig[mode_col].values
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_true)

    X_train, X_test, y_train, y_test = train_test_split(
        X_orig, y_encoded, test_size=0.2, stratify=y_encoded, random_state=0
    )

    y_pred_orig = orig_clf.predict(X_test.values)
    f1_orig = f1_score(y_test, y_pred_orig, average="macro")

    # ── Modedetect model: out-of-fold predictions (honest) ──
    oof = _load_oof_predictions()
    f1_new = None
    if oof is not None:
        f1_new = f1_score(oof["true_label"], oof["pred_label"], average="macro")

    print(f"\n  Original model (80/20 split):    macro F1 = {f1_orig:.4f}  ({len(orig_feature_cols)} features)")
    if f1_new is not None:
        print(f"  Modedetect model (OOF K-fold):   macro F1 = {f1_new:.4f}  ({len(model_new._feature_list)} features, {len(oof)} trips)")
    else:
        print(f"  Modedetect model: no OOF predictions found (requires retraining)")

    # Feature overlap
    if hasattr(model_new, '_feature_list') and model_new._feature_list:
        orig_set = set(orig_feature_cols)
        new_set = set(model_new._feature_list)
        print(f"\n  Feature overlap: {len(orig_set & new_set)} common, "
              f"{len(orig_set - new_set)} only in original, {len(new_set - orig_set)} only in modedetect")
        if orig_set - new_set:
            print(f"    Only original:  {sorted(orig_set - new_set)}")
        if new_set - orig_set:
            print(f"    Only modedetect: {sorted(new_set - orig_set)}")

    return f1_orig


# ─────────────────────────────────────────────────────────────────────
# LEVEL 3: Per-class F1 comparison
# ─────────────────────────────────────────────────────────────────────

def level3_compare_confusion(merged_orig, orig_clf, orig_feature_cols,
                             trip_key_col, mode_col, model_new=None):
    """Show side-by-side per-class F1 for original and modedetect models."""
    print()
    print("=" * 60)
    print("LEVEL 3: Per-class F1 and confusion matrix")
    print("=" * 60)

    # ── Original model ──
    X = merged_orig[orig_feature_cols]
    y_true = merged_orig[mode_col].values
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_true)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=0
    )
    y_test_labels = le.inverse_transform(y_test)
    modes = sorted(le.classes_)

    y_pred_orig = orig_clf.predict(X_test.values)
    y_pred_orig_labels = le.inverse_transform(y_pred_orig)
    f1_orig = f1_score(y_test, y_pred_orig, average="macro")
    report_orig = classification_report(y_test_labels, y_pred_orig_labels, output_dict=True)

    # ── Modedetect model: OOF predictions ──
    oof = _load_oof_predictions()
    report_new = None
    f1_new = None
    if oof is not None:
        f1_new = f1_score(oof["true_label"], oof["pred_label"], average="macro")
        report_new = classification_report(oof["true_label"], oof["pred_label"], output_dict=True)

    # ── Print side-by-side ──
    if report_new is not None:
        print(f"\n  {'Mode':<12} {'Orig F1':>8} {'MD F1':>8} {'Diff':>8}   {'Orig P':>7} {'MD P':>7}   {'Orig R':>7} {'MD R':>7}  {'Support':>8}")
        print("  " + "-" * 86)
        for mode in modes:
            ro = report_orig.get(mode, {})
            rn = report_new.get(mode, {})
            f1_o = ro.get('f1-score', 0)
            f1_n = rn.get('f1-score', 0)
            diff = f1_n - f1_o
            sign = "+" if diff >= 0 else ""
            print(f"  {mode:<12} {f1_o:>8.4f} {f1_n:>8.4f} {sign}{diff:>7.4f}"
                  f"   {ro.get('precision', 0):>7.4f} {rn.get('precision', 0):>7.4f}"
                  f"   {ro.get('recall', 0):>7.4f} {rn.get('recall', 0):>7.4f}"
                  f"  {int(ro.get('support', 0)):>8}")
        print("  " + "-" * 86)
        print(f"  {'MACRO':>12} {f1_orig:>8.4f} {f1_new:>8.4f} {'+' if f1_new - f1_orig >= 0 else ''}{f1_new - f1_orig:>7.4f}")
        print(f"\n  (Original: 80/20 split on {len(y_test)} trips; Modedetect: OOF on {len(oof)} trips)")
    else:
        print(f"\n  Original-style model: macro F1 = {f1_orig:.4f}")
        print(f"  Modedetect: no OOF predictions (requires retraining)")
        report = report_orig
        print(f"\n  {'Mode':<12} {'F1':>8} {'Precision':>10} {'Recall':>8} {'Support':>8}")
        print("  " + "-" * 48)
        for mode in modes:
            r = report.get(mode, {})
            print(f"  {mode:<12} {r.get('f1-score', 0):>8.4f} {r.get('precision', 0):>10.4f} "
                  f"{r.get('recall', 0):>8.4f} {int(r.get('support', 0)):>8}")

    # Confusion matrices
    print(f"\n  --- Confusion Matrix (Original) ---")
    cm = confusion_matrix(y_test_labels, y_pred_orig_labels, labels=modes)
    _print_cm(cm, modes)

    if oof is not None:
        print(f"\n  --- Confusion Matrix (Modedetect OOF) ---")
        cm_new = confusion_matrix(oof["true_label"], oof["pred_label"], labels=modes)
        _print_cm(cm_new, modes)

    # ── Feature importance (modedetect) ──
    if model_new is not None and hasattr(model_new, "_model") and model_new._model is not None:
        print(f"\n  --- XGBoost Feature Importance (top 30, by gain) ---")
        booster = model_new._model.get_booster()
        importance = booster.get_score(importance_type="gain")
        # Map feature names (f0, f1, ...) to actual names
        fnames = model_new._feature_list
        named_imp = {}
        for k, v in importance.items():
            idx = int(k[1:]) if k.startswith("f") else None
            if idx is not None and idx < len(fnames):
                named_imp[fnames[idx]] = v
            else:
                named_imp[k] = v
        sorted_imp = sorted(named_imp.items(), key=lambda x: x[1], reverse=True)
        for i, (feat, gain) in enumerate(sorted_imp[:30]):
            print(f"    {i+1:>2}. {feat:<40s} {gain:>10.1f}")

        # Show stop-related features specifically
        stop_feats = [(f, g) for f, g in sorted_imp if any(
            kw in f.upper() for kw in ["STOP", "DIST_BUS", "DIST_TRAM", "DIST_METRO", "DIST_RAIL",
                                        "DURATION_BUS", "DURATION_TRAM", "DURATION_METRO", "DURATION_RAIL",
                                        "CLOSEST_BUS", "CLOSEST_METRO", "CLOSEST_TRAM", "CLOSEST_RAIL"]
        )]
        if stop_feats:
            print(f"\n  --- Stop-Related Features (all {len(stop_feats)}) ---")
            for feat, gain in stop_feats:
                rank = next(i+1 for i, (f, _) in enumerate(sorted_imp) if f == feat)
                print(f"    #{rank:>2}  {feat:<40s} {gain:>10.1f}")

    # ── Confidence analysis ──
    if oof is not None and "confidence" in oof.columns:
        _confidence_analysis(oof)

    return f1_orig


def _confidence_analysis(oof: pd.DataFrame):
    """Show how metrics change as we filter by prediction confidence."""
    print()
    print("  --- Confidence Analysis (OOF) ---")
    print(f"  Confidence = max predicted probability for chosen class.")
    print(f"  Filtering out low-confidence predictions improves accuracy but reduces coverage.\n")

    conf = oof["confidence"].values
    true = oof["true_label"].values
    pred = oof["pred_label"].values
    correct = (true == pred)

    thresholds = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    print(f"  {'Threshold':>10} {'Kept':>7} {'Coverage':>9} {'Accuracy':>9} {'Macro F1':>9} {'Correct dropped':>16}")
    print("  " + "-" * 64)

    n_total = len(oof)
    for t in thresholds:
        mask = conf >= t
        n_kept = mask.sum()
        coverage = n_kept / n_total
        if n_kept == 0:
            continue
        acc = correct[mask].mean()
        f1 = f1_score(true[mask], pred[mask], average="macro")
        # How many correct predictions would we lose?
        correct_dropped = correct[~mask].sum()
        print(f"  {t:>10.2f} {n_kept:>7} {coverage:>8.1%} {acc:>9.1%} {f1:>9.4f} {correct_dropped:>16}")

    # Per-mode: show median confidence for correct vs incorrect
    print(f"\n  --- Confidence by mode (correct vs incorrect) ---")
    print(f"  {'Mode':<12} {'N correct':>10} {'Med conf':>9} {'N wrong':>8} {'Med conf':>9} {'Gap':>6}")
    print("  " + "-" * 58)
    for mode in sorted(set(true)):
        mode_mask = true == mode
        c_mask = mode_mask & correct
        w_mask = mode_mask & ~correct
        med_c = np.median(conf[c_mask]) if c_mask.sum() > 0 else 0
        med_w = np.median(conf[w_mask]) if w_mask.sum() > 0 else 0
        gap = med_c - med_w
        print(f"  {mode:<12} {c_mask.sum():>10} {med_c:>9.3f} {w_mask.sum():>8} {med_w:>9.3f} {gap:>+6.3f}")


def _segment_confidence_analysis(seg_preds: pd.DataFrame, non_oos: pd.DataFrame):
    """Show how Jaccard improves when filtering trips by min segment confidence."""
    print(f"\n  --- Segment-Level Confidence Analysis ---")
    print(f"  Trip min-confidence = lowest segment confidence across all segments in a trip.")
    print(f"  Filtering excludes entire trips where any segment is below the threshold.\n")

    # Per-trip: min confidence across segments
    trip_conf = seg_preds.groupby("trip_key")["confidence"].agg(["min", "mean"]).reset_index()
    trip_conf.columns = ["trip_key", "conf_min", "conf_mean"]
    trip_conf = trip_conf.rename(columns={"trip_key": "TRIP_KEY"})

    # Merge with non_oos which already has JACCARD / JACCARD_NO_WALK
    merged = non_oos.merge(trip_conf, on="TRIP_KEY", how="left")

    thresholds = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    n_total = len(merged)

    print(f"  {'Threshold':>10} {'Kept':>7} {'Coverage':>9} {'Jaccard':>8} {'J no walk':>10} {'Exact':>7} {'Exact nw':>9}")
    print("  " + "-" * 68)

    for t in thresholds:
        mask = merged["conf_min"] >= t
        sub = merged[mask]
        n = len(sub)
        if n == 0:
            continue
        cov = n / n_total
        jacc = sub["JACCARD"].mean()
        jacc_nw = sub["JACCARD_NO_WALK"].mean()
        exact = (sub["JACCARD"] == 1.0).mean() * 100
        exact_nw = (sub["JACCARD_NO_WALK"] == 1.0).mean() * 100
        print(f"  {t:>10.2f} {n:>7} {cov:>8.1%} {jacc:>8.4f} {jacc_nw:>10.4f} {exact:>6.1f}% {exact_nw:>8.1f}%")

    # Also show using mean confidence (less strict)
    print(f"\n  Using trip mean-confidence (less strict):\n")
    print(f"  {'Threshold':>10} {'Kept':>7} {'Coverage':>9} {'Jaccard':>8} {'J no walk':>10} {'Exact':>7} {'Exact nw':>9}")
    print("  " + "-" * 68)

    for t in thresholds:
        mask = merged["conf_mean"] >= t
        sub = merged[mask]
        n = len(sub)
        if n == 0:
            continue
        cov = n / n_total
        jacc = sub["JACCARD"].mean()
        jacc_nw = sub["JACCARD_NO_WALK"].mean()
        exact = (sub["JACCARD"] == 1.0).mean() * 100
        exact_nw = (sub["JACCARD_NO_WALK"] == 1.0).mean() * 100
        print(f"  {t:>10.2f} {n:>7} {cov:>8.1%} {jacc:>8.4f} {jacc_nw:>10.4f} {exact:>6.1f}% {exact_nw:>8.1f}%")


# ─────────────────────────────────────────────────────────────────────
# LEVEL 4: Multi-modal evaluation
# ─────────────────────────────────────────────────────────────────────

MULTIMODAL_RESULT_DIR = Path("7_Multi_Modal_Classification")

def _jaccard(pred_set: set, gt_set: set) -> float:
    """Jaccard similarity between two mode sets."""
    union = pred_set | gt_set
    if not union:
        return 1.0
    return len(pred_set & gt_set) / len(union)


def _jaccard_excl_walking(pred_set: set, gt_set: set) -> float:
    """Jaccard similarity excluding WALKING from both sets."""
    pred2 = pred_set - {"WALKING"}
    gt2 = gt_set - {"WALKING"}
    union = pred2 | gt2
    if not union:
        return 1.0
    return len(pred2 & gt2) / len(union)


def _build_gt_sets(trips_df: pd.DataFrame) -> pd.DataFrame:
    """Build ground-truth mode sets from trips CSV (Mode_1..Mode_5 columns)."""
    mode_cols = ["Main_Mode", "Mode_1", "Mode_2", "Mode_3", "Mode_4", "Mode_5"]
    available = [c for c in mode_cols if c in trips_df.columns]

    # Apply mode remap to all mode columns
    df = trips_df.copy()
    for c in available:
        df[c] = df[c].replace(MODE_REMAP)

    def build_set(row):
        return {row[c] for c in available if pd.notna(row[c]) and row[c] not in MODE_DROP}

    df["GT_SET"] = df.apply(build_set, axis=1)

    # OOS flag: trips containing modes not in training set
    oos_modes = {"PLANE", "OTHER"}
    def check_oos(row):
        all_modes = {row[c] for c in available if pd.notna(row[c])}
        return bool(all_modes & oos_modes)
    df["OOS"] = df.apply(check_oos, axis=1)

    key_col = "KEY" if "KEY" in df.columns else "TRIP_KEY"
    return df[[key_col, "GT_SET", "OOS"]].rename(columns={key_col: "TRIP_KEY"})


def _load_student_results() -> dict[str, pd.DataFrame]:
    """Load student's multi-modal result CSVs."""
    results = {}
    for name, fname in [
        ("speed_only", "multi-modal-classification-RESULTS-SPEEDONLY.csv"),
        ("speed_br", "multi-modal-classification-RESULTS-SPEED-BR.csv"),
        ("route_signal", "multi-modal-classification-RESULTS-ROUTE-SIGNAL.csv"),
        ("default", "multi-modal-classification-RESULTS.csv"),
    ]:
        path = MULTIMODAL_RESULT_DIR / fname
        if path.exists():
            results[name] = pd.read_csv(path, index_col=0)
    return results


# ─────────────────────────────────────────────────────────────────────
# LEVEL 3B: Diagnostic — modedetect OOF filtered to student's trip population
# ─────────────────────────────────────────────────────────────────────

def level3b_student_filter_diagnostic(merged_orig, trip_key_col, mode_col):
    """Evaluate modedetect OOF predictions on only the student's filtered trips.

    This isolates the effect of trip population (aggressive speed filtering)
    from model/feature differences.
    """
    print()
    print("=" * 60)
    print("LEVEL 3B: Diagnostic — modedetect evaluated on student's trip population")
    print("=" * 60)

    oof = _load_oof_predictions()
    if oof is None:
        print("  No OOF predictions found — skipping.")
        return

    # Student's trip keys (after mode remap, speed filtering, etc.)
    student_keys = set(merged_orig[trip_key_col])
    oof_keys = set(oof["trip_key"])

    # Intersect: modedetect predictions for trips the student also kept
    common = student_keys & oof_keys
    oof_filtered = oof[oof["trip_key"].isin(common)].copy()
    oof_full = oof.copy()

    print(f"\n  Student trips (after speed filter): {len(student_keys)}")
    print(f"  Modedetect OOF trips:              {len(oof_keys)}")
    print(f"  Intersection:                      {len(common)}")
    print(f"  Trips only in student:             {len(student_keys - oof_keys)}")
    print(f"  Trips only in modedetect:          {len(oof_keys - student_keys)}")

    if len(oof_filtered) == 0:
        print("  No overlapping trips — skipping.")
        return

    # Per-class F1 on student-filtered subset vs full OOF
    modes = sorted(oof_full["true_label"].unique())

    f1_full = f1_score(oof_full["true_label"], oof_full["pred_label"], average="macro")
    f1_filt = f1_score(oof_filtered["true_label"], oof_filtered["pred_label"], average="macro")

    report_full = classification_report(oof_full["true_label"], oof_full["pred_label"], output_dict=True)
    report_filt = classification_report(oof_filtered["true_label"], oof_filtered["pred_label"], output_dict=True)

    print(f"\n  {'Mode':<12} {'Full OOF':>9} {'Student':>9} {'Diff':>8}  {'Full N':>7} {'Filt N':>7}")
    print("  " + "-" * 60)
    for mode in modes:
        rf = report_full.get(mode, {})
        rs = report_filt.get(mode, {})
        f1_f = rf.get('f1-score', 0)
        f1_s = rs.get('f1-score', 0)
        diff = f1_s - f1_f
        sign = "+" if diff >= 0 else ""
        n_full = int(rf.get('support', 0))
        n_filt = int(rs.get('support', 0))
        print(f"  {mode:<12} {f1_f:>9.4f} {f1_s:>9.4f} {sign}{diff:>7.4f}  {n_full:>7} {n_filt:>7}")
    print("  " + "-" * 60)
    print(f"  {'MACRO':<12} {f1_full:>9.4f} {f1_filt:>9.4f} {'+'if f1_filt-f1_full>=0 else ''}{f1_filt-f1_full:>7.4f}")

    # Show what the student's speed filter removes per mode
    print(f"\n  --- Trips removed by student's speed filter (per mode) ---")
    # Count true labels in full OOF vs filtered
    full_counts = oof_full["true_label"].value_counts()
    filt_counts = oof_filtered["true_label"].value_counts()
    print(f"  {'Mode':<12} {'Full':>7} {'After':>7} {'Removed':>8} {'% removed':>10}")
    print("  " + "-" * 48)
    for mode in modes:
        n_f = full_counts.get(mode, 0)
        n_s = filt_counts.get(mode, 0)
        n_r = n_f - n_s
        pct = (n_r / n_f * 100) if n_f > 0 else 0
        print(f"  {mode:<12} {n_f:>7} {n_s:>7} {n_r:>8} {pct:>9.1f}%")

    # Confusion matrix on filtered subset
    print(f"\n  --- Confusion Matrix (Modedetect OOF, student-filtered) ---")
    cm = confusion_matrix(oof_filtered["true_label"], oof_filtered["pred_label"], labels=modes)
    _print_cm(cm, modes)


def level4_multimodal(gps_df, trips_df, model_new):
    """Honest multi-modal evaluation: run segmentation on ALL trips blindly.

    Unlike the student's evaluation (which pre-filtered to multi-modal trips),
    this runs PELT on every trip — because in deployment you don't know which
    trips are multi-modal. This measures:
    - Single-modal trips: false segmentation rate + per-trip accuracy
    - Multi-modal trips: Jaccard on mode sets
    - Combined metric across all trips
    """
    print()
    print("=" * 60)
    print("LEVEL 4: Multi-modal evaluation (honest — all trips)")
    print("=" * 60)

    # ── Load student's results (for reference) ──
    student_results = _load_student_results()
    if student_results:
        print(f"\n  Student result files (multi-modal only): {list(student_results.keys())}")
        for name, df in student_results.items():
            non_oos = df[df["OOS"].astype(str).str.lower() != "true"] if "OOS" in df.columns else df
            mean_j = non_oos["JACCARD"].mean()
            exact = (non_oos["JACCARD"] == 1.0).mean() * 100
            print(f"    {name:>20}: mean Jaccard = {mean_j:.4f}, exact match = {exact:.1f}% ({len(non_oos)} trips)")
        print("  (Note: student evaluated only pre-filtered multi-modal trips)")

    # ── Build ground-truth mode sets for ALL trips ──
    gt_df = _build_gt_sets(trips_df)

    # Identify multi-modal vs single-modal
    key_col_trips = "KEY" if "KEY" in trips_df.columns else "TRIP_KEY"
    multi_modal_col = None
    for c in ["Multi_Modal", "MULTI_MODAL", "multi_modal"]:
        if c in trips_df.columns:
            multi_modal_col = c
            break

    if multi_modal_col:
        mm_keys = set(trips_df[trips_df[multi_modal_col] == True][key_col_trips])
    else:
        mm_keys = set(gt_df[gt_df["GT_SET"].apply(len) > 1]["TRIP_KEY"])

    gt_df["IS_MULTIMODAL"] = gt_df["TRIP_KEY"].isin(mm_keys)
    n_mm = gt_df["IS_MULTIMODAL"].sum()
    n_sm = (~gt_df["IS_MULTIMODAL"]).sum()
    print(f"\n  All labelled trips: {len(gt_df)} ({n_sm} single-modal, {n_mm} multi-modal)")

    # ── Load pre-processed GPS from fit checkpoint (skip re-extracting motion features) ──
    gps_motion_ckpt = CHECKPOINT_DIR / "fit_steps" / "01_gps_motion.parquet"
    if gps_motion_ckpt.exists():
        print(f"  Loading pre-processed GPS from fit checkpoint (skips 47M-point reprocessing)")
        eval_gps = pd.read_parquet(gps_motion_ckpt)
        gps_key = model_new.config.col_trip_key
        labelled_keys = set(gt_df["TRIP_KEY"])
        eval_gps = eval_gps[eval_gps[gps_key].isin(labelled_keys)]
    else:
        print("  WARNING: No fit checkpoint found — falling back to raw GPS (slow!)")
        gps_key = model_new.config.col_trip_key
        if gps_key not in gps_df.columns and "KEY" in gps_df.columns:
            gps_key = "KEY"
        labelled_keys = set(gt_df["TRIP_KEY"])
        eval_gps = gps_df[gps_df[gps_key].isin(labelled_keys)].copy()

    n_trips_in_gps = eval_gps[gps_key].nunique()
    print(f"  GPS points: {len(eval_gps):,} ({n_trips_in_gps} trips with GPS data)")

    if len(eval_gps) == 0:
        print("  WARNING: No GPS data for labelled trips. Skipping.")
        return

    # ── Load pre-computed route signals if available (avoids re-querying BallTrees) ──
    rsig_ckpt = CHECKPOINT_DIR / "fit_steps" / "04_route_signals.parquet"
    if rsig_ckpt.exists() and "_rsig_bus" not in eval_gps.columns:
        print(f"  Loading pre-computed route signals from checkpoint...")
        rsig_df = pd.read_parquet(rsig_ckpt)
        # Signals are aligned by row position with the GPS checkpoint
        if len(rsig_df) == len(pd.read_parquet(gps_motion_ckpt)):
            # Reload full GPS to get correct indices, then filter
            full_gps = pd.read_parquet(gps_motion_ckpt)
            sig_cols = [c for c in rsig_df.columns if c.startswith("_rsig_")]
            for c in sig_cols:
                full_gps[c] = rsig_df[c].values
            eval_gps = full_gps[full_gps[gps_key].isin(labelled_keys)]
            del full_gps
            print(f"  Route signals loaded: {sig_cols}")
        else:
            print(f"  WARNING: Route signal checkpoint size mismatch — skipping")

    # ── Run segmented prediction on ALL trips (with checkpoint) ──
    # Override n_jobs for parallel segmentation (cap at 15 to avoid memory blow-up)
    n_jobs = min(15, os.cpu_count() or 1)
    model_new.config.n_jobs = n_jobs
    model_new.config.pelt_model = "l2"
    model_new.config.pelt_jump = 20
    model_new.config.pelt_penalty = 100
    model_new.config.pelt_fallback_penalties = [50, 20, 10]
    model_new._ckpt_dir = CHECKPOINT_DIR / "fit_steps"

    seg_ckpt = CHECKPOINT_DIR / "seg_preds_all.parquet"
    if seg_ckpt.exists():
        print(f"\n  Loading segmented predictions from checkpoint: {seg_ckpt}")
        seg_preds = pd.read_parquet(seg_ckpt)
    else:
        print(f"\n  Running PELT segmentation + prediction on ALL {n_trips_in_gps} trips "
              f"({n_jobs} workers)...")
        print("  (This will take a while — checkpoint saved for reuse)")
        t0 = time.time()
        try:
            # If we loaded from fit checkpoint, GPS already has motion features —
            # call _predict_segmented directly to skip _prepare_predict_gps.
            if gps_motion_ckpt.exists():
                seg_preds = model_new._predict_segmented(eval_gps, model_new.config)
            else:
                seg_preds = model_new.predict(eval_gps, segment=True)
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
            seg_preds.to_parquet(seg_ckpt, index=False)
            print(f"  Saved checkpoint: {seg_ckpt}")
        except Exception as e:
            print(f"  ERROR in segmented prediction: {e}")
            import traceback; traceback.print_exc()
            return

    print(f"  Segments: {len(seg_preds)}, trips: {seg_preds['trip_key'].nunique()}")

    # ── Aggregate: per-trip PRED_SET and segment count ──
    trip_agg = seg_preds.groupby("trip_key").agg(
        PRED_SET=("predicted_mode", lambda s: set(s.dropna())),
        n_segments=("segment", "nunique"),
    ).reset_index().rename(columns={"trip_key": "TRIP_KEY"})

    # ── Merge with ground truth ──
    merged = trip_agg.merge(gt_df, on="TRIP_KEY", how="inner")
    non_oos = merged[~merged["OOS"]].copy()
    print(f"  Matched trips: {len(merged)} ({len(non_oos)} non-OOS)")

    # ── Split into single-modal and multi-modal ──
    sm = non_oos[~non_oos["IS_MULTIMODAL"]].copy()
    mm = non_oos[non_oos["IS_MULTIMODAL"]].copy()
    print(f"  Single-modal: {len(sm)}, Multi-modal: {len(mm)}")

    # ── Compute Jaccard (strict and excl-walking) for all trips ──
    # Strict: all modes count. Excl-walking: ignore WALKING in both pred and GT.
    # Rationale: labels often omit walking access/egress legs (e.g. a walk→bus→walk
    # trip is labeled "BUS"), so predicting WALKING shouldn't be penalised.
    for subset, label in [(non_oos, "non_oos"), (sm, "sm"), (mm, "mm")]:
        subset["JACCARD"] = subset.apply(
            lambda r: _jaccard(r["PRED_SET"], r["GT_SET"]), axis=1
        )
        subset["JACCARD_NO_WALK"] = subset.apply(
            lambda r: _jaccard_excl_walking(r["PRED_SET"], r["GT_SET"]), axis=1
        )

    # ── Single-modal analysis ──
    print(f"\n  --- Single-Modal Trips ({len(sm)}) ---")
    sm_falsely_segmented = (sm["n_segments"] > 1).mean() * 100

    print(f"  Mean Jaccard (strict):         {sm['JACCARD'].mean():.4f}")
    print(f"  Mean Jaccard (excl walking):   {sm['JACCARD_NO_WALK'].mean():.4f}")
    print(f"  Exact match (strict):          {(sm['JACCARD'] == 1.0).mean() * 100:.1f}%")
    print(f"  Exact match (excl walking):    {(sm['JACCARD_NO_WALK'] == 1.0).mean() * 100:.1f}%")
    print(f"  Falsely segmented (>1 seg):    {sm_falsely_segmented:.1f}%")
    print(f"  Avg GT modes per trip:         {sm['GT_SET'].apply(len).mean():.2f}")
    print(f"  Avg predicted segments:        {sm['n_segments'].mean():.2f}")
    print(f"  Avg predicted modes:           {sm['PRED_SET'].apply(len).mean():.2f}")

    # ── Multi-modal analysis ──
    print(f"\n  --- Multi-Modal Trips ({len(mm)}) ---")
    print(f"  Mean Jaccard (strict):         {mm['JACCARD'].mean():.4f}")
    print(f"  Mean Jaccard (excl walking):   {mm['JACCARD_NO_WALK'].mean():.4f}")
    print(f"  Exact match (strict):          {(mm['JACCARD'] == 1.0).mean() * 100:.1f}%")
    print(f"  Exact match (excl walking):    {(mm['JACCARD_NO_WALK'] == 1.0).mean() * 100:.1f}%")
    print(f"  Avg GT modes per trip:         {mm['GT_SET'].apply(len).mean():.2f}")
    print(f"  Avg predicted segments:        {mm['n_segments'].mean():.2f}")
    print(f"  Avg predicted modes:           {mm['PRED_SET'].apply(len).mean():.2f}")

    # ── Combined (all trips) ──
    print(f"\n  --- Combined (All {len(non_oos)} Trips) ---")
    print(f"  Mean Jaccard (strict):         {non_oos['JACCARD'].mean():.4f}")
    print(f"  Mean Jaccard (excl walking):   {non_oos['JACCARD_NO_WALK'].mean():.4f}")
    print(f"  Exact match (strict):          {(non_oos['JACCARD'] == 1.0).mean() * 100:.1f}%")
    print(f"  Exact match (excl walking):    {(non_oos['JACCARD_NO_WALK'] == 1.0).mean() * 100:.1f}%")

    # ── Mode-set confusion: GT combo → predicted combo distribution ──
    # For each common GT mode combination, show top predicted combinations.
    def _fmt_set(s):
        s = {m for m in s if m != "WALKING"}
        return "+".join(sorted(s)) if s else "(walk-only)"

    non_oos["_gt_key"] = non_oos["GT_SET"].apply(_fmt_set)
    non_oos["_pred_key"] = non_oos["PRED_SET"].apply(_fmt_set)

    # Show top GT combos (by frequency)
    gt_counts = non_oos["_gt_key"].value_counts()
    top_n_gt = 15  # show top GT combos
    top_n_pred = 5  # show top predicted combos per GT

    print(f"\n  --- Mode-Set Confusion (top {top_n_gt} GT combos) ---")
    print(f"  GT mode set → top predicted mode sets (% of trips with that GT)\n")

    for gt_key in gt_counts.head(top_n_gt).index:
        n = gt_counts[gt_key]
        subset = non_oos[non_oos["_gt_key"] == gt_key]
        pred_dist = subset["_pred_key"].value_counts(normalize=True).head(top_n_pred)
        print(f"  GT: {gt_key}  (n={n})")
        for pred_key, frac in pred_dist.items():
            marker = " <--" if pred_key == gt_key else ""
            print(f"      → {pred_key:40s} {frac*100:5.1f}%{marker}")
        # Show what % is exact match (excl walking)
        gt_set = subset["GT_SET"].iloc[0]
        exact_strict = (subset["_pred_key"] == gt_key).mean() * 100
        print(f"      Exact match: {exact_strict:.1f}%")
        print()

    # ── Confidence analysis (segment-level) ──
    if "confidence" in seg_preds.columns:
        _segment_confidence_analysis(seg_preds, non_oos)

    # ── Compare with student ──
    if "route_signal" in student_results:
        print(f"\n  --- Comparison with student (route_signal) ---")
        st = student_results["route_signal"]
        st_non_oos = st[st["OOS"].astype(str).str.lower() != "true"] if "OOS" in st.columns else st
        st_mean = st_non_oos["JACCARD"].mean()
        st_exact = (st_non_oos["JACCARD"] == 1.0).mean() * 100
        print(f"  Student (MM only):  mean Jaccard = {st_mean:.4f}, exact = {st_exact:.1f}% ({len(st_non_oos)} trips)")
        print(f"  Ours (MM only, strict):       Jaccard = {mm['JACCARD'].mean():.4f}, exact = {(mm['JACCARD'] == 1.0).mean() * 100:.1f}% ({len(mm)} trips)")
        print(f"  Ours (MM only, excl walk):    Jaccard = {mm['JACCARD_NO_WALK'].mean():.4f}, exact = {(mm['JACCARD_NO_WALK'] == 1.0).mean() * 100:.1f}%")
        print(f"  Ours (ALL, excl walk):        Jaccard = {non_oos['JACCARD_NO_WALK'].mean():.4f}, exact = {(non_oos['JACCARD_NO_WALK'] == 1.0).mean() * 100:.1f}% ({len(non_oos)} trips)")
        print(f"  Note: Student pre-filtered to multi-modal trips only.")


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    import logging
    import pickle

    parser = argparse.ArgumentParser(description="Validate modedetect pipeline")
    parser.add_argument("--clean", action="store_true",
                        help="Delete model/prediction checkpoints to force retraining")
    parser.add_argument("--hierarchical", action="store_true",
                        help="Train hierarchical model (non-motorized/motorized → subclass)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    if args.clean:
        stale = [
            CHECKPOINT_DIR / "modedetect_model.zip",
            CHECKPOINT_DIR / "seg_preds_all.parquet",
            CHECKPOINT_DIR / "fit_steps" / "01_gps_motion.parquet",
            CHECKPOINT_DIR / "fit_steps" / "02_stats.parquet",
            CHECKPOINT_DIR / "fit_steps" / "02_pct_map.parquet",
            CHECKPOINT_DIR / "fit_steps" / "03_stop_point_cache.npz",
            CHECKPOINT_DIR / "fit_steps" / "03_stop_features.parquet",
            CHECKPOINT_DIR / "fit_steps" / "03a_metro_ep_features.parquet",
            CHECKPOINT_DIR / "fit_steps" / "03b_bus_seq_features.parquet",
            CHECKPOINT_DIR / "fit_steps" / "04_route_features.parquet",
            CHECKPOINT_DIR / "fit_steps" / "04_route_signals.parquet",
            CHECKPOINT_DIR / "fit_steps" / "05_oof_predictions.parquet",
        ]
        for p in stale:
            if p.exists():
                p.unlink()
                print(f"  Deleted stale checkpoint: {p}")
        print()

    print("=" * 60)
    print("MODEDETECT VALIDATION PIPELINE")
    print("=" * 60)

    # ── Check paths ──
    if not DATA_FEATURES.exists():
        print(f"ERROR: Feature directory not found: {DATA_FEATURES}")
        print("  Make sure you're running from the repo root (Mode-Detection-from-GPS/)")
        sys.exit(1)
    if not GPS_DIR.exists():
        print(f"ERROR: GPS directory not found: {GPS_DIR}")
        sys.exit(1)
    if not TRIPS_PATH.exists():
        print(f"ERROR: Trips file not found: {TRIPS_PATH}")
        sys.exit(1)

    # ── Step 1: Load and process original features ──
    df_stats, df_pct, df_stops_1000m, df_routes, trip_key_col, mode_col = load_original_features()

    # ── Step 2: Load raw GPS (with checkpoint) ──
    gps_ckpt = CHECKPOINT_DIR / "gps_linked.parquet"
    if gps_ckpt.exists():
        print(f"\n  Loading GPS from checkpoint: {gps_ckpt}")
        gps_df = pd.read_parquet(gps_ckpt)
        trips_df = pd.read_csv(TRIPS_PATH)
        print(f"  GPS: {gps_df.shape}, Trips: {trips_df.shape}")
    else:
        gps_df, trips_df = load_raw_gps()
        print(f"  Saving GPS checkpoint to {gps_ckpt}...")
        gps_df.to_parquet(gps_ckpt, index=False)

    # ── Step 1b: Generate 250m stop features (for hybrid model) ──
    stop_250m_ckpt = CHECKPOINT_DIR / "fit_steps" / "03_stop_features_250m.parquet"
    stop_250m_points_ckpt = CHECKPOINT_DIR / "fit_steps" / "03_stop_points_250m.npz"

    if stop_250m_ckpt.exists():
        print(f"\n  Loading 250m stop features from checkpoint: {stop_250m_ckpt}")
        df_stops_250m = pd.read_parquet(stop_250m_ckpt)
    else:
        print("\n  Generating 250m stop features (needed for hybrid model)...")
        from modedetect.config import ModeDetectConfig as _MC
        from modedetect.features.stops import build_stop_balltree, compute_stop_features, load_gtfs_stops

        # Use fit checkpoint if available, otherwise fall back to gps_linked
        _gps_path = CHECKPOINT_DIR / "fit_steps" / "01_gps_motion.parquet"
        if not _gps_path.exists():
            _gps_path = gps_ckpt
        _gps = pd.read_parquet(_gps_path)
        _stops = load_gtfs_stops(GTFS_DIR)
        _tree, _stops_df = build_stop_balltree(_stops)
        _cfg = _MC(
            col_latitude="LATITUDE", col_longitude="LONGITUDE",
            col_timestamp="timestamp", col_trip_key="KEY",
            col_speed_kmh="SPEED", col_main_mode="Main_Mode",
            stop_search_radius_m=250, n_jobs=8,
        )
        df_stops_250m = compute_stop_features(
            _gps, _tree, _stops_df, _cfg,
            point_cache_path=stop_250m_points_ckpt,
        )
        df_stops_250m.to_parquet(stop_250m_ckpt, index=False)
        print(f"  Saved 250m stop features: {stop_250m_ckpt}")
        del _gps, _stops, _tree, _stops_df

    # Rename trip_key for 250m stops
    df_stops_250m = df_stops_250m.rename(columns={"trip_key": trip_key_col})
    print(f"  250m stops: {df_stops_250m.shape}")

    merged_orig = build_original_feature_matrix(
        df_stats, df_pct, df_stops_250m, df_stops_1000m, df_routes, trip_key_col, mode_col,
    )
    orig_clf, orig_le, X_test, y_test, y_pred, feature_cols = train_original_model(merged_orig, trip_key_col, mode_col)

    # ── Step 3: Run modedetect (with checkpoint) ──
    model_ckpt = CHECKPOINT_DIR / "modedetect_model.zip"
    if model_ckpt.exists():
        print(f"\n  Loading modedetect model from checkpoint: {model_ckpt}")
        from modedetect import ModeDetector
        model_new = ModeDetector.load(model_ckpt)
        # Restore local paths stripped during save
        model_new.config.gtfs_dir = GTFS_DIR
        model_new.config.osm_routes_dir = OSM_ROUTES_DIR
    else:
        model_new = run_modedetect_pipeline(gps_df, trips_df,
                                            hierarchical=args.hierarchical)
        import shutil
        if Path("models/netmob25_modedetect.zip").exists():
            shutil.copy("models/netmob25_modedetect.zip", model_ckpt)

    # ── Level 1: Feature comparison ──
    print("\n  Using loaded GPS data for Level 1 comparison...")
    level1_compare_features(gps_df, trips_df, df_stats, df_pct, df_stops_1000m, df_routes,
                            trip_key_col, mode_col)

    # ── Level 2: Classification comparison ──
    level2_compare_classification(merged_orig, orig_clf, orig_le, feature_cols,
                                  trip_key_col, mode_col, model_new)

    # ── Level 3: Confusion matrices ──
    level3_compare_confusion(merged_orig, orig_clf, feature_cols, trip_key_col, mode_col, model_new)

    # ── Level 3B: Diagnostic — student-filter effect ──
    level3b_student_filter_diagnostic(merged_orig, trip_key_col, mode_col)

    # ── Level 4: Multi-modal evaluation ──
    level4_multimodal(gps_df, trips_df, model_new)

    print()
    print("=" * 60)
    print("VALIDATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
