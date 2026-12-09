"""Test the prediction→output mapping on a small subset.

Picks a few users from ckpt2, runs predict_proba, maps back to ckpt1,
and checks that:
  1. No cross-user leakage (each user only gets their own predictions)
  2. Segment numbers don't collide across gap-split sub-trips
  3. SUBWAY segments have endpoints near metro stations

Usage:
    python test_mapping.py \
        --model models/netmob25_modedetect.zip \
        --gtfs-dir data_copenhagen/gtfs_historical \
        --osm-dir data_copenhagen/osm_routes \
        --year 2023 --month 3 \
        --n-users 20
"""

import argparse
import json
import os
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

os.environ["TQDM_DISABLE"] = "1"
logging.basicConfig(level=logging.WARNING)

EARTH_R = 6_371_000


def select_gtfs_dir(gtfs_base, year, month):
    if gtfs_base is None:
        return None
    manifest_path = gtfs_base / "manifest.json"
    if not manifest_path.exists():
        return gtfs_base if list(gtfs_base.glob("*.zip")) else None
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--gtfs-dir", required=True)
    parser.add_argument("--osm-dir", default=None)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=3)
    parser.add_argument("--n-users", type=int, default=20)
    args = parser.parse_args()

    ckpt_dir = Path("/work/lauale/copenhagen_infostop")
    ckpt1_path = ckpt_dir / f"ckpt1_infostop_{args.year}_{args.month:02d}.parquet"
    ckpt2_path = ckpt_dir / f"ckpt2_cleaned_{args.year}_{args.month:02d}.parquet"

    if not ckpt2_path.exists():
        print(f"ERROR: {ckpt2_path} not found")
        return

    # Load a small subset
    print(f"Loading ckpt2: {ckpt2_path}")
    trips_df = pd.read_parquet(ckpt2_path)
    sample_aids = trips_df["aid"].unique()[:args.n_users]
    trips_df = trips_df[trips_df["aid"].isin(sample_aids)].copy()
    print(f"Sample: {len(sample_aids)} users, {trips_df['trip_key'].nunique()} trips, {len(trips_df)} points")

    # Also load ckpt1 for the same users (this is the full df with stops)
    if ckpt1_path.exists():
        print(f"Loading ckpt1: {ckpt1_path}")
        df = pd.read_parquet(ckpt1_path)
        df = df[df["aid"].isin(sample_aids)].copy()
        df["predicted_mode"] = pd.array([pd.NA] * len(df), dtype="string")
        df["segment"] = np.nan
        df["confidence"] = np.nan
        print(f"ckpt1 subset: {len(df)} rows ({(df['state']=='move').sum()} move, {(df['state']=='stop').sum()} stop)")
    else:
        df = None

    # Load model and configure (same as predict_copenhagen.py)
    from modedetect import ModeDetector, ModeDetectConfig

    print(f"\nLoading model...")
    model = ModeDetector.load(args.model)
    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None
    model.config.postprocess_enabled = True
    model.config.pelt_min_size = 10

    gtfs_dir = select_gtfs_dir(Path(args.gtfs_dir), args.year, args.month)
    if gtfs_dir:
        model.config = ModeDetectConfig(**{**model.config.__dict__, "gtfs_dir": gtfs_dir})
    if args.osm_dir and Path(args.osm_dir).exists():
        model.config = ModeDetectConfig(**{**model.config.__dict__, "osm_routes_dir": Path(args.osm_dir)})

    # Run prediction
    gps_for_model = trips_df[["trip_key", "timestamp", "latitude", "longitude"]].copy()
    print(f"Running predict_proba on {len(gps_for_model)} points...")
    proba = model.predict_proba(gps_for_model, segment=True)
    proba_cols = [c for c in proba.columns if c not in ("trip_key", "segment")]
    proba["predicted_mode"] = proba[proba_cols].idxmax(axis=1)
    proba["confidence"] = proba[proba_cols].max(axis=1)

    # === THE MAPPING (same as predict_copenhagen.py) ===
    seg_gps = model.segmented_gps()
    seg_gps = seg_gps[["trip_key", "timestamp", "segment"]].copy()
    seg_preds = seg_gps.merge(
        proba[["trip_key", "segment", "predicted_mode", "confidence"]],
        on=["trip_key", "segment"], how="left",
    )

    # Extract aid from model's trip_key
    seg_preds["aid"] = seg_preds["trip_key"].str.replace(r"_trip_.*$", "", regex=True)

    # Make segment numbers unique within each original trip
    orig_trip = seg_preds["trip_key"].str.replace(r"__\d+$", "", regex=True)
    seg_key = seg_preds["trip_key"] + "_s" + seg_preds["segment"].astype(int).astype(str)
    new_seg = seg_preds["segment"].copy()
    for orig, grp in seg_preds.groupby(orig_trip, sort=False):
        codes, _ = pd.factorize(seg_key.loc[grp.index], sort=False)
        new_seg.loc[grp.index] = codes
    seg_preds["segment"] = new_seg

    # Map to output via (aid, timestamp)
    lookup = seg_preds[["aid", "timestamp", "segment", "predicted_mode", "confidence"]].copy()
    lookup = lookup.rename(columns={"timestamp": "t"})
    lookup = lookup.drop_duplicates(subset=["aid", "t"], keep="first")

    out_target = df if df is not None else trips_df
    out_target["predicted_mode"] = pd.array([pd.NA] * len(out_target), dtype="string")
    out_target["segment"] = np.nan
    out_target["confidence"] = np.nan

    merged = out_target[["aid", "t"]].reset_index().merge(
        lookup, on=["aid", "t"], how="left",
    )
    has_match = merged["predicted_mode"].notna().values
    out_target.loc[has_match, "predicted_mode"] = merged.loc[has_match, "predicted_mode"].values
    out_target.loc[has_match, "segment"] = merged.loc[has_match, "segment"].values
    out_target.loc[has_match, "confidence"] = merged.loc[has_match, "confidence"].values

    # === CHECKS ===
    print("\n" + "=" * 60)
    print("CHECK 1: Mode counts (model vs output)")
    print("=" * 60)
    model_counts = seg_preds["predicted_mode"].value_counts()
    output_counts = out_target["predicted_mode"].value_counts()
    print(f"  Model predictions:  {dict(model_counts)}")
    print(f"  Output predictions: {dict(output_counts)}")
    # Model has only move points; output has stop+move. So output counts
    # should be <= model counts (some model points may not match).
    for mode in model_counts.index:
        m = model_counts.get(mode, 0)
        o = output_counts.get(mode, 0)
        status = "OK" if o <= m else "LEAK!"
        print(f"    {mode}: model={m}, output={o} → {status}")

    print("\n" + "=" * 60)
    print("CHECK 2: Cross-user leakage")
    print("=" * 60)
    # For each user, check they only get predictions from their own trips
    n_leaks = 0
    for aid in sample_aids[:5]:
        user_out = out_target[out_target["aid"] == aid]
        user_model = seg_preds[seg_preds["aid"] == aid]
        user_modes = set(user_out["predicted_mode"].dropna().unique())
        model_modes = set(user_model["predicted_mode"].dropna().unique())
        extra = user_modes - model_modes
        if extra:
            print(f"  {aid[:8]}...: output has modes {extra} not in model → LEAK!")
            n_leaks += 1
        else:
            print(f"  {aid[:8]}...: OK (modes match)")
    if n_leaks == 0:
        print("  No cross-user leakage detected.")

    print("\n" + "=" * 60)
    print("CHECK 3: Segment collisions from gap splitting")
    print("=" * 60)
    # Check if any (aid, trip_id, segment) group has points from different model trip_keys
    out_with_tripkey = out_target[out_target["predicted_mode"].notna()].copy()
    if "trip_id" in out_with_tripkey.columns:
        # Count unique segments per (aid, trip_id)
        seg_counts = out_with_tripkey.groupby(["aid", "trip_id"])["segment"].nunique()
        # Compare with model's segments for same original trip
        model_seg_counts = seg_preds.groupby(orig_trip)["segment"].nunique()
        print(f"  Output: {len(seg_counts)} (aid, trip_id) groups")
        print(f"  Max segments per trip in output: {seg_counts.max()}")
        print(f"  Max segments per trip in model: {model_seg_counts.max()}")

    print("\n" + "=" * 60)
    print("CHECK 4: SUBWAY endpoint distances")
    print("=" * 60)
    subway_out = out_target[out_target["predicted_mode"] == "SUBWAY"]
    n_subway = len(subway_out)
    print(f"  SUBWAY points in output: {n_subway}")
    if n_subway > 0 and "trip_id" in subway_out.columns:
        # Compute endpoint distances to metro stations
        from modedetect.features.stops import load_gtfs_stops
        gtfs_path = gtfs_dir or Path(args.gtfs_dir)
        stops = load_gtfs_stops(gtfs_path)
        metro_mask = stops["route_type_set"].apply(lambda s: 1 in s if isinstance(s, list) else False)
        metro_stops = stops[metro_mask]
        if len(metro_stops) > 0:
            metro_rad = np.radians(metro_stops[["stop_lat", "stop_lon"]].values)
            tree = BallTree(metro_rad, metric="haversine")

            groups = subway_out.groupby(["aid", "trip_id", "segment"], sort=False)
            dists = []
            for _, grp in groups:
                grp = grp.sort_values("t")
                start = np.radians([[grp.iloc[0]["latitude"], grp.iloc[0]["longitude"]]])
                end = np.radians([[grp.iloc[-1]["latitude"], grp.iloc[-1]["longitude"]]])
                d_start = tree.query(start, k=1)[0][0][0] * EARTH_R
                d_end = tree.query(end, k=1)[0][0] * EARTH_R
                dists.append(max(d_start, d_end))

            dists = np.array(dists)
            n_segs = len(dists)
            n_far = (dists > 300).sum()
            print(f"  SUBWAY segments: {n_segs}")
            print(f"  Median MAX(start,end) distance: {np.median(dists):.0f}m")
            print(f"  > 300m: {n_far}/{n_segs}")
            if n_far > 0:
                print(f"  Worst: {dists.max():.0f}m")
        else:
            print("  No metro stops found in GTFS")
    elif n_subway == 0:
        print("  No SUBWAY predictions — constraint working or no metro-like trips in sample")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
