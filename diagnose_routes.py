"""Diagnose cycling/walking route matching — verify the full pipeline."""
import sys
sys.path.insert(0, ".")

import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path

from modedetect.features.routes import (
    build_route_balltree, fast_match, ALL_ROUTE_MODES, NETWORK_MODES, RouteBallTree
)

CACHE_PATH = Path("checkpoints/route_balltrees_filtered.pkl")

# ── 1. Check which parquets exist ──
routes_dir = Path("4_Route_Matching/osm_routes")
print("=" * 60)
print("1. PARQUET FILES")
print("=" * 60)
for mode in ALL_ROUTE_MODES:
    for suffix in [f"{mode}.parquet", f"{mode}_routes.parquet"]:
        p = routes_dir / suffix
        if p.exists():
            gdf = gpd.read_parquet(p)
            print(f"  {suffix}: {len(gdf)} ways, geom types: {gdf.geometry.geom_type.value_counts().to_dict()}")
            def _count_coords(g):
                if g.geom_type == 'LineString':
                    return len(g.coords)
                elif g.geom_type == 'MultiLineString':
                    return sum(len(l.coords) for l in g.geoms)
                return 0
            n_coords = sum(_count_coords(g) for g in gdf.geometry)
            print(f"    Total coordinates: {n_coords}")
            break
    else:
        print(f"  {mode}: NOT FOUND")

# ── 2. Build BallTrees with filtering (cached) ──
print(f"\n{'=' * 60}")
print("2. BALLTREE CONSTRUCTION (with infrastructure filtering)")
print("=" * 60)
trees = {}
if CACHE_PATH.exists():
    print(f"  Loading cached BallTrees from {CACHE_PATH}")
    with open(CACHE_PATH, "rb") as f:
        trees = pickle.load(f)
    for mode, rbt in trees.items():
        if rbt.tree is not None:
            print(f"  {mode}: BallTree with {rbt.tree.data.shape[0]} points (cached)")
else:
    for mode in ALL_ROUTE_MODES:
        pq = routes_dir / f"{mode}.parquet"
        if not pq.exists():
            pq = routes_dir / f"{mode}_routes.parquet"
        if not pq.exists():
            print(f"  {mode}: no parquet found")
            continue
        print(f"  Building {mode}...", end=" ", flush=True)
        # Apply filtering for cycling/walking
        nm = mode if mode in NETWORK_MODES else None
        rbt = build_route_balltree(pq, network_mode=nm)
        trees[mode] = rbt
        if rbt.tree is not None:
            print(f"BallTree with {rbt.tree.data.shape[0]} points")
        else:
            print(f"EMPTY")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(trees, f)
    print(f"  Saved cache to {CACHE_PATH}")

# ── 3. Load GPS + labels ──
print(f"\n{'=' * 60}")
print("3. LOAD DATA")
print("=" * 60)

gps_ckpt = Path("checkpoints/fit_steps/01_gps_motion.parquet")
if not gps_ckpt.exists():
    gps_ckpt = Path("checkpoints/gps_linked.parquet")

if not gps_ckpt.exists():
    print("  No GPS checkpoint found")
    sys.exit(1)

gps = pd.read_parquet(gps_ckpt)
print(f"  Loaded GPS: {len(gps)} points")

labels = None
for lpath in ["DATA_Feature_sets/base_motion_feature_set.parquet"]:
    p = Path(lpath)
    if p.exists():
        df = pd.read_parquet(p)
        if "MAIN_MODE" in df.columns and "TRIP_KEY" in df.columns:
            labels = df[["TRIP_KEY", "MAIN_MODE"]].drop_duplicates()
            break

lat_col = next(c for c in gps.columns if c.upper() in ("LATITUDE", "WLATITUDE"))
lon_col = next(c for c in gps.columns if c.upper() in ("LONGITUDE", "WLONGITUDE"))
tk_col = next(c for c in gps.columns if c.upper() in ("TRIP_KEY", "KEY"))
print(f"  Using: tk={tk_col}, lat={lat_col}, lon={lon_col}")

if labels is None:
    print("  No labels found")
    sys.exit(1)

# ── 4. Per-mode distribution of cycling/walking match_pct ──
# This is the key diagnostic: do BIKE trips have higher cycling_match_pct than CAR trips?
print(f"\n{'=' * 60}")
print("4. CYCLING/WALKING MATCH % BY TRUE MODE (100 trips per mode)")
print("=" * 60)

N_SAMPLE = 100
rng = np.random.RandomState(42)

for mode_label in ["BIKE", "CAR", "WALKING", "BUS", "SUBWAY", "TRAIN", "TRAMWAY"]:
    mode_trips = labels[labels["MAIN_MODE"] == mode_label]["TRIP_KEY"].values
    if len(mode_trips) == 0:
        continue
    sample_trips = rng.choice(mode_trips, min(N_SAMPLE, len(mode_trips)), replace=False)

    cyc_pcts = []
    walk_pcts = []
    for tk in sample_trips:
        trip_gps = gps[gps[tk_col] == tk]
        if len(trip_gps) == 0:
            continue
        lats = trip_gps[lat_col].astype(float).values
        lons = trip_gps[lon_col].astype(float).values

        for net_mode, pct_list in [("cycling", cyc_pcts), ("walking", walk_pcts)]:
            rbt = trees.get(net_mode)
            if rbt is None or rbt.is_empty:
                continue
            result = fast_match(rbt, lats, lons, search_radius_m=20)
            if result:
                pct_list.append(max(v[1] for v in result.values()))
            else:
                pct_list.append(0.0)

    if cyc_pcts:
        print(f"  {mode_label:10s} (n={len(cyc_pcts):3d}):  "
              f"cycling={np.mean(cyc_pcts):.3f} ±{np.std(cyc_pcts):.3f}  "
              f"[P25={np.percentile(cyc_pcts,25):.3f} P50={np.median(cyc_pcts):.3f} P75={np.percentile(cyc_pcts,75):.3f}]  "
              f"walking={np.mean(walk_pcts):.3f} ±{np.std(walk_pcts):.3f}  "
              f"[P25={np.percentile(walk_pcts,25):.3f} P50={np.median(walk_pcts):.3f} P75={np.percentile(walk_pcts,75):.3f}]")

# ── 5. Radius sweep ──
print(f"\n{'=' * 60}")
print("5. RADIUS SWEEP (cycling/walking match % by search radius)")
print("=" * 60)
for mode_label in ["BIKE", "CAR", "WALKING"]:
    mode_trips = labels[labels["MAIN_MODE"] == mode_label]["TRIP_KEY"].values
    if len(mode_trips) == 0:
        continue
    sample_trips = rng.choice(mode_trips, min(50, len(mode_trips)), replace=False)

    print(f"\n  {mode_label} ({len(sample_trips)} trips):")
    for radius in [10, 20, 30, 50]:
        cyc_pcts = []
        walk_pcts = []
        for tk in sample_trips:
            trip_gps = gps[gps[tk_col] == tk]
            if len(trip_gps) == 0:
                continue
            lats = trip_gps[lat_col].astype(float).values
            lons = trip_gps[lon_col].astype(float).values
            for net_mode, pct_list in [("cycling", cyc_pcts), ("walking", walk_pcts)]:
                rbt = trees.get(net_mode)
                if rbt is None or rbt.is_empty:
                    continue
                result = fast_match(rbt, lats, lons, search_radius_m=radius)
                if result:
                    pct_list.append(max(v[1] for v in result.values()))
                else:
                    pct_list.append(0.0)
        if cyc_pcts:
            print(f"    r={radius:3d}m: cycling={np.mean(cyc_pcts):.3f} ±{np.std(cyc_pcts):.3f}  "
                  f"walking={np.mean(walk_pcts):.3f} ±{np.std(walk_pcts):.3f}")
