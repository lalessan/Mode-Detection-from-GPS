"""Plot Copenhagen GPS users with infostop stop/trip detection.

Loads a week of data, filters by accuracy, runs infostop on top N users,
produces:
  - overview map with all users' trips
  - per-user maps with time slider (using point index for even stepping)

Usage:
    python plot_copenhagen_users.py --data-dir /data/COLINE_data/copenhague/ \
        --year 2023 --month 3 --days 7 --n-users 100 --max-acc 5 \
        --out-dir timeline_maps/copenhagen_users
"""

import argparse
import glob
import os

import folium
import infostop
import numpy as np
import pandas as pd
from folium.plugins import TimestampedGeoJson
from tqdm import tqdm


def load_data(data_dir, year, month, days, max_acc):
    """Load data for the first `days` days of a month, filtered by accuracy."""
    pattern = os.path.join(data_dir, str(year), f"{month:02d}", "**", "*.csv.gz")
    files = sorted(glob.glob(pattern, recursive=True))[:days]
    print(f"Loading {len(files)} files...")

    chunks = []
    for f in tqdm(files, desc="Loading", unit="file"):
        try:
            df = pd.read_csv(f, compression="gzip", sep="\t", dtype={"aid": str})
            chunks.append(df)
        except Exception as e:
            print(f"  Skip {f}: {e}")

    df = pd.concat(chunks, ignore_index=True)
    df["t"] = pd.to_datetime(df["timestamp"], unit="s")
    n_before = len(df)
    df = df[df["horizontal_accuracy"] <= max_acc].reset_index(drop=True)
    print(f"Loaded {n_before} pts → {len(df)} after acc<={max_acc}")
    print(f"Users: {df['aid'].nunique()}")
    return df


def run_infostop_user(udf):
    """Run infostop on one user. Returns labels array or None on failure."""
    udf = udf.sort_values("timestamp").reset_index(drop=True)
    if len(udf) < 10:
        return None

    ts = (udf["t"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    coords = np.column_stack([
        udf["latitude"].values, udf["longitude"].values, ts.values
    ])

    try:
        model = infostop.Infostop(
            r1=30, r2=30, min_staying_time=300,
            min_size=2, distance_metric="haversine",
        )
        labels = model.fit_predict(coords)
        return labels
    except Exception:
        return None


def assign_trips(labels, timestamps, latitudes, longitudes,
                 gap_max_s=300, min_points=10, min_duration_s=180,
                 min_range_m=150):
    """Assign trip IDs to move segments, split by time gaps, filtered.

    1. Contiguous blocks of -1 (move) labels
    2. Split further by time gaps > gap_max_s
    3. Filter out trips that are too short/brief/stationary
    """
    is_move = labels == -1
    ts = timestamps  # seconds since epoch

    # Initial segmentation: contiguous moves + time gap splits
    boundary = np.zeros(len(labels), dtype=bool)
    boundary[0] = is_move[0]
    for i in range(1, len(labels)):
        if is_move[i]:
            if not is_move[i - 1]:
                boundary[i] = True  # transition from stop to move
            elif (ts[i] - ts[i - 1]) > gap_max_s:
                boundary[i] = True  # time gap within move
    trip_ids = np.cumsum(boundary)
    trip_ids[~is_move] = -1

    # Filter trips
    unique_trips = set(trip_ids[trip_ids >= 0])
    valid_trips = set()
    for tid in unique_trips:
        mask = trip_ids == tid
        n_pts = mask.sum()
        if n_pts < min_points:
            continue
        t_trip = ts[mask]
        duration = t_trip[-1] - t_trip[0] if len(t_trip) > 1 else 0
        if duration < min_duration_s:
            continue
        # Spatial range: max distance from centroid
        lats = latitudes[mask]
        lons = longitudes[mask]
        clat, clon = lats.mean(), lons.mean()
        R = 6_371_000
        dlat = np.radians(lats - clat)
        dlon = np.radians(lons - clon)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(clat)) ** 2 * np.sin(dlon / 2) ** 2
        dists = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        if dists.max() < min_range_m:
            continue
        valid_trips.add(tid)

    # Zero out invalid trips
    for tid in unique_trips - valid_trips:
        trip_ids[trip_ids == tid] = -1

    # Renumber to sequential
    if valid_trips:
        remap = {old: new for new, old in enumerate(sorted(valid_trips))}
        for old, new in remap.items():
            trip_ids[trip_ids == old] = new

    return trip_ids


MODE_COLORS = {
    "BUS": "#e6194b",
    "CAR": "#3cb44b",
    "BIKE": "#4363d8",
    "WALKING": "#f58231",
    "SUBWAY": "#911eb4",
    "TRAIN": "#42d4f4",
    "TRAMWAY": "#f032e6",
    "ON_FOOT": "#f58231",
    "ON_BICYCLE": "#4363d8",
    "IN_VEHICLE": "#3cb44b",
}


def _fix_zigzag(df, angle_threshold=150, min_dist_m=10, max_passes=10):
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

            # Compute bearings between consecutive points
            dlat = np.radians(lats[1:] - lats[:-1])
            dlon = np.radians(lons[1:] - lons[:-1])
            lat1r = np.radians(lats[:-1])
            lat2r = np.radians(lats[1:])
            x = np.sin(dlon) * np.cos(lat2r)
            y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
            bearings = np.degrees(np.arctan2(x, y)) % 360  # len = n-1

            # Angle change between consecutive bearings
            if len(bearings) < 2:
                break
            delta = np.abs(bearings[1:] - bearings[:-1])  # len = n-2
            delta = np.minimum(delta, 360 - delta)

            # Also check minimum distance (don't remove stationary wiggles)
            dists_ab = _hav(lats[:-2], lons[:-2], lats[1:-1], lons[1:-1])
            dists_bc = _hav(lats[1:-1], lons[1:-1], lats[2:], lons[2:])

            # Mark interior points (index 1..n-2) where bearing reverses
            zigzag = (delta > angle_threshold) & (dists_ab > min_dist_m) & (dists_bc > min_dist_m)

            if not zigzag.any():
                break

            # Don't remove adjacent zigzag points in same pass (keep every other)
            keep = np.ones(n, dtype=bool)
            i = 0
            while i < len(zigzag):
                if zigzag[i]:
                    keep[i + 1] = False  # i+1 is the interior point
                    i += 2  # skip next to avoid removing neighbors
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
        print(f"  Zigzag fix: removed {total_removed} points ({100*total_removed/len(df):.1f}%)")
    return result


def _fix_gps_spikes(df, detour_ratio=2.5, min_detour_m=50.0):
    """Fix GPS spikes by interpolating coordinates (same as predict_copenhagen.py)."""
    from modedetect._geo import haversine_m as _hav

    total_fixed = 0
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

        all_dists = _hav(lats[:-1], lons[:-1], lats[1:], lons[1:])
        med_dist = np.median(all_dists) if len(all_dists) > 0 else 0
        threshold = max(med_dist * detour_ratio, min_detour_m)
        if len(all_dists) > 0 and all_dists[-1] > threshold:
            lats[-1], lons[-1] = lats[-2], lons[-2]
            trip_fixed += 1
        if len(all_dists) > 0 and all_dists[0] > threshold:
            lats[0], lons[0] = lats[1], lons[1]
            trip_fixed += 1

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
                if detour > min_detour_m and (d_ac < 1.0 or (d_ab + d_bc) / d_ac > detour_ratio):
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
            total_fixed += trip_fixed
        grp = grp.copy()
        grp["latitude"] = lats
        grp["longitude"] = lons
        results.append(grp)

    result = pd.concat(results)
    print(f"  GPS spike fix: {total_fixed} points interpolated")
    return result


def _thin_subsecond_points(df, min_interval_s=5.0):
    """Remove GPS points too close in time (same as predict_copenhagen.py)."""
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
        print(f"  Temporal thinning: dropped {len(drop_indices)} points ({100*len(drop_indices)/len(df):.1f}%)")
        return df.drop(index=drop_indices)
    return df


def predict_trips(user_results, model_path, gtfs_dir=None, osm_dir=None,
                   year=2023, month=1):
    """Run modedetect on all trips across all users.

    Returns dict: (uid, trip_id) -> predicted_mode
    """
    from modedetect import ModeDetector, ModeDetectConfig

    print(f"\nLoading model: {model_path}")
    model = ModeDetector.load(model_path)
    model.config.col_latitude = "latitude"
    model.config.col_longitude = "longitude"
    model.config.col_timestamp = "timestamp"
    model.config.col_trip_key = "trip_key"
    model.config.col_speed_kmh = None
    model.config.postprocess_enabled = True
    model.config.pelt_min_size = 10

    if gtfs_dir:
        from pathlib import Path
        from predict_copenhagen import select_gtfs_dir
        resolved = select_gtfs_dir(Path(gtfs_dir), year, month)
        if resolved:
            print(f"  GTFS: {resolved}")
            model.config = ModeDetectConfig(
                **{**model.config.__dict__, "gtfs_dir": resolved}
            )
        else:
            print(f"  Warning: no GTFS found for {year}-{month:02d} in {gtfs_dir}")
    if osm_dir:
        from pathlib import Path
        model.config = ModeDetectConfig(
            **{**model.config.__dict__, "osm_routes_dir": Path(osm_dir)}
        )

    # Collect all trips into one DataFrame
    all_trips = []
    for uid, udf, labels in user_results:
        udf = udf.reset_index(drop=True)
        ts_arr = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts_arr, udf["latitude"].values, udf["longitude"].values)
        for tid in set(trip_ids[trip_ids >= 0]):
            mask = trip_ids == tid
            trip_df = udf[mask].copy()
            trip_df["trip_key"] = f"{uid}_trip_{tid}"
            trip_df["timestamp"] = trip_df["t"]
            all_trips.append(trip_df[["trip_key", "timestamp", "latitude", "longitude"]])

    if not all_trips:
        print("No trips to predict")
        return {}

    gps = pd.concat(all_trips, ignore_index=True)
    n_trips = gps["trip_key"].nunique()
    n_before = len(gps)

    # GPS cleaning
    gps = _fix_zigzag(gps)
    gps = _fix_gps_spikes(gps)
    gps = _thin_subsecond_points(gps, min_interval_s=5.0)

    # Stationary recheck after spike fix
    from modedetect._geo import haversine_m as _hav
    drop_keys = set()
    for tk, grp in gps.groupby("trip_key"):
        lats, lons = grp["latitude"].values, grp["longitude"].values
        clat, clon = lats.mean(), lons.mean()
        dists = _hav(lats, lons, np.full_like(lats, clat), np.full_like(lons, clon))
        if dists.max() < 150:
            drop_keys.add(tk)
    if drop_keys:
        print(f"  Dropped {len(drop_keys)} newly-stationary trips after spike fix")
        gps = gps[~gps["trip_key"].isin(drop_keys)]

    # ── Trip diagnostics ────────────────────────────────────────────
    from modedetect._geo import haversine_m as _hav_diag
    trip_stats = []
    bad_keys = set()
    for tk, grp in gps.groupby("trip_key"):
        grp = grp.sort_values("timestamp")
        lats, lons = grp["latitude"].values, grp["longitude"].values
        ts = grp["timestamp"].values
        dt_s = np.diff(ts).astype("timedelta64[s]").astype(float)
        seg_dists = _hav_diag(lats[:-1], lons[:-1], lats[1:], lons[1:])
        total_dist = seg_dists.sum()
        duration = dt_s.sum()
        speeds = np.where(dt_s > 0, seg_dists / dt_s * 3.6, 0)  # km/h
        med_speed = np.median(speeds) if len(speeds) > 0 else 0
        p95_speed = np.percentile(speeds, 95) if len(speeds) > 0 else 0
        max_speed = speeds.max() if len(speeds) > 0 else 0

        # Flag suspicious: median > 150 km/h, or >50% of segments > 200 km/h,
        # or time jumps (median dt > 120s suggests misaligned streams)
        med_dt = np.median(dt_s) if len(dt_s) > 0 else 0
        pct_fast = (speeds > 200).mean() if len(speeds) > 0 else 0
        is_bad = (med_speed > 150 or pct_fast > 0.3 or
                  (med_dt > 120 and total_dist > 1000))

        trip_stats.append({
            "trip_key": tk, "n_pts": len(grp),
            "dist_km": total_dist / 1000, "dur_min": duration / 60,
            "med_speed": med_speed, "p95_speed": p95_speed,
            "max_speed": max_speed, "med_dt": med_dt,
            "pct_fast": pct_fast, "bad": is_bad,
        })
        if is_bad:
            bad_keys.add(tk)

    stats_df = pd.DataFrame(trip_stats)
    print(f"\n── Trip statistics ({len(stats_df)} trips) ──")
    print(f"  Distance (km):  median={stats_df['dist_km'].median():.1f}  "
          f"mean={stats_df['dist_km'].mean():.1f}  max={stats_df['dist_km'].max():.1f}")
    print(f"  Duration (min): median={stats_df['dur_min'].median():.1f}  "
          f"mean={stats_df['dur_min'].mean():.1f}  max={stats_df['dur_min'].max():.1f}")
    print(f"  Med speed (km/h): median={stats_df['med_speed'].median():.1f}  "
          f"mean={stats_df['med_speed'].mean():.1f}  max={stats_df['med_speed'].max():.1f}")
    print(f"  P95 speed (km/h): median={stats_df['p95_speed'].median():.1f}  "
          f"mean={stats_df['p95_speed'].mean():.1f}  max={stats_df['p95_speed'].max():.1f}")
    print(f"  Med dt (s):     median={stats_df['med_dt'].median():.1f}  "
          f"mean={stats_df['med_dt'].mean():.1f}  max={stats_df['med_dt'].max():.1f}")

    if bad_keys:
        print(f"\n  ⚠ {len(bad_keys)} suspicious trips flagged (unrealistic speed or sparse sampling):")
        bad_df = stats_df[stats_df["bad"]].sort_values("med_speed", ascending=False)
        for _, r in bad_df.head(10).iterrows():
            print(f"    {r['trip_key']}: {r['n_pts']} pts, {r['dist_km']:.1f}km, "
                  f"{r['dur_min']:.0f}min, med_speed={r['med_speed']:.0f}km/h, "
                  f"p95={r['p95_speed']:.0f}km/h, med_dt={r['med_dt']:.0f}s")
        if len(bad_df) > 10:
            print(f"    ... and {len(bad_df) - 10} more")
        # Remove bad trips
        gps = gps[~gps["trip_key"].isin(bad_keys)]
        print(f"  Removed {len(bad_keys)} bad trips, {gps['trip_key'].nunique()} remaining")

    n_trips_after = gps["trip_key"].nunique()
    print(f"\nCleaning: {n_before} pts → {len(gps)} pts, {n_trips} → {n_trips_after} trips")
    print(f"Predicting {n_trips_after} trips ({len(gps)} points)...")

    try:
        proba = model.predict_proba(gps, segment=True)
        proba_cols = [c for c in proba.columns if c not in ("trip_key", "segment")]
        proba["predicted_mode"] = proba[proba_cols].idxmax(axis=1)
        proba["confidence"] = proba[proba_cols].max(axis=1)

        # Get dominant mode per trip (most common across segments)
        seg_gps = model.segmented_gps()
        seg_preds = seg_gps[["trip_key", "segment"]].drop_duplicates().merge(
            proba[["trip_key", "segment", "predicted_mode", "confidence"]],
            on=["trip_key", "segment"], how="left",
        )

        # Per-segment predictions keyed by trip_key
        trip_modes = {}
        for tk, grp in seg_preds.groupby("trip_key"):
            # Most common mode weighted by segment count
            mode = grp["predicted_mode"].mode().iloc[0]
            conf = grp["confidence"].mean()
            trip_modes[tk] = (mode, conf)

        # Also store per-point predictions
        point_preds = {}
        seg_gps_full = model.segmented_gps()
        seg_gps_full = seg_gps_full.merge(
            proba[["trip_key", "segment", "predicted_mode"]],
            on=["trip_key", "segment"], how="left",
        )
        for tk, grp in seg_gps_full.groupby("trip_key"):
            point_preds[tk] = grp["predicted_mode"].values

        mode_counts = seg_preds["predicted_mode"].value_counts()
        print("Mode distribution (segments):")
        for mode, count in mode_counts.items():
            print(f"  {mode}: {count} segments")

        # Per-mode speed stats using trip_modes + trip_stats
        print("\nPer-mode trip statistics:")
        print(f"  {'Mode':<10} {'Trips':>6} {'Med spd':>8} {'P95 spd':>8} {'Med dist':>9} {'Med dur':>8} {'Med dt':>7}")
        for mode in mode_counts.index:
            mode_tks = {tk for tk, (m, _) in trip_modes.items() if m == mode}
            mode_stats = stats_df[stats_df["trip_key"].isin(mode_tks)]
            if len(mode_stats) == 0:
                continue
            print(f"  {mode:<10} {len(mode_stats):>6} "
                  f"{mode_stats['med_speed'].median():>7.1f} "
                  f"{mode_stats['p95_speed'].median():>7.1f} "
                  f"{mode_stats['dist_km'].median():>8.1f} "
                  f"{mode_stats['dur_min'].median():>7.1f} "
                  f"{mode_stats['med_dt'].median():>6.1f}")

        # Build cleaned trip coords: trip_key -> DataFrame with lat/lon/timestamp
        cleaned_trips = {}
        for tk, grp in gps.groupby("trip_key"):
            cleaned_trips[tk] = grp.sort_values("timestamp")

        return trip_modes, point_preds, cleaned_trips

    except Exception as e:
        print(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return {}, {}, {}


def _add_mode_legend(m):
    """Add an HTML legend for mode colors to a folium map."""
    from branca.element import MacroElement, Template
    legend_html = """
    {% macro html(this, kwargs) %}
    <div style="position:fixed; bottom:30px; left:10px; z-index:1000;
                background:white; padding:10px 14px; border-radius:6px;
                box-shadow:0 2px 6px rgba(0,0,0,0.3); font-size:13px;
                line-height:1.6; font-family:sans-serif;">
      <b>Mode</b><br>
      <span style="color:#e6194b;">&#9644;</span> BUS<br>
      <span style="color:#3cb44b;">&#9644;</span> CAR<br>
      <span style="color:#4363d8;">&#9644;</span> BIKE<br>
      <span style="color:#f58231;">&#9644;</span> WALKING<br>
      <span style="color:#911eb4;">&#9644;</span> SUBWAY<br>
      <span style="color:#42d4f4;">&#9644;</span> TRAIN<br>
      <span style="color:#f032e6;">&#9644;</span> TRAMWAY
    </div>
    {% endmacro %}
    """
    macro = MacroElement()
    macro._template = Template(legend_html)
    m.get_root().add_child(macro)


def make_overview_map(user_results, out_path, trip_modes=None, cleaned_trips=None):
    """One map with all users' trips as colored lines, stops as gray dots."""
    m = folium.Map(
        location=[55.68, 12.57], zoom_start=12,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )

    colors = [
        "red", "blue", "green", "purple", "orange", "darkred",
        "darkblue", "darkgreen", "cadetblue", "pink", "lightred",
        "lightblue", "lightgreen", "gray", "black",
    ]

    # Stops layer
    fg_stops = folium.FeatureGroup(name="All stops", show=False)
    # Trips layer
    fg_trips = folium.FeatureGroup(name="All trips", show=True)

    n_trips_total = 0
    for i, (uid, udf, labels) in enumerate(user_results):
        c = colors[i % len(colors)]
        is_move = labels == -1
        ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)

        # Stops
        stop_df = udf[~is_move]
        for _, row in stop_df.iterrows():
            folium.CircleMarker(
                [row["latitude"], row["longitude"]],
                radius=3, color="gray", fill=True, fill_opacity=0.3,
            ).add_to(fg_stops)

        # Trips as lines (use cleaned coords if available)
        unique_trips = set(trip_ids[trip_ids >= 0])
        for tid in unique_trips:
            tk = f"{uid}_trip_{tid}"
            if cleaned_trips and tk in cleaned_trips:
                trip_df = cleaned_trips[tk]
            else:
                mask = trip_ids == tid
                trip_df = udf[mask]
            if len(trip_df) < 2:
                continue
            coords = list(zip(trip_df["latitude"], trip_df["longitude"]))
            if trip_modes and tk in trip_modes:
                mode, conf = trip_modes[tk]
                tc = MODE_COLORS.get(mode, "#999999")
                popup = f"User {i}, trip {tid}: {mode} ({conf:.0%}), {len(trip_df)} pts"
            else:
                tc = "#999999"
                popup = f"User {i}, trip {tid}, no prediction, {len(trip_df)} pts"
            folium.PolyLine(
                coords, color=tc, weight=3, opacity=0.6, popup=popup,
            ).add_to(fg_trips)
            n_trips_total += 1

    fg_stops.add_to(m)
    fg_trips.add_to(m)
    if trip_modes:
        _add_mode_legend(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(out_path)
    print(f"Overview: {len(user_results)} users, {n_trips_total} trips → {out_path}")


def make_user_map(uid, udf, labels, out_path, user_idx, trip_modes=None, point_preds=None,
                   cleaned_trips=None):
    """Per-user map with time slider using point index for even stepping."""
    udf = udf.reset_index(drop=True)
    is_move = labels == -1
    ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
    trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)
    n_stops = len(set(labels[labels >= 0]))
    n_trips = len(set(trip_ids[trip_ids >= 0]))

    center = [udf["latitude"].mean(), udf["longitude"].mean()]
    m = folium.Map(
        location=center, zoom_start=14,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )

    # Color palette for trips
    trip_colors = [
        "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
        "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
        "#dcbeff", "#9A6324", "#800000", "#aaffc3", "#808000",
        "#000075", "#a9a9a9",
    ]

    # Map trip_id -> color (use mode color if available, else palette)
    unique_trips = sorted(set(trip_ids[trip_ids >= 0]))
    trip_color_map = {}
    trip_mode_map = {}
    for i, tid in enumerate(unique_trips):
        tk = f"{uid}_trip_{tid}"
        if trip_modes and tk in trip_modes:
            mode, conf = trip_modes[tk]
            trip_color_map[tid] = MODE_COLORS.get(mode, trip_colors[i % len(trip_colors)])
            trip_mode_map[tid] = f"{mode} ({conf:.0%})"
        else:
            trip_color_map[tid] = "#999999"
            trip_mode_map[tid] = "no prediction"

    # Static trip lines (use cleaned coords if available)
    fg_trips = folium.FeatureGroup(name=f"Trip lines ({n_trips} trips)", show=True)
    for tid in unique_trips:
        tk = f"{uid}_trip_{tid}"
        if cleaned_trips and tk in cleaned_trips:
            trip_df = cleaned_trips[tk]
        else:
            mask = trip_ids == tid
            trip_df = udf[mask]
        if len(trip_df) < 2:
            continue
        coords = list(zip(trip_df["latitude"], trip_df["longitude"]))
        tc = trip_color_map[tid]
        folium.PolyLine(
            coords, color=tc, weight=4, opacity=0.7,
            popup=f"Trip {tid}: {trip_mode_map[tid]} ({len(trip_df)} pts)",
        ).add_to(fg_trips)
    fg_trips.add_to(m)

    # Build lookup of cleaned points for time slider
    # For each trip, map original row indices to cleaned lat/lon
    cleaned_point_set = set()  # indices of original points removed by cleaning
    cleaned_coords = {}  # original_index -> (lat, lon) after spike fix
    if cleaned_trips:
        for tid in unique_trips:
            tk = f"{uid}_trip_{tid}"
            orig_mask = trip_ids == tid
            orig_indices = np.where(orig_mask)[0]
            if tk in cleaned_trips:
                ct = cleaned_trips[tk]
                # Cleaned trip has fewer points — mark removed ones
                # We can't perfectly map back, so use the cleaned trip for lines
                # and skip removed points from the slider
                cleaned_ts = set(ct["timestamp"].values)
                for oi in orig_indices:
                    t_val = udf.iloc[oi]["t"]
                    if t_val not in cleaned_ts:
                        cleaned_point_set.add(oi)

    # Time slider with fake timestamps (1 second per point for even stepping)
    base_time = pd.Timestamp("2023-01-01")
    features = []
    step = 0
    for i in range(len(udf)):
        # Skip points removed by cleaning
        if i in cleaned_point_set:
            continue

        row = udf.iloc[i]
        fake_time = (base_time + pd.Timedelta(seconds=step)).isoformat()
        step += 1
        real_time = row["t"].strftime("%Y-%m-%d %H:%M:%S")

        if is_move[i] and trip_ids[i] >= 0:
            color = trip_color_map.get(trip_ids[i], "blue")
            label = f"Trip {trip_ids[i]}: {trip_mode_map.get(trip_ids[i], '?')}"
        elif is_move[i]:
            color = "lightgray"
            label = "Move (filtered)"
        else:
            color = "gray"
            label = f"Stop {labels[i]}"

        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
            "properties": {
                "time": fake_time,
                "popup": f"{real_time} {label} acc={row.get('horizontal_accuracy', '?')}",
                "icon": "circle",
                "iconstyle": {
                    "fillColor": color, "fillOpacity": 0.8,
                    "stroke": "true", "color": color,
                    "radius": 6 if (is_move[i] and trip_ids[i] >= 0) else 3,
                },
            },
        })

    TimestampedGeoJson(
        {"type": "FeatureCollection", "features": features},
        period="PT1S", duration="P1D", add_last_point=True, auto_play=False,
        loop=False, max_speed=50, loop_button=True, time_slider_drag_update=True,
    ).add_to(m)

    if trip_modes:
        _add_mode_legend(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Plot Copenhagen GPS users with infostop")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=3)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--n-users", type=int, default=100)
    parser.add_argument("--max-acc", type=float, default=5.0)
    parser.add_argument("--out-dir", default="timeline_maps/copenhagen_users")
    parser.add_argument("--model", default=None, help="Path to modedetect model .zip")
    parser.add_argument("--gtfs-dir", default=None, help="GTFS directory")
    parser.add_argument("--osm-dir", default=None, help="OSM routes directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    df = load_data(args.data_dir, args.year, args.month, args.days, args.max_acc)

    # Top N users by point count
    pts = df.groupby("aid").size().sort_values(ascending=False)
    top_uids = pts.head(args.n_users).index.tolist()
    print(f"\nProcessing top {len(top_uids)} users (min {pts.iloc[min(len(top_uids)-1, len(pts)-1)]} pts)...")

    # Run infostop on each
    user_results = []
    for uid in tqdm(top_uids, desc="Infostop", unit="user"):
        udf = df[df["aid"] == uid].sort_values("timestamp").reset_index(drop=True)
        labels = run_infostop_user(udf)
        if labels is None:
            continue
        n_stops = len(set(labels[labels >= 0]))
        n_move = (labels == -1).sum()
        ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)
        n_trips = len(set(trip_ids[trip_ids >= 0]))
        user_results.append((uid, udf, labels))

    print(f"\n{len(user_results)} users with valid infostop results")

    # Print summary
    print("\n{:<5} {:<40} {:>6} {:>6} {:>6}".format("Rank", "User", "Pts", "Stops", "Trips"))
    for i, (uid, udf, labels) in enumerate(user_results[:20]):
        n_stops = len(set(labels[labels >= 0]))
        ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)
        n_trips = len(set(trip_ids[trip_ids >= 0]))
        print(f"{i:<5} {uid:<40} {len(udf):>6} {n_stops:>6} {n_trips:>6}")
    if len(user_results) > 20:
        print(f"... and {len(user_results) - 20} more")

    # Mode detection
    trip_modes, point_preds, cleaned_trips = {}, {}, {}
    if args.model:
        from pathlib import Path
        trip_modes, point_preds, cleaned_trips = predict_trips(
            user_results, Path(args.model),
            gtfs_dir=args.gtfs_dir, osm_dir=args.osm_dir,
            year=args.year, month=args.month,
        )

    # Overview map
    make_overview_map(user_results, os.path.join(args.out_dir, "overview.html"),
                      trip_modes=trip_modes, cleaned_trips=cleaned_trips)

    # Per-user maps (only for users with trips)
    n_with_trips = 0
    for i, (uid, udf, labels) in enumerate(tqdm(user_results, desc="User maps", unit="user")):
        ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)
        n_trips = len(set(trip_ids[trip_ids >= 0]))
        if n_trips > 0:
            out_path = os.path.join(args.out_dir, f"user_{i:03d}.html")
            make_user_map(uid, udf, labels, out_path, i,
                          trip_modes=trip_modes, point_preds=point_preds,
                          cleaned_trips=cleaned_trips)
            n_with_trips += 1

    print(f"\nDone: {n_with_trips} user maps with trips saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
