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


def make_overview_map(user_results, out_path):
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

        # Trips as lines
        unique_trips = set(trip_ids[trip_ids >= 0])
        for tid in unique_trips:
            mask = trip_ids == tid
            trip_df = udf[mask]
            if len(trip_df) < 2:
                continue
            coords = list(zip(trip_df["latitude"], trip_df["longitude"]))
            folium.PolyLine(
                coords, color=c, weight=3, opacity=0.6,
                popup=f"User {i}, trip {tid}, {len(trip_df)} pts",
            ).add_to(fg_trips)
            n_trips_total += 1

    fg_stops.add_to(m)
    fg_trips.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(out_path)
    print(f"Overview: {len(user_results)} users, {n_trips_total} trips → {out_path}")


def make_user_map(uid, udf, labels, out_path, user_idx):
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

    # Map trip_id -> color
    unique_trips = sorted(set(trip_ids[trip_ids >= 0]))
    trip_color_map = {tid: trip_colors[i % len(trip_colors)] for i, tid in enumerate(unique_trips)}

    # Static trip lines
    fg_trips = folium.FeatureGroup(name=f"Trip lines ({n_trips} trips)", show=True)
    for tid in unique_trips:
        mask = trip_ids == tid
        trip_df = udf[mask]
        if len(trip_df) < 2:
            continue
        coords = list(zip(trip_df["latitude"], trip_df["longitude"]))
        tc = trip_color_map[tid]
        folium.PolyLine(
            coords, color=tc, weight=4, opacity=0.7,
            popup=f"Trip {tid} ({len(trip_df)} pts)",
        ).add_to(fg_trips)
    fg_trips.add_to(m)

    # Time slider with fake timestamps (1 second per point for even stepping)
    base_time = pd.Timestamp("2023-01-01")
    features = []
    for i in range(len(udf)):
        row = udf.iloc[i]
        fake_time = (base_time + pd.Timedelta(seconds=i)).isoformat()
        real_time = row["t"].strftime("%Y-%m-%d %H:%M:%S")

        if is_move[i] and trip_ids[i] >= 0:
            color = trip_color_map.get(trip_ids[i], "blue")
            label = f"Trip {trip_ids[i]}"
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
                "popup": f"{real_time} {label} acc={row['horizontal_accuracy']}",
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

    # Overview map
    make_overview_map(user_results, os.path.join(args.out_dir, "overview.html"))

    # Per-user maps (only for users with trips)
    n_with_trips = 0
    for i, (uid, udf, labels) in enumerate(tqdm(user_results, desc="User maps", unit="user")):
        ts = (udf["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
        trip_ids = assign_trips(labels, ts, udf["latitude"].values, udf["longitude"].values)
        n_trips = len(set(trip_ids[trip_ids >= 0]))
        if n_trips > 0:
            out_path = os.path.join(args.out_dir, f"user_{i:03d}.html")
            make_user_map(uid, udf, labels, out_path, i)
            n_with_trips += 1

    print(f"\nDone: {n_with_trips} user maps with trips saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
