"""Check whether SUBWAY predictions have endpoints near metro stations.

Loads the Copenhagen prediction output, finds all SUBWAY segments,
computes the distance from each segment's start/end GPS points to the
nearest metro station, and reports how many violate the 300m threshold.

Usage:
    python check_metro_endpoints.py \
        --input output_copenhagen/copenhagen_2023_03.parquet \
        --gtfs-dir data_copenhagen/gtfs_historical
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_R = 6_371_000  # metres


def load_metro_stops(gtfs_dir: Path) -> pd.DataFrame:
    """Load metro stops from GTFS, return DataFrame with stop_lat, stop_lon."""
    import zipfile, io

    all_stops = []
    all_routes = []
    all_stop_times = []
    all_trips = []

    for zf_path in sorted(gtfs_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zf_path) as zf:
                names = zf.namelist()
                if "stops.txt" in names:
                    all_stops.append(pd.read_csv(io.BytesIO(zf.read("stops.txt"))))
                if "routes.txt" in names:
                    all_routes.append(pd.read_csv(io.BytesIO(zf.read("routes.txt"))))
                if "trips.txt" in names:
                    all_trips.append(pd.read_csv(io.BytesIO(zf.read("trips.txt"))))
                if "stop_times.txt" in names:
                    all_stop_times.append(pd.read_csv(io.BytesIO(zf.read("stop_times.txt")),
                                                       usecols=["trip_id", "stop_id"]))
        except Exception as e:
            print(f"  Warning: {zf_path.name}: {e}")
        break  # one zip is enough for stop locations

    if not all_stops:
        raise RuntimeError(f"No stops.txt found in {gtfs_dir}")

    stops = pd.concat(all_stops).drop_duplicates("stop_id")
    routes = pd.concat(all_routes).drop_duplicates("route_id") if all_routes else pd.DataFrame()
    trips = pd.concat(all_trips).drop_duplicates("trip_id") if all_trips else pd.DataFrame()
    stop_times = pd.concat(all_stop_times).drop_duplicates() if all_stop_times else pd.DataFrame()

    # Find metro route_ids (route_type 1, or extended 400-499)
    if routes.empty:
        raise RuntimeError("No routes.txt found")

    metro_mask = routes["route_type"].isin([1]) | routes["route_type"].between(400, 499)
    metro_routes = routes.loc[metro_mask, "route_id"]
    print(f"  Metro routes: {len(metro_routes)}")

    # Metro trips
    metro_trips = trips[trips["route_id"].isin(metro_routes)]["trip_id"]
    print(f"  Metro trips: {len(metro_trips)}")

    # Metro stop_ids
    metro_stop_ids = stop_times[stop_times["trip_id"].isin(metro_trips)]["stop_id"].unique()
    print(f"  Metro stop_ids: {len(metro_stop_ids)}")

    # Also include parent stations
    if "parent_station" in stops.columns:
        parent_ids = stops[stops["stop_id"].isin(metro_stop_ids)]["parent_station"].dropna().unique()
        child_ids = stops[stops["parent_station"].isin(
            set(metro_stop_ids) | set(parent_ids)
        )]["stop_id"].unique()
        metro_stop_ids = np.unique(np.concatenate([metro_stop_ids, parent_ids, child_ids]))
        print(f"  Metro stop_ids (with parents/children): {len(metro_stop_ids)}")

    metro_stops = stops[stops["stop_id"].isin(metro_stop_ids)][["stop_id", "stop_lat", "stop_lon"]]
    metro_stops = metro_stops.dropna(subset=["stop_lat", "stop_lon"])
    print(f"  Metro stops with coords: {len(metro_stops)}")

    return metro_stops


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Prediction parquet")
    parser.add_argument("--gtfs-dir", required=True, help="GTFS directory")
    args = parser.parse_args()

    # Load predictions
    df = pd.read_parquet(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")
    print(f"Columns: {list(df.columns)}")

    # Check what columns are available
    has_segment = "segment" in df.columns
    has_mode = "predicted_mode" in df.columns
    has_lat = "latitude" in df.columns or "lat" in df.columns
    has_lon = "longitude" in df.columns or "lon" in df.columns

    lat_col = "latitude" if "latitude" in df.columns else "lat"
    lon_col = "longitude" if "longitude" in df.columns else "lon"
    ts_col = next((c for c in ["timestamp", "t", "time"] if c in df.columns), None)

    if not has_mode:
        print("ERROR: no 'predicted_mode' column found")
        return

    # Mode distribution
    print(f"\nMode distribution:")
    print(df["predicted_mode"].value_counts().to_string())

    # Find SUBWAY segments
    subway = df[df["predicted_mode"] == "SUBWAY"]
    print(f"\nSUBWAY points: {len(subway)}")
    if len(subway) == 0:
        print("No SUBWAY predictions — nothing to check.")
        return

    # Determine grouping columns — must include aid since trip_id repeats across users
    if "trip_key" in df.columns:
        id_cols = ["trip_key"]
    elif "aid" in df.columns and "trip_id" in df.columns:
        id_cols = ["aid", "trip_id"]
    elif "trip_id" in df.columns:
        id_cols = ["trip_id"]
    else:
        id_cols = ["aid"]

    group_cols = id_cols + (["segment"] if has_segment else [])

    if ts_col is None:
        print("WARNING: no timestamp column found, using row order")
        subway_sorted = subway
    else:
        subway_sorted = subway.sort_values(group_cols + [ts_col])

    grouped = subway_sorted.groupby(group_cols, sort=False)
    start_pts = grouped.agg({lat_col: "first", lon_col: "first"}).reset_index()
    end_pts = grouped.agg({lat_col: "last", lon_col: "last"}).reset_index()

    print(f"SUBWAY segments: {len(start_pts)}")

    # Load metro stops
    print(f"\nLoading metro stops from {args.gtfs_dir}...")
    metro_stops = load_metro_stops(Path(args.gtfs_dir))

    if metro_stops.empty:
        print("ERROR: no metro stops found!")
        return

    # Build BallTree from metro stops
    metro_rad = np.radians(metro_stops[["stop_lat", "stop_lon"]].values)
    tree = BallTree(metro_rad, metric="haversine")

    # Compute distances
    start_rad = np.radians(start_pts[[lat_col, lon_col]].astype("float64").values)
    end_rad = np.radians(end_pts[[lat_col, lon_col]].astype("float64").values)

    dist_start, _ = tree.query(start_rad, k=1)
    dist_end, _ = tree.query(end_rad, k=1)

    start_pts["dist_to_metro_m"] = dist_start.ravel() * EARTH_R
    end_pts["dist_to_metro_m"] = dist_end.ravel() * EARTH_R

    # Report
    print(f"\n{'='*60}")
    print("SUBWAY segment START distance to nearest metro station:")
    print(f"  min:    {start_pts['dist_to_metro_m'].min():.0f} m")
    print(f"  median: {start_pts['dist_to_metro_m'].median():.0f} m")
    print(f"  mean:   {start_pts['dist_to_metro_m'].mean():.0f} m")
    print(f"  max:    {start_pts['dist_to_metro_m'].max():.0f} m")
    print(f"  > 300m: {(start_pts['dist_to_metro_m'] > 300).sum()} / {len(start_pts)}")
    print(f"  > 1km:  {(start_pts['dist_to_metro_m'] > 1000).sum()} / {len(start_pts)}")
    print(f"  > 5km:  {(start_pts['dist_to_metro_m'] > 5000).sum()} / {len(start_pts)}")

    print(f"\nSUBWAY segment END distance to nearest metro station:")
    print(f"  min:    {end_pts['dist_to_metro_m'].min():.0f} m")
    print(f"  median: {end_pts['dist_to_metro_m'].median():.0f} m")
    print(f"  mean:   {end_pts['dist_to_metro_m'].mean():.0f} m")
    print(f"  max:    {end_pts['dist_to_metro_m'].max():.0f} m")
    print(f"  > 300m: {(end_pts['dist_to_metro_m'] > 300).sum()} / {len(end_pts)}")
    print(f"  > 1km:  {(end_pts['dist_to_metro_m'] > 1000).sum()} / {len(end_pts)}")
    print(f"  > 5km:  {(end_pts['dist_to_metro_m'] > 5000).sum()} / {len(end_pts)}")

    # Max of start/end (this is what the endpoint constraint checks)
    max_ep = np.maximum(start_pts["dist_to_metro_m"].values, end_pts["dist_to_metro_m"].values)
    print(f"\nSUBWAY segment MAX(start,end) distance:")
    print(f"  > 300m: {(max_ep > 300).sum()} / {len(max_ep)}  — these SHOULD have been caught by post-processing")
    print(f"  > 1km:  {(max_ep > 1000).sum()} / {len(max_ep)}")

    # Show worst offenders
    start_pts["max_ep_dist"] = max_ep
    worst = start_pts.nlargest(20, "max_ep_dist")
    print(f"\n20 worst SUBWAY segments (farthest from any metro station):")
    for _, row in worst.iterrows():
        cols_to_show = group_cols + ["max_ep_dist"]
        vals = {c: row[c] for c in cols_to_show if c in row.index}
        vals["start"] = f"({row[lat_col]:.4f}, {row[lon_col]:.4f})"
        print(f"  {vals}")

    # Check: are these in Copenhagen at all?
    cph_bbox = (55.55, 55.80, 12.30, 12.70)
    in_cph = (
        (start_pts[lat_col] >= cph_bbox[0]) & (start_pts[lat_col] <= cph_bbox[1]) &
        (start_pts[lon_col] >= cph_bbox[2]) & (start_pts[lon_col] <= cph_bbox[3])
    )
    print(f"\nSUBWAY segments inside Copenhagen bbox: {in_cph.sum()} / {len(start_pts)}")
    outside = ~in_cph
    if outside.any():
        print(f"  Outside Copenhagen: {outside.sum()} segments (these are likely wrong)")

    # Also check TRAIN
    train = df[df["predicted_mode"] == "TRAIN"]
    if len(train) > 0:
        if ts_col:
            train_sorted = train.sort_values(group_cols + [ts_col])
        else:
            train_sorted = train
        train_grouped = train_sorted.groupby(group_cols, sort=False)
        train_starts = train_grouped.agg({lat_col: "first", lon_col: "first"}).reset_index()
        train_ends = train_grouped.agg({lat_col: "last", lon_col: "last"}).reset_index()

        print(f"\n{'='*60}")
        print(f"TRAIN segments: {len(train_starts)}")

        # Use metro tree as rough check (many metro stops are also S-train)
        t_start_rad = np.radians(train_starts[[lat_col, lon_col]].astype("float64").values)
        t_end_rad = np.radians(train_ends[[lat_col, lon_col]].astype("float64").values)
        td_start, _ = tree.query(t_start_rad, k=1)
        td_end, _ = tree.query(t_end_rad, k=1)
        train_starts["dist_to_metro_m"] = td_start.ravel() * EARTH_R
        train_ends["dist_to_metro_m"] = td_end.ravel() * EARTH_R
        t_max_ep = np.maximum(train_starts["dist_to_metro_m"].values, train_ends["dist_to_metro_m"].values)

        print(f"TRAIN MAX(start,end) distance to nearest metro/rail station:")
        print(f"  median: {np.median(t_max_ep):.0f} m")
        print(f"  > 300m: {(t_max_ep > 300).sum()} / {len(t_max_ep)}")
        print(f"  > 1km:  {(t_max_ep > 1000).sum()} / {len(t_max_ep)}")
        print(f"  > 5km:  {(t_max_ep > 5000).sum()} / {len(t_max_ep)}")


if __name__ == "__main__":
    main()
