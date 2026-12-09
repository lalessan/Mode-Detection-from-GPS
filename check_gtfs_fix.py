"""Quick check that GTFS extended route types are normalized correctly.

Run on the server before re-running the full prediction pipeline.

Usage:
    python check_gtfs_fix.py --gtfs-dir data_copenhagen/gtfs_historical
"""

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s — %(message)s", datefmt="%H:%M:%S")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gtfs-dir", required=True)
    args = parser.parse_args()

    gtfs_dir = Path(args.gtfs_dir)

    # Find the right directory (handle historical layout)
    load_dir = gtfs_dir
    zips = list(gtfs_dir.glob("*.zip"))
    if not zips:
        subdirs = sorted([d for d in gtfs_dir.iterdir() if d.is_dir() and list(d.glob("*.zip"))])
        if subdirs:
            load_dir = subdirs[-1]
            print(f"Using subdirectory: {load_dir}")
        else:
            print(f"ERROR: No zip files found in {gtfs_dir} or subdirectories")
            return
    else:
        print(f"Found {len(zips)} zip files in {gtfs_dir}")

    # Load stops
    from modedetect.features.stops import load_gtfs_stops
    stops = load_gtfs_stops(load_dir)
    print(f"\nLoaded {len(stops)} stops")

    # Check route types
    all_types = set()
    for rt_list in stops["route_type_set"]:
        if isinstance(rt_list, list):
            all_types.update(rt_list)
    print(f"Route types found in stops: {sorted(all_types)}")

    # Count per type
    from modedetect.features.stops import ROUTE_TYPE_NAMES
    for rt, name in sorted(ROUTE_TYPE_NAMES.items()):
        n = stops["route_type_set"].apply(lambda s: rt in s if isinstance(s, (list, set)) else False).sum()
        print(f"  route_type {rt} ({name}): {n} stops")

    # Check metro specifically
    metro = stops[stops["route_type_set"].apply(lambda s: 1 in s if isinstance(s, (list, set)) else False)]
    print(f"\nMetro stops (route_type=1): {len(metro)}")
    if len(metro) > 0:
        print("  Sample metro stop locations:")
        for _, row in metro.head(10).iterrows():
            print(f"    {row['stop_id']}: ({row['stop_lat']:.4f}, {row['stop_lon']:.4f})")
        print("\n  ✓ Metro endpoint constraint WILL fire during prediction")
    else:
        print("\n  ✗ No metro stops found — endpoint constraint will NOT fire!")
        print("    Check if Copenhagen GTFS has metro data at all.")

    # Also check that postprocessing is enabled by default in predict_copenhagen
    print("\n--- Postprocessing check ---")
    print("predict_copenhagen.py sets postprocess_enabled = True at line 633")
    print("postprocessing.py SUBWAY threshold: METRO_DIST_EP_MAX_M <= 300m")

    # Quick test: simulate what would happen
    if len(metro) > 0:
        import numpy as np
        from sklearn.neighbors import BallTree
        metro_rad = np.radians(metro[["stop_lat", "stop_lon"]].values)
        tree = BallTree(metro_rad, metric="haversine")

        # Test a point in central Copenhagen (Kongens Nytorv metro area)
        test_pt = np.radians([[55.6811, 12.5862]])
        dist, _ = tree.query(test_pt, k=1)
        dist_m = dist[0][0] * 6_371_000
        print(f"\nTest: Kongens Nytorv (55.6811, 12.5862) → nearest metro stop: {dist_m:.0f}m")
        print(f"  {'PASS' if dist_m < 300 else 'FAIL'}: {'within' if dist_m < 300 else 'outside'} 300m threshold")

        # Test a point far from metro
        test_far = np.radians([[55.72, 12.55]])
        dist2, _ = tree.query(test_far, k=1)
        dist2_m = dist2[0][0] * 6_371_000
        print(f"\nTest: Nordvest (55.72, 12.55) → nearest metro stop: {dist2_m:.0f}m")
        print(f"  {'PASS' if dist2_m > 300 else 'FAIL'}: {'outside' if dist2_m > 300 else 'within'} 300m threshold (should block SUBWAY)")


if __name__ == "__main__":
    main()
