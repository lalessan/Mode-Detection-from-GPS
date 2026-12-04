"""Print GPS points with accuracy for a specific trip.

Loads from checkpoint parquet (which preserves the accuracy column).

Usage:
    python print_trip_accuracy.py trip_732
    python print_trip_accuracy.py trip_732 --city copenhagen
"""
import argparse
import sys
import pandas as pd
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("trip_key", help="e.g. trip_732")
parser.add_argument("--city", default="copenhagen")
args = parser.parse_args()

ckpt = Path(f"checkpoints_timeline_{args.city}")

# Try gps_infostop first (has original data before spike fix)
for name in ["gps_infostop.parquet", "gps_filtered.parquet"]:
    path = ckpt / name
    if path.exists():
        gps = pd.read_parquet(path)
        print(f"Loaded {name}: {len(gps)} points, {gps['trip_key'].nunique()} trips")
        break
else:
    print(f"No checkpoint parquet found in {ckpt}/")
    sys.exit(1)

trip = gps[gps["trip_key"] == args.trip_key].copy()
if len(trip) == 0:
    print(f"Trip {args.trip_key} not found. Total trips: {gps['trip_key'].nunique()}")
    sys.exit(1)

has_acc = "accuracy" in trip.columns

print(f"\n{args.trip_key}: {len(trip)} points")
header = f"{'timestamp':>26s}  {'lat':>10s}  {'lon':>10s}"
if has_acc:
    header += f"  {'acc(m)':>7s}"
header += f"  {'dt(s)':>7s}"
if "google_activity" in trip.columns:
    header += f"  {'google_activity'}"
print(header)
print("-" * len(header))

prev_ts = None
for _, r in trip.iterrows():
    dt = ""
    if prev_ts is not None:
        dt = f"{(r['timestamp'] - prev_ts).total_seconds():7.1f}"
    prev_ts = r["timestamp"]
    line = f"{str(r['timestamp']):>26s}  {r['latitude']:10.6f}  {r['longitude']:10.6f}"
    if has_acc:
        acc = r['accuracy']
        line += f"  {acc:7.0f}" if pd.notna(acc) else f"  {'N/A':>7s}"
    line += f"  {dt:>7s}"
    if "google_activity" in trip.columns:
        ga = r.get("google_activity", "")
        line += f"  {ga}"
    print(line)
