"""Quick diagnostic: check point-level speeds by predicted mode."""
import pandas as pd
import numpy as np
from modedetect._geo import haversine_m

df = pd.read_parquet("output_copenhagen/copenhagen_2023_03.parquet")
move = df[df["state"] == "move"].copy()

print(f"=== Coverage ===")
n_move = len(move)
n_pred = move["predicted_mode"].notna().sum()
print(f"  Move points: {n_move:,}")
print(f"  With predictions: {n_pred:,} ({100*n_pred/n_move:.1f}%)")
print(f"  Without predictions: {n_move - n_pred:,} ({100*(n_move-n_pred)/n_move:.1f}%)")

move = move.dropna(subset=["predicted_mode"])
move = move.sort_values(["aid", "trip_id", "t"])

# Point-to-point speed
lats = move["latitude"].values.astype(float)
lons = move["longitude"].values.astype(float)
ts = move["t"].values

dist = haversine_m(np.roll(lats, 1), np.roll(lons, 1), lats, lons)
dt = np.diff(np.concatenate([[ts[0]], ts])).astype("timedelta64[s]").astype(float)

# Zero out at trip boundaries
trip_boundary = (move["aid"].values[1:] != move["aid"].values[:-1]) | \
                (move["trip_id"].values[1:] != move["trip_id"].values[:-1])
boundary = np.zeros(len(move), dtype=bool)
boundary[0] = True
boundary[1:] = trip_boundary
dist[boundary] = np.nan
dt[boundary] = np.nan

speed_kmh = np.where((dt > 0) & np.isfinite(dt), dist / dt * 3.6, np.nan)
move["speed_kmh"] = speed_kmh
move["dt_s"] = dt

# Filter to reasonable dt (no cross-gap speeds)
MAX_DT = 120  # seconds
print(f"\n=== Point-level speed by predicted mode (dt < {MAX_DT}s only) ===\n")
for mode in ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]:
    mask = (move["predicted_mode"] == mode) & (move["dt_s"] < MAX_DT) & (move["dt_s"] > 0)
    s = move.loc[mask, "speed_kmh"].dropna()
    if len(s) > 0:
        print(f"{mode:10s}  n={len(s):>8,}  median={s.median():5.1f}  "
              f"P25={s.quantile(0.25):5.1f}  P75={s.quantile(0.75):5.1f}  "
              f"P95={s.quantile(0.95):5.1f} km/h")

print(f"\n=== UNfiltered (all dt) for comparison ===\n")
for mode in ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]:
    s = move.loc[move["predicted_mode"] == mode, "speed_kmh"].dropna()
    if len(s) > 0:
        print(f"{mode:10s}  n={len(s):>8,}  median={s.median():5.1f}  "
              f"P25={s.quantile(0.25):5.1f}  P75={s.quantile(0.75):5.1f}  "
              f"P95={s.quantile(0.95):5.1f} km/h")

print(f"\n=== dt distribution within trips ===")
valid_dt = dt[np.isfinite(dt) & (dt > 0)]
for p in [5, 25, 50, 75, 90, 95, 99]:
    print(f"  P{p}: {np.percentile(valid_dt, p):.0f}s")
print(f"  Fraction dt > 120s: {(valid_dt > 120).sum() / len(valid_dt):.1%}")
print(f"  Fraction dt > 300s: {(valid_dt > 300).sum() / len(valid_dt):.1%}")

print(f"\n=== Segment column check ===")
segs = move["segment"]
print(f"  segment NaN: {segs.isna().sum()} / {len(segs)}")
print(f"  segment unique: {segs.nunique()}")
print(f"  Unique (trip_id, segment) combinations: "
      f"{move.groupby(['aid', 'trip_id', 'segment']).ngroups}")

print(f"\n=== Trips with vs without predictions ===")
all_move = df[df["state"] == "move"].copy()
all_move["trip_key"] = all_move["aid"].astype(str) + "_" + all_move["trip_id"].astype(int).astype(str)
trip_counts = all_move.groupby("trip_key").agg(
    n_pts=("latitude", "size"),
    n_pred=("predicted_mode", lambda x: x.notna().sum()),
).reset_index()
trip_counts["has_pred"] = trip_counts["n_pred"] > 0
print(f"  Total trips: {len(trip_counts)}")
print(f"  Trips with predictions: {trip_counts['has_pred'].sum()}")
print(f"  Trips without predictions: {(~trip_counts['has_pred']).sum()}")
no_pred = trip_counts[~trip_counts["has_pred"]]
print(f"  Trips w/o predictions — median n_pts: {no_pred['n_pts'].median():.0f}")
print(f"  Trips w/ predictions — median n_pts: {trip_counts[trip_counts['has_pred']]['n_pts'].median():.0f}")
