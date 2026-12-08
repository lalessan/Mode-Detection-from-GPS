"""Quick diagnostic: check point-level speeds by predicted mode."""
import pandas as pd
import numpy as np
from modedetect._geo import haversine_m

df = pd.read_parquet("output_copenhagen/copenhagen_2023_03.parquet")
move = df[df["state"] == "move"].dropna(subset=["predicted_mode"]).copy()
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

print("=== Point-level speed by predicted mode ===\n")
for mode in ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]:
    s = move.loc[move["predicted_mode"] == mode, "speed_kmh"].dropna()
    if len(s) > 0:
        print(f"{mode:10s}  n={len(s):>8,}  median={s.median():5.1f}  "
              f"P25={s.quantile(0.25):5.1f}  P75={s.quantile(0.75):5.1f}  "
              f"P95={s.quantile(0.95):5.1f} km/h")

print("\n=== Segment column check ===")
segs = move["segment"]
print(f"  segment NaN: {segs.isna().sum()} / {len(segs)}")
print(f"  segment unique: {segs.nunique()}")
print(f"  segment range: {segs.min()} - {segs.max()}")

print("\n=== Sample: 5 WALKING segments ===")
walk = move[move["predicted_mode"] == "WALKING"]
for tk, grp in list(walk.groupby(["aid", "trip_id", "segment"]))[:5]:
    s = grp["speed_kmh"].dropna()
    print(f"  {tk}  n_pts={len(grp)}  med_speed={s.median():.1f}  "
          f"dist={haversine_m(grp['latitude'].values[:-1], grp['longitude'].values[:-1], grp['latitude'].values[1:], grp['longitude'].values[1:]).sum()/1000:.2f} km")

print("\n=== Sampling rate (seconds between consecutive points) ===")
valid_dt = dt[(dt > 0) & np.isfinite(dt) & (dt < 600)]
print(f"  median dt: {np.median(valid_dt):.1f}s")
print(f"  P25 dt: {np.percentile(valid_dt, 25):.1f}s")
print(f"  P75 dt: {np.percentile(valid_dt, 75):.1f}s")
print(f"  P5 dt: {np.percentile(valid_dt, 5):.1f}s")
