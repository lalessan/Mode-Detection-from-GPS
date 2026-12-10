"""Step 1: read the raw GPS one month at a time and split each device's points into trips.

Per month: read every ``location-*.csv.gz`` under ``<COLINE_RAW_DIR>/<year>/<month>/``,
drop points with a horizontal accuracy worse than 10 m, and run infostop on each
device (``aid``) separately. Stops are places where the device stays at least
5 min within 30 m; a trip is the movement between two stops, and a gap longer
than 5 min starts a new one. Moving periods with fewer than 10 points, shorter
than 3 min, or that never get 150 m from their centroid are not trips.
These are the settings of the old ``predict_copenhagen.py`` (git tag pre-cleanup).

No GPS cleaning happens here. predict.py cleans the trips with modedetect's
``clean_gps`` (zigzag and spike fix, thinning, stationary and unreliable-trip
filters), as in the NetMob evaluation.

Output, per month:
  data/trips_<YYYY>_<MM>.parquet   moving points of the trips: trip_key ('<aid>_trip_<n>'),
                                   aid, timestamp (UTC), latitude, longitude, accuracy
  data/trips_<YYYY>_<MM>.json      counts: files, points read and kept, devices, stop /
                                   trip / short-move points, trips

Usage:
    python prepare_data.py                              # every month under COLINE_RAW_DIR
    python prepare_data.py --years 2023 --months 3      # one month
    python prepare_data.py --overwrite                  # redo months already in data/
    COLINE_WORK_DIR=/path/to/other python prepare_data.py --max-accuracy 30   # looser accuracy cut, kept apart
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import common as C

EMPTY = pd.DataFrame(columns=["trip_key", "aid", "timestamp", "latitude", "longitude", "accuracy"])


def raw_months(root: Path, years=None, months=None) -> list[tuple[int, int]]:
    """(year, month) folders under root."""
    out = []
    for ydir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        for mdir in sorted(p for p in ydir.iterdir() if p.is_dir() and p.name.isdigit()):
            y, m = int(ydir.name), int(mdir.name)
            if (not years or y in years) and (not months or m in months):
                out.append((y, m))
    return out


def load_month(root: Path, year: int, month: int) -> tuple[pd.DataFrame, dict]:
    files = sorted((root / str(year) / f"{month:02d}").rglob("location-*.csv.gz"))
    chunks, failed = [], 0
    for f in tqdm(files, desc=f"reading {year}/{month:02d}", unit="file"):
        try:
            chunks.append(pd.read_csv(f, compression="gzip", sep="\t", usecols=C.RAW_COLUMNS,
                                      dtype={"aid": str}))
        except Exception as e:  # a corrupt file should not stop the month
            print(f"  could not read {f.name}: {e}")
            failed += 1
    counts = {"files": len(files), "files_failed": failed}
    if not chunks:
        return EMPTY.copy(), counts
    df = pd.concat(chunks, ignore_index=True).rename(columns={"horizontal_accuracy": "accuracy"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")   # UTC, naive
    df = df.dropna(subset=["timestamp", "latitude", "longitude"])
    counts["points_read"] = int(len(df))
    df = df[df["accuracy"] <= C.MAX_ACCURACY_M].reset_index(drop=True)
    counts["points_accurate"] = int(len(df))
    counts["devices"] = int(df["aid"].nunique())
    return df, counts


def split_device(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """infostop on one device; the moving points of its trips, numbered in time order."""
    import infostop

    dev = dev.sort_values("timestamp", kind="mergesort")
    valid = (dev["latitude"].between(-90, 90) & dev["longitude"].between(-180, 180)
             & ~((dev["latitude"] == 0) & (dev["longitude"] == 0)))
    dev = dev[valid].reset_index(drop=True)
    counts = {"stop": 0, "move": 0, "move_short": 0, "trips": 0, "infostop_failed": 0}
    if len(dev) < 2:
        return EMPTY.copy(), counts

    secs = ((dev["timestamp"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")).to_numpy()
    coords = np.column_stack([dev["latitude"].to_numpy(), dev["longitude"].to_numpy(), secs])
    try:
        labels = infostop.Infostop(r1=C.INFOSTOP_R1_M, r2=C.INFOSTOP_R1_M,
                                   min_staying_time=C.INFOSTOP_MIN_STAY_S, min_size=2,
                                   distance_metric="haversine").fit_predict(coords)
    except Exception:
        counts["infostop_failed"] = 1
        return EMPTY.copy(), counts

    moving = labels == -1
    counts["stop"] = int((~moving).sum())
    if not moving.any():
        return EMPTY.copy(), counts
    gap = np.r_[0.0, np.diff(secs)] > C.TRIP_GAP_S
    start = moving & (~np.r_[False, moving[:-1]] | gap)
    move = dev[moving].copy()
    move["run"] = np.cumsum(start)[moving]

    # Moving periods that are too short, too brief or never leave a small area are not trips
    lat, lon = move["latitude"].to_numpy(), move["longitude"].to_numpy()
    g = move.groupby("run")
    centre_lat, centre_lon = g["latitude"].transform("mean"), g["longitude"].transform("mean")
    move["_r"] = C.NC.haversine_m(lat, lon, centre_lat.to_numpy(), centre_lon.to_numpy())
    per = move.groupby("run").agg(n=("timestamp", "size"), t0=("timestamp", "min"),
                                  t1=("timestamp", "max"), r=("_r", "max"))
    ok = ((per["n"] >= C.MIN_TRIP_POINTS)
          & ((per["t1"] - per["t0"]).dt.total_seconds() >= C.MIN_TRIP_DURATION_S)
          & (per["r"] >= C.MIN_TRIP_RANGE_M))
    keep = move["run"].isin(per.index[ok])
    counts["move"], counts["move_short"] = int(keep.sum()), int((~keep).sum())
    counts["trips"] = int(ok.sum())

    move = move[keep]
    number = {run: i for i, run in enumerate(per.index[ok])}
    aid = str(move["aid"].iloc[0]) if len(move) else ""
    move["trip_key"] = aid + "_trip_" + move["run"].map(number).astype(str)
    return move[EMPTY.columns].reset_index(drop=True), counts


def prepare_month(year: int, month: int, n_jobs: int) -> None:
    t0 = time.time()
    df, counts = load_month(C.RAW_DIR, year, month)
    print(f"{year}/{month:02d}: {counts.get('points_read', 0):,} points, "
          f"{counts.get('points_accurate', 0):,} with accuracy <= {C.MAX_ACCURACY_M:g} m, "
          f"{counts.get('devices', 0):,} devices")

    devices = [g for _, g in df.groupby("aid", sort=False)]
    if n_jobs > 1 and len(devices) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results = list(tqdm(pool.map(split_device, devices,
                                         chunksize=max(1, len(devices) // (n_jobs * 4))),
                                total=len(devices), desc="infostop", unit="device"))
    else:
        results = [split_device(d) for d in tqdm(devices, desc="infostop", unit="device")]

    trips = pd.concat([r[0] for r in results], ignore_index=True) if results else EMPTY.copy()
    for k in ("stop", "move", "move_short", "trips", "infostop_failed"):
        counts[k + ("_points" if k in ("stop", "move", "move_short") else "")] = \
            int(sum(r[1][k] for r in results))
    counts["devices_with_trips"] = int(trips["aid"].nunique())
    counts["max_accuracy_m"] = C.MAX_ACCURACY_M
    counts["seconds"] = round(time.time() - t0)

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(C.trips_path(year, month), index=False)
    C.trips_path(year, month).with_suffix(".json").write_text(json.dumps(counts, indent=2))
    print(f"  {counts['trips']:,} trips ({counts['move_points']:,} points) from "
          f"{counts['devices_with_trips']:,} devices; {counts['stop_points']:,} stop points, "
          f"{counts['move_short_points']:,} short-move points ({counts['seconds']}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=C.RAW_DIR, type=Path, help="raw data root (default: COLINE_RAW_DIR)")
    ap.add_argument("--years", nargs="+", type=int, default=None)
    ap.add_argument("--months", nargs="+", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS, help="infostop worker processes")
    ap.add_argument("--overwrite", action="store_true", help="redo months that are already in data/")
    ap.add_argument("--max-accuracy", type=float, default=C.MAX_ACCURACY_M,
                    help=f"drop points with a worse horizontal accuracy, in m (default {C.MAX_ACCURACY_M:g}). "
                         "Data prepared with another value overwrites data/: set COLINE_WORK_DIR to keep both")
    args = ap.parse_args()
    if args.raw_dir is None:
        raise SystemExit("Set COLINE_RAW_DIR in .env or pass --raw-dir.")
    C.RAW_DIR = args.raw_dir
    C.MAX_ACCURACY_M = args.max_accuracy
    print(f"accuracy cut {C.MAX_ACCURACY_M:g} m, writing to {C.DATA_DIR}")

    todo = raw_months(C.RAW_DIR, args.years, args.months)
    done = [ym for ym in todo if C.trips_path(*ym).exists()]
    if not args.overwrite:
        todo = [ym for ym in todo if ym not in done]
    print(f"{len(todo)} months to prepare" + (f" ({len(done)} already done)" if done and not args.overwrite else ""))
    for y, m in todo:
        prepare_month(y, m, args.n_jobs)


if __name__ == "__main__":
    main()
