"""Step 1: load NetMob25, attach a trip key to every GPS point, split people.

GPS loading and linking are copied from validate_pipeline.py
(``load_raw_gps`` + ``link_gps_to_trips``), so the linked GPS is identical to
``checkpoints/gps_linked.parquet``. If you already have that file, pass it
with ``--from-checkpoint`` and the slow linking step is skipped.

The person split is what makes the held-out evaluation possible: the same
person repeats the same journeys, so their trips must not appear in both
training and test data.

Outputs (in ``$NETMOB_WORK_DIR/data``):
    gps_linked.parquet   GPS points with KEY, FILE_NAME (= person ID), timestamp
    person_split.csv     ID -> train / test

Usage:
    python prepare_data.py [--from-checkpoint PATH] [--test-frac 0.2] [--seed 0] [--max-files N]
"""

from __future__ import annotations

import argparse
import shutil
import time

import numpy as np
import pandas as pd

import common as C


def link_gps_to_trips(gps_df, trips_df):
    """Verbatim from validate_pipeline.py."""
    print("  Linking GPS points to trips via person ID + time windows...")

    trips = trips_df.copy()
    trips["start_time"] = pd.to_datetime(
        trips["Date_EMG"].astype(str) + " " + trips["Time_O"].astype(str),
        format="mixed", dayfirst=False, errors="coerce",
    )
    trips["end_time"] = pd.to_datetime(
        trips["Date_EMG"].astype(str) + " " + trips["Time_D"].astype(str),
        format="mixed", dayfirst=False, errors="coerce",
    )
    trips = trips.dropna(subset=["start_time", "end_time"])

    mask = trips["end_time"] < trips["start_time"]
    trips.loc[mask, "end_time"] += pd.Timedelta(days=1)

    gps_df = gps_df.copy()
    gps_df["timestamp"] = pd.to_datetime(
        gps_df["LOCAL DATETIME"], format="mixed", dayfirst=False, errors="coerce",
    )
    n_before = len(gps_df)
    gps_df = gps_df.dropna(subset=["timestamp"])
    if len(gps_df) < n_before:
        print(f"  Dropped {n_before - len(gps_df)} rows with unparseable timestamps")

    trips_by_person = trips.groupby("ID")[["KEY", "start_time", "end_time"]].apply(
        lambda x: x.values.tolist()
    ).to_dict()

    gps_df["KEY"] = pd.NA
    t0 = time.time()
    n_linked = 0
    n_persons = 0

    for pid, grp_idx in gps_df.groupby("FILE_NAME", sort=False).groups.items():
        pid_trips = trips_by_person.get(pid)
        if not pid_trips:
            continue
        n_persons += 1
        ts = gps_df.loc[grp_idx, "timestamp"]
        for key, start, end in pid_trips:
            match_mask = (ts >= start) & (ts <= end)
            matched_idx = grp_idx[match_mask]
            if len(matched_idx) > 0:
                gps_df.loc[matched_idx, "KEY"] = key
                n_linked += len(matched_idx)

    n_total = len(gps_df)
    gps_df = gps_df[gps_df["KEY"].notna()].copy()

    print(f"  Linked {n_linked:,} of {n_total:,} GPS points ({n_linked/n_total:.1%})")
    print(f"  Matched {n_persons} persons with trips")
    print(f"  Unique trips with GPS data: {gps_df['KEY'].nunique()}")
    print(f"  Linking took {time.time() - t0:.1f}s")
    return gps_df


def load_raw_gps(max_files=None):
    """Verbatim from validate_pipeline.py."""
    print("\n  Loading raw GPS CSVs...")
    csv_files = sorted(C.GPS_DIR.glob("*.csv"))
    if max_files:
        csv_files = csv_files[:max_files]

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if df.empty:
                continue
            df["FILE_NAME"] = f.stem
            dfs.append(df)
        except pd.errors.EmptyDataError:
            continue
    gps_df = pd.concat(dfs, ignore_index=True)

    trips_df = C.read_trips()
    print(f"  GPS: {gps_df.shape} from {len(csv_files)} files")
    print(f"  Trips: {trips_df.shape}")

    gps_df = link_gps_to_trips(gps_df, trips_df)
    return gps_df, trips_df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-checkpoint", type=str, default=None,
                    help="reuse validate_pipeline's checkpoints/gps_linked.parquet")
    ap.add_argument("--test-frac", type=float, default=0.2, help="share of people held out (default 0.2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-files", type=int, default=None, help="only read the first N GPS files (for testing)")
    args = ap.parse_args()

    if C.TRIPS_PATH is None or not C.TRIPS_PATH.exists():
        raise SystemExit(f"NETMOB_TRIPS_PATH is not set or does not exist: {C.TRIPS_PATH}")
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.from_checkpoint:
        shutil.copy(args.from_checkpoint, C.GPS_LINKED)
        gps = pd.read_parquet(C.GPS_LINKED, columns=[C.GPS_PERSON, C.TRIP_KEY])
        trips = C.read_trips()
        print(f"Copied {args.from_checkpoint} -> {C.GPS_LINKED}")
    else:
        if C.GPS_DIR is None or not C.GPS_DIR.exists():
            raise SystemExit(f"NETMOB_GPS_DIR is not set or does not exist: {C.GPS_DIR}")
        gps, trips = load_raw_gps(args.max_files)
        gps.to_parquet(C.GPS_LINKED, index=False)

    # Person split among people with at least one linked trip
    people = np.array(sorted(gps[C.GPS_PERSON].astype(str).unique()))
    rng = np.random.default_rng(args.seed)
    test_people = set(rng.choice(people, size=int(round(args.test_frac * len(people))), replace=False))
    split = pd.DataFrame({C.PERSON_ID: people,
                          "split": ["test" if p in test_people else "train" for p in people]})
    split.to_csv(C.SPLIT_CSV, index=False)

    linked_keys = set(gps[C.TRIP_KEY])
    t = trips[trips[C.TRIP_KEY].isin(linked_keys)].assign(ID=lambda d: d[C.PERSON_ID].astype(str))
    summary = t.merge(split, on=C.PERSON_ID).groupby("split").agg(
        people=(C.PERSON_ID, "nunique"), trips=(C.TRIP_KEY, "size"))
    print("\nSplit (trips with GPS):\n" + summary.to_string())
    print(f"\nWrote {C.GPS_LINKED} and {C.SPLIT_CSV}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
