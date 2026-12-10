"""Step 1: parse the Google Timeline export and split it into trips.

Reads every location record (position, time, accuracy and Google's top activity
type), keeps the Copenhagen area, and finds stops with infostop. A trip is a run of
moving points between two stops; a gap longer than TRIP_GAP_S inside a run starts
a new trip.

No GPS cleaning happens here. evaluate.py cleans the trips with modedetect's
``clean_gps`` (spike fix, thinning, stationary and unreliable-trip filters), as
in the NetMob evaluation.

Output: data/gps_trips.parquet with trip_key, timestamp (UTC), latitude, longitude,
accuracy, google_activity, google_confidence.

Usage:
    python prepare_data.py [--json "Location History.json"] [--start 2016-01-01] [--end 2020-12-31]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import common as C


def parse_timeline(path) -> pd.DataFrame:
    """Location records of a Takeout "Location History.json" / "Records.json"."""
    t0 = time.time()
    with open(path) as f:
        records = json.load(f)["locations"]
    print(f"{len(records):,} location records ({time.time() - t0:.0f}s to read)")

    rows = []
    for rec in records:
        if "timestampMs" in rec:
            ts = pd.Timestamp(int(rec["timestampMs"]), unit="ms")
        elif "timestamp" in rec:
            ts = pd.Timestamp(rec["timestamp"]).tz_convert("UTC").tz_localize(None)
        else:
            continue
        activity, confidence = None, np.nan
        if rec.get("activity"):
            acts = rec["activity"][0].get("activity", [])
            if acts:
                top = max(acts, key=lambda a: a.get("confidence", 0))
                activity, confidence = top["type"], top.get("confidence", np.nan)
        rows.append((ts, rec.get("latitudeE7", 0) / 1e7, rec.get("longitudeE7", 0) / 1e7,
                     rec.get("accuracy", np.nan), activity, confidence))

    df = pd.DataFrame(rows, columns=["timestamp", "latitude", "longitude", "accuracy",
                                     "google_activity", "google_confidence"])
    return df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def split_trips(df: pd.DataFrame) -> pd.DataFrame:
    """infostop stops; trips are the moving periods between them."""
    import infostop

    secs = (df["timestamp"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    coords = np.column_stack([df["latitude"].to_numpy(), df["longitude"].to_numpy(), secs.to_numpy()])
    t0 = time.time()
    labels = infostop.Infostop(r1=C.INFOSTOP_R1_M, r2=C.INFOSTOP_R1_M,
                               min_staying_time=C.INFOSTOP_MIN_STAY_S, min_size=2,
                               distance_metric="haversine").fit_predict(coords)
    moving = labels == -1
    print(f"infostop: {len(set(labels[~moving])):,} stop locations, "
          f"{moving.sum():,}/{len(labels):,} points moving ({time.time() - t0:.0f}s)")

    # How well do infostop's stops match Google's STILL? (points with a Google label)
    g = df["google_activity"].notna().to_numpy()
    still = (df["google_activity"] == "STILL").to_numpy()
    tp, fp, fn = (~moving & still & g).sum(), (~moving & ~still & g).sum(), (moving & still & g).sum()
    print(f"  stops vs Google STILL: precision {tp / max(tp + fp, 1):.1%}, recall {tp / max(tp + fn, 1):.1%}")

    gap = df["timestamp"].diff().dt.total_seconds().fillna(0).to_numpy() > C.TRIP_GAP_S
    start = moving & (~np.r_[False, moving[:-1]] | gap)
    trip_id = np.cumsum(start)
    out = df[moving].copy()
    out.insert(0, "trip_key", "trip_" + pd.Series(trip_id[moving], index=out.index).astype(str))
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=C.TIMELINE_JSON, help="Takeout location history (default: GT_TIMELINE_JSON)")
    ap.add_argument("--start", default=None, help="first day to keep (YYYY-MM-DD, UTC)")
    ap.add_argument("--end", default=None, help="last day to keep (YYYY-MM-DD, UTC)")
    args = ap.parse_args()
    if args.json is None:
        raise SystemExit("Set GT_TIMELINE_JSON in .env or pass --json.")

    df = parse_timeline(args.json)
    lat0, lat1, lon0, lon1 = C.BBOX
    keep = df["latitude"].between(lat0, lat1) & df["longitude"].between(lon0, lon1)
    if args.start:
        keep &= df["timestamp"] >= pd.Timestamp(args.start)
    if args.end:
        keep &= df["timestamp"] < pd.Timestamp(args.end) + pd.Timedelta(days=1)
    df = df[keep].reset_index(drop=True)
    print(f"{len(df):,} records in the Copenhagen area, "
          f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}; "
          f"{df['google_activity'].notna().mean():.0%} carry a Google activity")

    trips = split_trips(df)
    n_pts = trips.groupby("trip_key").size()
    print(f"{len(n_pts):,} trips ({(n_pts >= 10).sum():,} with at least 10 points)")

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(C.GPS_TRIPS, index=False)
    print(f"Wrote {C.GPS_TRIPS}")


if __name__ == "__main__":
    main()
