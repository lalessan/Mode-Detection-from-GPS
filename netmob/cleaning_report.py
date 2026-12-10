"""What modedetect's label-free clean_gps() does to NetMob25, per labelled mode.

Runs only the cleaning (minutes, no training) on every trip with GPS, so the
effect of each step can be checked before training the *_clean variants:
trips removed by each step and by each reliability check, and points kept.
Labels are used only to report the result.

Usage:
    python netmob/cleaning_report.py
"""

from __future__ import annotations

import logging
import time

import pandas as pd

import common as C
from modedetect.cleaning import clean_gps


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s — %(message)s", datefmt="%H:%M:%S")
    cfg = C.make_config("motion_clean")
    gps, trips = C.load_data("all")
    gps = gps[[C.TRIP_KEY, "timestamp", "LATITUDE", "LONGITUDE"]]

    trips = trips.drop_duplicates(C.TRIP_KEY)
    mode = trips.set_index(C.TRIP_KEY)[C.MAIN_MODE].replace(C.MODE_REMAP)
    mm_col = next((c for c in C.MULTI_MODAL_COLS if c in trips.columns), None)
    if mm_col:
        multi = trips.set_index(C.TRIP_KEY)[mm_col] == True  # noqa: E712
        mode = mode.where(~multi.reindex(mode.index, fill_value=False), "(multi-modal)")

    t0 = time.time()
    report: dict = {}
    clean = clean_gps(gps, cfg, report=report)
    print(f"clean_gps on {len(gps):,} points / {gps[C.TRIP_KEY].nunique():,} trips: {time.time() - t0:.0f}s")

    keys = pd.Index(gps[C.TRIP_KEY].unique())
    tab = pd.DataFrame({"mode": mode.reindex(keys).fillna("(no label)").to_numpy()}, index=keys)
    tab["trips"] = 1
    for step in ("stationary", "unreliable"):
        tab[f"drop_{step}"] = tab.index.isin(report[step]["trips_removed"])
    for check, ks in report["unreliable_reasons"].items():
        tab[f"  fails_{check}"] = tab.index.isin(ks)
    tab["kept"] = tab.index.isin(clean[C.TRIP_KEY].unique())

    by_mode = tab.groupby("mode").sum(numeric_only=True)
    by_mode.loc["TOTAL"] = by_mode.sum()
    by_mode["kept_%"] = (100 * by_mode["kept"] / by_mode["trips"]).round(1)
    print("\nTrips per labelled mode (a trip can fail several reliability checks):")
    print(by_mode.astype({c: int for c in by_mode.columns if c != "kept_%"}).to_string())

    pts_before = gps.groupby(C.TRIP_KEY).size()
    pts_after = clean.groupby(C.TRIP_KEY).size()
    dt_before = gps.sort_values([C.TRIP_KEY, "timestamp"]).groupby(C.TRIP_KEY)["timestamp"].diff().dt.total_seconds()
    dt_after = clean.groupby(C.TRIP_KEY)["timestamp"].diff().dt.total_seconds()
    print(f"\nPoints: {len(gps):,} → {len(clean):,}; median per kept trip "
          f"{pts_before.reindex(pts_after.index).median():.0f} → {pts_after.median():.0f}; "
          f"median sampling interval {dt_before.median():.0f} s → {dt_after.median():.0f} s")
    print("\nPoints per step:")
    for step, r in report.items():
        if "points_before" in r:
            print(f"  {step:11s} {r['points_before']:>12,} → {r['points_after']:>12,}")


if __name__ == "__main__":
    main()
