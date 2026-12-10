"""Approximate the 2014-2020 Copenhagen GTFS from the oldest archived feed.

Transitland's archive of the Rejseplanen feed starts in October 2022, and the
Google Timeline data is almost all from 2018-2019. The metro is what matters most
for the stop features, and its history is known:
  M3 Cityringen  opened 2019-09-29
  M4 Nordhavn    opened 2020-03-28 (M4 Sydhavn in 2024, not in the 2022-23 feeds)

This takes an archived feed (default: the 2023-Q1 one) and writes two versions:
  until-2019-09-28  without the M3 and M4 routes
  from-2019-09-29   without the M4 routes
Stations that only those routes served are removed; stations shared with M1/M2
(Kongens Nytorv, Frederiksberg) stay. Bus and rail changes since 2019 are not undone.

The output has a manifest.json in the layout of modedetect.data.download_gtfs, so
evaluate.py picks the version by each trip's date. Point GT_GTFS_DIR at it.

Usage:
    python make_gtfs_2019.py --feed ../data_copenhagen/gtfs_historical/2023-Q1/<feed>.zip \
        --out ../data_copenhagen/gtfs_2019_approx
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

PERIODS = [
    # (label, first day, last day, metro routes that did not exist yet)
    ("until-2019-09-28", "2014-01-01", "2019-09-28", {"M3", "M4"}),
    ("from-2019-09-29", "2019-09-29", "2020-12-31", {"M4"}),
]
# modedetect.features.stops.load_gtfs_stops reads only these
KEEP_FILES = ["stops.txt", "stop_times.txt", "trips.txt", "routes.txt", "agency.txt"]


def read(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(zf.open(name), dtype=str, keep_default_na=False)


def station_key(stops: pd.DataFrame) -> pd.Series:
    return stops["parent_station"].where(stops["parent_station"] != "", stops["stop_id"])


def without_routes(tables: dict, route_names: set[str]) -> tuple[dict, dict]:
    routes, trips, st, stops = (tables[n] for n in ("routes.txt", "trips.txt", "stop_times.txt", "stops.txt"))
    drop_routes = set(routes.loc[routes["route_short_name"].isin(route_names), "route_id"])
    drop_trips = set(trips.loc[trips["route_id"].isin(drop_routes), "trip_id"])
    st_new = st[~st["trip_id"].isin(drop_trips)]

    key = station_key(stops)
    key_of = dict(zip(stops["stop_id"], key))
    served_before = {key_of.get(s) for s in st["stop_id"].unique()}
    served_after = {key_of.get(s) for s in st_new["stop_id"].unique()}
    gone = served_before - served_after
    stops_new = stops[~key.isin(gone)]

    out = dict(tables)
    out["routes.txt"] = routes[~routes["route_id"].isin(drop_routes)]
    out["trips.txt"] = trips[~trips["trip_id"].isin(drop_trips)]
    out["stop_times.txt"] = st_new
    out["stops.txt"] = stops_new
    names = sorted(stops.loc[stops["stop_id"].isin(gone), "stop_name"].unique())
    info = {"routes_removed": len(drop_routes), "trips_removed": len(drop_trips),
            "stations_removed": len(gone), "station_names": names}
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feed", required=True, help="archived GTFS zip to start from")
    ap.add_argument("--out", required=True, help="output folder (gets one subfolder per period + manifest.json)")
    args = ap.parse_args()
    feed, out = Path(args.feed), Path(args.out)

    with zipfile.ZipFile(feed) as zf:
        tables = {n: read(zf, n) for n in KEEP_FILES if n in zf.namelist()}

    manifest = {"source_feed": str(feed), "note": __doc__.split("\n\n")[0],
                "feeds": [{"feed_id": "rejseplanen-2019-approx", "versions": []}]}
    for label, first, last, removed in PERIODS:
        version, info = without_routes(tables, removed)
        print(f"{label}: without {sorted(removed)}: {info['routes_removed']} routes, "
              f"{info['trips_removed']:,} trips, {info['stations_removed']} stations removed")
        print("  " + ", ".join(info["station_names"]))
        period_dir = out / label
        period_dir.mkdir(parents=True, exist_ok=True)
        target = period_dir / f"rejseplanen_{label}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, df in version.items():
                buf = io.StringIO()
                df.to_csv(buf, index=False)
                zf.writestr(name, buf.getvalue())
        manifest["feeds"][0]["versions"].append({
            "period": label, "period_start": first, "period_end": last,
            "file": f"{label}/{target.name}", "removed_routes": sorted(removed),
            "removed_stations": info["station_names"]})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
