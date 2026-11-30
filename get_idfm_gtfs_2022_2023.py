"""
Download archived Île-de-France Mobilités (Paris region) GTFS snapshots for 2022-2023
from the Transitland feed archive.

Needs a free Transitland API key: https://www.transit.land/ (sign in -> API key)
Usage:  TRANSITLAND_API_KEY=xxxx python get_idfm_gtfs_2022_2023.py

Each IDFM GTFS only covers ~30 days of service, so this keeps one snapshot per month
(the first one fetched that month) to cover the whole period. Files are ~100+ MB each.
"""
import os, sys, requests

API = "https://transit.land/api/v2/rest"
FEED = "f-u09-paris~metro~bus~tram"
KEY = os.environ.get("TRANSITLAND_API_KEY") or sys.exit("Set TRANSITLAND_API_KEY")
START, END = "2022-01-01", "2024-01-01"
OUT = "idfm_gtfs_2022_2023"

# 1. List every archived version of the feed (paginated)
versions, params = [], {"apikey": KEY, "limit": 100}
while True:
    r = requests.get(f"{API}/feeds/{FEED}/feed_versions", params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    versions += data["feed_versions"]
    nxt = data.get("meta", {}).get("after")
    if not nxt or not data["feed_versions"]:
        break
    params["after"] = nxt

# 2. Keep the first snapshot fetched in each month of 2022-2023
monthly = {}
for v in sorted(versions, key=lambda v: v["fetched_at"]):
    if START <= v["fetched_at"] < END:
        monthly.setdefault(v["fetched_at"][:7], v)
print(f"{len(versions)} versions in archive, {len(monthly)} monthly snapshots in range")

# 3. Download them
os.makedirs(OUT, exist_ok=True)
for month, v in sorted(monthly.items()):
    path = os.path.join(OUT, f"idfm_gtfs_{month}_{v['sha1'][:8]}.zip")
    if os.path.exists(path):
        continue
    print(f"{month}: {v['sha1']}  service {v.get('earliest_calendar_date')} -> "
          f"{v.get('latest_calendar_date')}")
    with requests.get(f"{API}/feed_versions/{v['sha1']}/download",
                      params={"apikey": KEY}, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
