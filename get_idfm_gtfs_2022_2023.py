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

# 1. List feed versions (paginated, collect all then filter locally)
print("Fetching feed version list from Transitland...", flush=True)
versions, page = [], 0
params = {"apikey": KEY, "limit": 100}
while True:
    page += 1
    print(f"  page {page} ({len(versions)} versions so far)...", flush=True)
    r = requests.get(f"{API}/feeds/{FEED}/feed_versions", params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    batch = data["feed_versions"]
    versions += batch
    # Early stop: API returns newest-first, so stop once all are before our range
    if batch and all(v["fetched_at"] < START for v in batch):
        print(f"  all versions on page {page} are before {START}, stopping.", flush=True)
        break
    nxt = data.get("meta", {}).get("after")
    if not nxt or not batch:
        break
    params["after"] = nxt

# 2. Keep the first snapshot fetched in each month of 2022-2023
monthly = {}
for v in sorted(versions, key=lambda v: v["fetched_at"]):
    if START <= v["fetched_at"] < END:
        monthly.setdefault(v["fetched_at"][:7], v)
print(f"{len(versions)} total versions fetched, {len(monthly)} monthly snapshots in {START[:4]}-{END[:4]}")

# 3. Download them
os.makedirs(OUT, exist_ok=True)
for month, v in sorted(monthly.items()):
    path = os.path.join(OUT, f"idfm_gtfs_{month}_{v['sha1'][:8]}.zip")
    if os.path.exists(path):
        print(f"{month}: already downloaded", flush=True)
        continue
    print(f"{month}: {v['sha1']}  service {v.get('earliest_calendar_date')} -> "
          f"{v.get('latest_calendar_date')}", flush=True)
    with requests.get(f"{API}/feed_versions/{v['sha1']}/download",
                      params={"apikey": KEY}, stream=True, timeout=600) as r:
        r.raise_for_status()
        downloaded = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                downloaded += len(chunk)
                print(f"\r  {downloaded / 1e6:.0f} MB", end="", flush=True)
        print(f"  -> {path}")
