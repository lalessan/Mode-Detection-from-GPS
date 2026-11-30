"""
Download a single Île-de-France Mobilités GTFS snapshot from early 2023
(matching the GPS data period: 2022-10 to 2023-05) via the Transitland archive.

Needs a free Transitland API key: https://www.transit.land/ (sign in -> API key)
Usage:  TRANSITLAND_API_KEY=xxxx python get_idfm_gtfs_2022_2023.py
"""
import os, sys, requests

API = "https://transit.land/api/v2/rest"
FEED = "f-u09-paris~metro~bus~tram"
KEY = os.environ.get("TRANSITLAND_API_KEY") or sys.exit("Set TRANSITLAND_API_KEY")
TARGET_MONTH = "2023-01"  # middle of the GPS data period (2022-10 to 2023-05)
OUT = "idfm_gtfs_2022_2023"

# 1. Paginate feed versions (newest-first) until we find one from our target month
print(f"Looking for a GTFS snapshot from {TARGET_MONTH}...", flush=True)
params = {"apikey": KEY, "limit": 100}
found = None
page = 0
while not found:
    page += 1
    print(f"  page {page}...", flush=True)
    r = requests.get(f"{API}/feeds/{FEED}/feed_versions", params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    batch = data["feed_versions"]
    if not batch:
        break
    for v in batch:
        if v["fetched_at"].startswith(TARGET_MONTH):
            found = v
            break
    # If all versions on this page are before our target, stop
    if all(v["fetched_at"] < TARGET_MONTH for v in batch):
        print(f"  passed target month, stopping.", flush=True)
        break
    nxt = data.get("meta", {}).get("after")
    if not nxt:
        break
    params["after"] = nxt

if not found:
    sys.exit(f"No snapshot found for {TARGET_MONTH}")

print(f"Found: {found['sha1']}  fetched {found['fetched_at'][:10]}  "
      f"service {found.get('earliest_calendar_date')} -> {found.get('latest_calendar_date')}",
      flush=True)

# 2. Download it
os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, f"idfm_gtfs_{TARGET_MONTH}_{found['sha1'][:8]}.zip")
if os.path.exists(path):
    print(f"Already downloaded: {path}")
    sys.exit(0)

print("Downloading...", flush=True)
with requests.get(f"{API}/feed_versions/{found['sha1']}/download",
                  params={"apikey": KEY}, stream=True, timeout=600) as r:
    r.raise_for_status()
    downloaded = 0
    with open(path, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
            downloaded += len(chunk)
            print(f"\r  {downloaded / 1e6:.0f} MB", end="", flush=True)
    print(f"\nSaved: {path}")
