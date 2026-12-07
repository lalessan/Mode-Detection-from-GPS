"""Download historical GTFS feeds from Transitland for a geographic area.

Discovers all transit operators/feeds serving a bounding box, then downloads
one GTFS snapshot per time period (quarterly by default).

Output structure:
    output_dir/
        2023-Q1/
            feedname_2023-Q1_a1b2c3d4.zip
        2023-Q2/
            feedname_2023-Q2_e5f6g7h8.zip
        ...
        manifest.json

Usage:
    TRANSITLAND_API_KEY=xxxx python download_transitland_gtfs.py \
        --bbox 55.55 55.80 12.30 12.70 \
        --start 2023-01 --end 2025-12 \
        --output-dir data_copenhagen/gtfs_historical

    # Or use a city preset:
    TRANSITLAND_API_KEY=xxxx python download_transitland_gtfs.py \
        --city copenhagen --start 2023-01 --end 2025-12
"""

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

API = "https://transit.land/api/v2/rest"

CITY_PRESETS = {
    "copenhagen": {
        "bbox": (55.55, 55.80, 12.30, 12.70),
        "name": "copenhagen",
    },
    "paris": {
        "bbox": (48.80, 48.92, 2.22, 2.47),
        "name": "paris",
    },
}


def get_api_key() -> str:
    key = os.environ.get("TRANSITLAND_API_KEY")
    if not key:
        print("Set TRANSITLAND_API_KEY environment variable.")
        print("Get a free key at https://www.transit.land/ (sign in → API key)")
        sys.exit(1)
    return key


# ── Feed discovery ──────────────────────────────────────────────────


def discover_feeds(bbox: tuple, api_key: str) -> list[dict]:
    """Find all GTFS feeds whose geographic extent overlaps the bbox.

    Parameters
    ----------
    bbox : (lat_min, lat_max, lon_min, lon_max)

    Returns
    -------
    List of feed dicts with keys: id, onestop_id, name, ...
    """
    lat_min, lat_max, lon_min, lon_max = bbox
    # Transitland bbox format: lon_min,lat_min,lon_max,lat_max
    bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"

    all_feeds = []
    params = {"apikey": api_key, "limit": 100, "bbox": bbox_str}

    page = 0
    while True:
        page += 1
        print(f"  Discovering feeds (page {page})...", flush=True)
        r = requests.get(f"{API}/feeds", params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        batch = data.get("feeds", [])
        if not batch:
            break
        all_feeds.extend(batch)

        nxt = data.get("meta", {}).get("after")
        if not nxt:
            break
        params["after"] = nxt
        time.sleep(0.5)

    return all_feeds



def find_feeds_with_stops_in_bbox(bbox: tuple, api_key: str) -> dict[str, int]:
    """Query actual stops in the bbox and count which feeds they belong to.

    Returns {feed_onestop_id: stop_count} for feeds with stops in the area.
    """
    from collections import Counter
    lat_min, lat_max, lon_min, lon_max = bbox
    bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"

    feed_counts = Counter()
    params = {"apikey": api_key, "limit": 100, "bbox": bbox_str}

    # Fetch up to 500 stops to get a representative sample
    for page in range(5):
        r = requests.get(f"{API}/stops", params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        stops = data.get("stops", [])
        if not stops:
            break
        for stop in stops:
            for fv in stop.get("feed_versions", []):
                feed = fv.get("feed", {})
                fid = feed.get("onestop_id")
                if fid:
                    feed_counts[fid] += 1
        nxt = data.get("meta", {}).get("after")
        if not nxt:
            break
        params["after"] = nxt
        time.sleep(0.3)

    return dict(feed_counts)


# ── Feed versions ───────────────────────────────────────────────────


def fetch_all_versions(feed_id: str, api_key: str,
                       earliest_date: str = "2022-01",
                       latest_date: str = "2026-12") -> list[dict]:
    """Paginate through feed versions for a given feed.

    Fetches only the first page (100 versions). For feeds with many versions
    (updated daily), 100 recent versions is more than enough to cover any
    quarterly/monthly period. Returns only versions whose service window
    overlaps [earliest_date, latest_date] and isn't absurdly long (>2 years).
    """
    params = {"apikey": api_key, "limit": 100}

    print(f"    Fetching versions...", end=" ", flush=True)
    r = requests.get(f"{API}/feeds/{feed_id}/feed_versions",
                     params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    all_versions = data.get("feed_versions", [])
    print(f"{len(all_versions)} versions", flush=True)

    # If there are more pages AND we need older versions, fetch more
    # (only if latest versions don't cover our earliest_date)
    nxt = data.get("meta", {}).get("after")
    oldest_service_start = min(
        (v.get("earliest_calendar_date", "9999") for v in all_versions),
        default="9999"
    )
    max_extra_pages = 4
    extra = 0
    while nxt and oldest_service_start > earliest_date and extra < max_extra_pages:
        extra += 1
        params["after"] = nxt
        print(f"    Fetching versions page {extra + 1}...", end=" ", flush=True)
        r = requests.get(f"{API}/feeds/{feed_id}/feed_versions",
                         params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        batch = data.get("feed_versions", [])
        print(f"{len(batch)} versions", flush=True)
        if not batch:
            break
        all_versions.extend(batch)
        oldest_service_start = min(
            oldest_service_start,
            min(v.get("earliest_calendar_date", "9999") for v in batch)
        )
        nxt = data.get("meta", {}).get("after")
        time.sleep(0.5)

    # Filter to versions whose service window overlaps our target range
    filtered = []
    for v in all_versions:
        v_start = v.get("earliest_calendar_date", "")
        v_end = v.get("latest_calendar_date", "")
        # Keep if service window overlaps [earliest_date, latest_date]
        if v_end and v_end < earliest_date:
            continue  # service ended before our range
        if v_start and v_start > latest_date:
            continue  # service starts after our range
        # Skip service windows >2 years (likely aggregated/bogus)
        try:
            span = (date.fromisoformat(v_end) - date.fromisoformat(v_start)).days
            if span > 2 * 365:
                continue
        except (ValueError, TypeError):
            pass
        filtered.append(v)

    if len(filtered) < len(all_versions):
        print(f"    Filtered {len(all_versions)} → {len(filtered)} versions "
              f"(date range + sanity checks)")

    return filtered


# ── Version selection ───────────────────────────────────────────────


def generate_periods(start_month: str, end_month: str,
                     cadence: str = "quarterly") -> list[dict]:
    """Generate time periods between start and end months.

    Returns list of dicts with keys: label, start_date, end_date.
    """
    start_year, start_m = int(start_month[:4]), int(start_month[5:7])
    end_year, end_m = int(end_month[:4]), int(end_month[5:7])

    periods = []
    y, m = start_year, start_m

    while (y, m) <= (end_year, end_m):
        if cadence == "quarterly":
            q = (m - 1) // 3 + 1
            q_start_m = (q - 1) * 3 + 1
            q_end_m = q * 3
            label = f"{y}-Q{q}"
            period_start = date(y, q_start_m, 1)
            if q_end_m == 12:
                period_end = date(y, 12, 31)
            else:
                period_end = date(y, q_end_m + 1, 1) - timedelta(days=1)
            # Jump to next quarter
            if q_end_m >= 10:
                y, m = y + 1, 1
            else:
                m = q_end_m + 1
        elif cadence == "monthly":
            label = f"{y}-{m:02d}"
            period_start = date(y, m, 1)
            if m == 12:
                period_end = date(y, 12, 31)
                y, m = y + 1, 1
            else:
                period_end = date(y, m + 1, 1) - timedelta(days=1)
                m += 1
        elif cadence == "yearly":
            label = str(y)
            period_start = date(y, 1, 1)
            period_end = date(y, 12, 31)
            y += 1
            m = 1
        else:
            raise ValueError(f"Unknown cadence: {cadence}")

        # Avoid duplicates
        if not periods or periods[-1]["label"] != label:
            periods.append({
                "label": label,
                "start_date": period_start.isoformat(),
                "end_date": period_end.isoformat(),
            })

        if (y, m) > (end_year, end_m + 1):
            break

    return periods


def find_best_version_for_period(versions: list[dict],
                                 period: dict) -> dict | None:
    """Find the best feed version for a time period.

    Prefers versions whose calendar dates overlap the period.
    Among those, picks the one with the longest service span.
    Falls back to the version fetched closest to the period midpoint.
    """
    p_start = date.fromisoformat(period["start_date"])
    p_end = date.fromisoformat(period["end_date"])
    p_mid = p_start + (p_end - p_start) / 2

    def calendar_overlap(v):
        """Days of overlap between version's service and the period."""
        try:
            v_start = date.fromisoformat(v.get("earliest_calendar_date", ""))
            v_end = date.fromisoformat(v.get("latest_calendar_date", ""))
            overlap_start = max(v_start, p_start)
            overlap_end = min(v_end, p_end)
            return max(0, (overlap_end - overlap_start).days)
        except (ValueError, TypeError):
            return 0

    def fetched_distance(v):
        """Days between fetch date and period midpoint."""
        try:
            fetched = date.fromisoformat(v.get("fetched_at", "")[:10])
            return abs((fetched - p_mid).days)
        except (ValueError, TypeError):
            return 99999

    # First try: versions with calendar overlap
    with_overlap = [(v, calendar_overlap(v)) for v in versions]
    with_overlap = [(v, o) for v, o in with_overlap if o > 0]

    if with_overlap:
        return max(with_overlap, key=lambda x: x[1])[0]

    # Fallback: closest fetch date
    if versions:
        return min(versions, key=fetched_distance)

    return None


# ── Download ────────────────────────────────────────────────────────


def download_version(version: dict, out_path: Path, api_key: str):
    """Download a feed version zip."""
    if out_path.exists():
        print(f"      Already exists: {out_path.name}")
        return

    sha = version["sha1"]
    print(f"      Downloading {sha[:8]}...", end=" ", flush=True)
    with requests.get(
        f"{API}/feed_versions/{sha}/download",
        params={"apikey": api_key},
        stream=True,
        timeout=600,
    ) as r:
        r.raise_for_status()
        downloaded = 0
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                downloaded += len(chunk)
                print(f"\r      Downloading {sha[:8]}... {downloaded / 1e6:.1f} MB",
                      end="", flush=True)
    print(f" → {out_path.name}")


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Download historical GTFS feeds from Transitland for a geographic area",
    )
    parser.add_argument("--city", choices=list(CITY_PRESETS.keys()),
                        help="City preset (provides bbox)")
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
                        help="Bounding box (overrides --city)")
    parser.add_argument("--start", required=True, help="Start month (YYYY-MM)")
    parser.add_argument("--end", required=True, help="End month (YYYY-MM)")
    parser.add_argument("--cadence", default="quarterly",
                        choices=["monthly", "quarterly", "yearly"],
                        help="How often to sample feeds (default: quarterly)")
    parser.add_argument("--output-dir", required=True, help="Output directory for GTFS zips")
    parser.add_argument("--list-only", action="store_true",
                        help="Only list discovered feeds, don't download")
    args = parser.parse_args()

    api_key = get_api_key()

    # Determine bbox
    if args.bbox:
        bbox = tuple(args.bbox)
    elif args.city:
        bbox = CITY_PRESETS[args.city]["bbox"]
    else:
        parser.error("Provide --city or --bbox")

    city_name = args.city or "region"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Discover feeds
    print(f"\n{'='*60}")
    print(f"Discovering feeds in bbox {bbox}")
    print(f"{'='*60}")

    feeds = discover_feeds(bbox, api_key)
    print(f"\nFound {len(feeds)} feeds:")
    for f in feeds:
        onestop = f.get("onestop_id", "?")
        name = f.get("name", "?")
        # Get spec from nested structure
        spec = f.get("spec", "gtfs")
        print(f"  {onestop}  ({name})  spec={spec}")

    # Filter to GTFS feeds only (exclude GTFS-RT)
    gtfs_feeds = [f for f in feeds if f.get("spec", "gtfs") in ("gtfs", "GTFS")]
    print(f"\n{len(gtfs_feeds)} GTFS feeds (excluding realtime)")

    # Find which feeds have actual stops located in the bbox
    print(f"\nSampling stops in bbox to find relevant feeds...")
    feed_stop_counts = find_feeds_with_stops_in_bbox(bbox, api_key)
    for fid, cnt in sorted(feed_stop_counts.items(), key=lambda x: -x[1]):
        print(f"  {fid}: {cnt} stops")

    MIN_STOPS = 10
    relevant = []
    for f in gtfs_feeds:
        fid = f.get("onestop_id") or f.get("id")
        fname = f.get("name") or fid
        cnt = feed_stop_counts.get(fid, 0)
        if cnt >= MIN_STOPS:
            relevant.append(f)
            print(f"  keep  {fname} ({cnt} stops)")
        else:
            print(f"  skip  {fname} ({cnt} stops)")
    gtfs_feeds = relevant
    print(f"\n{len(gtfs_feeds)} feeds with ≥{MIN_STOPS} stops in the area")


    if args.list_only:
        return

    # Step 2: Generate time periods
    periods = generate_periods(args.start, args.end, args.cadence)
    print(f"\nTime periods ({args.cadence}): {[p['label'] for p in periods]}")

    # Step 3: For each feed, find and download versions
    manifest = {"bbox": list(bbox), "cadence": args.cadence, "feeds": []}

    for feed in gtfs_feeds:
        feed_id = feed.get("onestop_id") or feed.get("id")
        feed_name = feed.get("name") or feed_id
        # Sanitize name for filenames
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in feed_name)[:40]

        print(f"\n{'='*60}")
        print(f"Feed: {feed_name} ({feed_id})")
        print(f"{'='*60}")

        versions = fetch_all_versions(feed_id, api_key,
                                      earliest_date=args.start[:7],
                                      latest_date=args.end[:7])
        print(f"  Total versions: {len(versions)}")

        if not versions:
            print(f"  No versions found, skipping")
            continue

        feed_manifest = {
            "feed_id": feed_id,
            "feed_name": feed_name,
            "versions": [],
        }

        for period in periods:
            best = find_best_version_for_period(versions, period)
            if best is None:
                print(f"\n  {period['label']}: NO VERSION FOUND")
                continue

            sha = best["sha1"]
            cal_start = best.get("earliest_calendar_date", "?")
            cal_end = best.get("latest_calendar_date", "?")
            print(f"\n  {period['label']}: {sha[:8]}  service {cal_start} → {cal_end}")

            # Save into period subdirectory
            period_dir = out_dir / period["label"]
            period_dir.mkdir(exist_ok=True)
            fname = f"{safe_name}_{period['label']}_{sha[:8]}.zip"
            out_path = period_dir / fname

            download_version(best, out_path, api_key)
            time.sleep(1)  # rate limit

            feed_manifest["versions"].append({
                "period": period["label"],
                "period_start": period["start_date"],
                "period_end": period["end_date"],
                "file": f"{period['label']}/{fname}",
                "earliest_calendar_date": cal_start,
                "latest_calendar_date": cal_end,
                "sha1": sha,
            })

        manifest["feeds"].append(feed_manifest)

    # Step 4: Write manifest
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to {manifest_path}")

    # Summary
    total_zips = sum(len(fm["versions"]) for fm in manifest["feeds"])
    print(f"\n{'='*60}")
    print(f"Downloaded {total_zips} GTFS archives to {out_dir}/")
    print(f"Feeds: {len(manifest['feeds'])}")
    print(f"Periods: {[p['label'] for p in periods]}")


if __name__ == "__main__":
    main()
