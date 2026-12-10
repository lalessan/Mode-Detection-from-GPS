"""Cut the OSM route networks down to the Copenhagen area, once.

The route parquets in data_copenhagen/osm_routes were extracted from the whole
of Denmark: walking and cycling have about 1.2-1.4 million ways each. Every
prediction run reads them and densifies every way to one point per 10 m before
building its BallTrees, which takes about 3.5 minutes on one core, for 1,260 trips.

This keeps the ways that intersect the Copenhagen box (common.BBOX) plus a
margin. Route matching only looks within route_search_radius_m (20 m) of each GPS
point, and all trips are inside the box, so the features do not change. The
small files (bus, tram, train and subway relations) are copied as they are.

Usage:
    python clip_osm.py --src ../data_copenhagen/osm_routes --out ../data_copenhagen/osm_routes_cph
    # then set GT_OSM_ROUTES_DIR to the output folder
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import geopandas as gpd

import common as C

MARGIN_DEG = 0.02          # about 2.2 km north-south, 1.3 km east-west at 55.7° N
MIN_ROWS_TO_CLIP = 10_000  # smaller files are copied unchanged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of OSM route parquets")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lat0, lat1, lon0, lon1 = C.BBOX

    for path in sorted(src.glob("*.parquet")):
        t0 = time.time()
        gdf = gpd.read_parquet(path)
        if len(gdf) < MIN_ROWS_TO_CLIP:
            shutil.copy2(path, out / path.name)
            print(f"{path.name}: {len(gdf):,} rows, copied")
            continue
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            raise SystemExit(f"{path.name}: expected EPSG:4326, got {gdf.crs}")
        kept = gdf.cx[lon0 - MARGIN_DEG:lon1 + MARGIN_DEG, lat0 - MARGIN_DEG:lat1 + MARGIN_DEG]
        kept.to_parquet(out / path.name)
        print(f"{path.name}: {len(gdf):,} -> {len(kept):,} rows ({time.time() - t0:.0f}s)")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
