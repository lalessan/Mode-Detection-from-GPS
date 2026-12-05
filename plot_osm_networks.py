"""Plot cycling and walking OSM networks on a folium map for visual inspection."""
import sys
sys.path.insert(0, ".")

import geopandas as gpd
import folium
from pathlib import Path
from shapely.geometry import LineString, MultiLineString

from modedetect.features.routes import NETWORK_FILTERS

routes_dir = Path("4_Route_Matching/osm_routes")

# ── Load and filter networks ──
networks = {}
for mode in ["cycling", "walking"]:
    for suffix in [f"{mode}.parquet", f"{mode}_routes.parquet"]:
        p = routes_dir / suffix
        if p.exists():
            gdf = gpd.read_parquet(p)
            # Apply same filter as pipeline
            filt = NETWORK_FILTERS[mode]
            import pandas as pd
            mask = pd.Series(False, index=gdf.index)
            for col, values in filt.items():
                if col in gdf.columns:
                    mask |= gdf[col].isin(values)
            gdf_filtered = gdf[mask]
            networks[mode] = (gdf, gdf_filtered)
            print(f"{mode}: {len(gdf)} total → {len(gdf_filtered)} filtered")
            if "highway" in gdf_filtered.columns:
                print(f"  highway types: {gdf_filtered['highway'].value_counts().to_dict()}")
            if "bicycle" in gdf_filtered.columns:
                vals = gdf_filtered["bicycle"].dropna().value_counts().to_dict()
                if vals:
                    print(f"  bicycle tags: {vals}")
            break

# ── Find center (use midpoint of cycling network bbox) ──
all_bounds = []
for mode, (_, gdf) in networks.items():
    b = gdf.total_bounds  # minx, miny, maxx, maxy
    all_bounds.append(b)

import numpy as np
bounds = np.array(all_bounds)
center_lat = (bounds[:, 1].min() + bounds[:, 3].max()) / 2
center_lon = (bounds[:, 0].min() + bounds[:, 2].max()) / 2

# ── Build map ──
m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=13,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
)

COLORS = {"cycling": "#3498db", "walking": "#e74c3c"}
MAX_WAYS = 50000  # cap per layer to keep file manageable

def geom_to_coords(geom):
    """Extract (lat, lon) coordinate lists from a geometry."""
    lines = []
    if geom.geom_type == "LineString":
        lines.append([(y, x) for x, y in geom.coords])
    elif geom.geom_type == "MultiLineString":
        for part in geom.geoms:
            lines.append([(y, x) for x, y in part.coords])
    return lines


for mode in ["walking", "cycling"]:  # walking first so cycling draws on top
    if mode not in networks:
        continue
    _, gdf = networks[mode]
    color = COLORS[mode]

    fg = folium.FeatureGroup(name=f"{mode} ({len(gdf)} ways)", show=(mode == "cycling"))

    sample = gdf if len(gdf) <= MAX_WAYS else gdf.sample(MAX_WAYS, random_state=42)
    for _, row in sample.iterrows():
        for coords in geom_to_coords(row.geometry):
            if len(coords) >= 2:
                folium.PolyLine(
                    coords, color=color, weight=2, opacity=0.6,
                ).add_to(fg)

    fg.add_to(m)
    print(f"  Added {mode}: {len(sample)} ways to map")

folium.LayerControl().add_to(m)

out_path = Path("timeline_maps/osm_networks.html")
out_path.parent.mkdir(exist_ok=True, parents=True)
m.save(str(out_path))
print(f"\nMap saved to {out_path}")
