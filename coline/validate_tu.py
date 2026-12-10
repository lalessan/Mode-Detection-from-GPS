"""Step 3: compare the predictions with the TU Copenhagen Area 2024 travel survey.

The port of the old ``validate_tu_copenhagen.py`` (git tag pre-cleanup). There is no ground truth for this
data: the check is whether the predicted trips look like the travel that a
representative survey reports (modal split, trip length per mode, timing, speed).

Trips and their main mode follow TU: a trip's main mode is the mode of its
longest segment (by distance); its distance and duration are the sums over its
segments. Segments with fewer than 2 points or no duration are left out.

The GPS panel over-represents long trips, so the per-mode distance distributions
are also *reweighted*: each distance bin gets the weight TU share / GPS share of
all trips, so that the overall distance distribution matches TU's. What is left
is the difference in how the trips of each length are split across modes.
Only the bins that start within the diagonal of the data's area (1-99% of trip
starts) are compared: both distributions, and the weights, are renormalised over them.

Departure hour and weekday are in local time (Europe/Copenhagen).

Writes outputs/<run>/tu/:
  summary.json                       trips, segments, devices, months, area diagonal, averages
  modal_split.csv                    TU vs GPS share of trips by TU mode
  distance_overall.csv               TU vs GPS share of trips per distance bin, reweighting factor
  distance_by_mode.csv               per TU mode and bin: TU, GPS, GPS reweighted
  hourly.csv, dow.csv, hourly_by_dow.csv
  by_mode.csv                        per predicted mode: quantiles of segment speed, trip duration
                                     and trip distance, with the TU reference value
  speed_vs_distance.csv              a sample of segments (distance, speed, mode)
  density.npz                        GPS points per map cell and predicted mode
  segment_stats.parquet, trip_stats.parquet
  car_roads.csv                      per predicted mode: share of trips / segments that run at least
                                     1 km along a motorway or motortrafikvej (closed to bikes and
                                     pedestrians), and share of their km on those roads
  transit_endpoints.html             metro/train/bus segment ends and stations (with --gtfs-dir)
  fig_*.png/.pdf                     figures.py

Usage:
    python validate_tu.py                                # main model, every predicted month
    python validate_tu.py --run full_clean_notram_pp_p20 --years 2023
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import figures
import tu_reference as TU

QUANTILES = [5, 25, 50, 75, 95]
MAP_BINS = 600
SAMPLE_SEGMENTS = 50_000


# ── Loading ───────────────────────────────────────────────────────────

def month_files(run_dir: Path, sub: str, years=None, months=None) -> list[Path]:
    files = []
    for p in sorted((run_dir / sub).glob("*_*.parquet")):
        y, m = (int(x) for x in p.stem.split("_"))
        if (not years or y in years) and (not months or m in months):
            files.append(p)
    return files


def load_segments(files: list[Path]) -> pd.DataFrame:
    seg = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    n = len(seg)
    seg = seg[(seg["n_points"] >= 2) & (seg["duration_min"] > 0) & seg["median_speed_kmh"].notna()]
    seg = seg.reset_index(drop=True)
    print(f"{len(seg):,} segments ({n - len(seg):,} with < 2 points or no duration left out), "
          f"{seg['trip_key'].nunique():,} trips, {seg['aid'].nunique():,} devices")
    seg["tu_mode"] = seg["predicted_mode"].map(TU.TO_TU_MODE).fillna("OTHER")
    local = pd.to_datetime(seg["start"]).dt.tz_localize("UTC").dt.tz_convert(C.LOCAL_TZ)
    seg["dep_hour"], seg["dep_dow"] = local.dt.hour, local.dt.dayofweek
    return seg


def trips_from_segments(seg: pd.DataFrame) -> pd.DataFrame:
    """One row per trip; main mode = the mode of the longest segment (TU's rule)."""
    seg = seg.sort_values(["trip_key", "start"], kind="mergesort")
    main = seg.loc[seg.groupby("trip_key", sort=False)["dist_km"].idxmax(), ["trip_key", "predicted_mode"]]
    trips = seg.groupby("trip_key", sort=False).agg(
        aid=("aid", "first"),
        dist_km=("dist_km", "sum"),
        duration_min=("duration_min", "sum"),
        dep_hour=("dep_hour", "first"),
        dep_dow=("dep_dow", "first"),
        start_lat=("start_lat", "first"), start_lon=("start_lon", "first"),
        end_lat=("end_lat", "last"), end_lon=("end_lon", "last"),
        n_segments=("segment", "size"),
        n_points=("n_points", "sum"),
    ).join(main.set_index("trip_key")).reset_index()
    trips["tu_mode"] = trips["predicted_mode"].map(TU.TO_TU_MODE).fillna("OTHER")
    trips["speed_kmh"] = trips["dist_km"] / (trips["duration_min"] / 60)
    return trips


def area_diagonal_km(trips: pd.DataFrame) -> float:
    """Diagonal of the box holding 98% of trip starts: longer trips cannot be seen whole."""
    lat0, lat1 = trips["start_lat"].quantile([0.01, 0.99])
    lon0, lon1 = trips["start_lon"].quantile([0.01, 0.99])
    return float(C.NC.haversine_m(lat0, lon0, lat1, lon1) / 1000)


# ── Tables ────────────────────────────────────────────────────────────

def share(values, edges) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return counts / max(counts.sum(), 1)


def distance_tables(trips: pd.DataFrame, cap_km: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TU vs GPS shares per distance bin, over the bins that start within the area only
    (longer trips cannot be seen whole). The reweighting factors are computed over the
    same bins, so a handful of very long trips cannot get huge weights."""
    lo, hi = TU.DIST_EDGES[:-1], TU.DIST_EDGES[1:]
    shown = lo < cap_km
    counts_all, _ = np.histogram(trips["dist_km"], bins=TU.DIST_EDGES)

    def renorm(v):
        v = np.where(shown, v, 0.0).astype(float)
        return v / v.sum() if v.sum() > 0 else v

    tu, gps = renorm(TU.DIST_OVERALL), renorm(counts_all)
    weight = np.where(shown & (gps > 0), tu / np.where(gps > 0, gps, 1), np.nan)
    overall = pd.DataFrame({"bin": TU.DIST_BINS, "lo_km": lo, "hi_km": hi, "shown": shown,
                            "trips": counts_all, "tu": tu, "gps": gps, "weight": weight,
                            "tu_all_bins": TU.DIST_OVERALL, "gps_all_bins": counts_all / max(counts_all.sum(), 1)})
    rows = []
    for mode in TU.TU_MODES:
        counts, _ = np.histogram(trips.loc[trips["tu_mode"] == mode, "dist_km"], bins=TU.DIST_EDGES)
        tu_m, gps_m, rw = renorm(TU.DIST_BY_MODE[mode]), renorm(counts), renorm(counts * np.nan_to_num(weight))
        for i, b in enumerate(TU.DIST_BINS):
            rows.append({"tu_mode": mode, "bin": b, "trips": int(counts[i]), "shown": bool(shown[i]),
                         "tu": tu_m[i], "gps": gps_m[i], "gps_reweighted": rw[i]})
    return overall, pd.DataFrame(rows)


def mode_quantiles(df: pd.DataFrame, col: str, quantity: str, level: str, ref: dict,
                   clip: tuple[float, float] | None = None) -> list[dict]:
    rows = []
    for mode in C.MODES:
        v = df.loc[df["predicted_mode"] == mode, col].dropna()
        if clip:
            v = v[(v > clip[0]) & (v < clip[1])]
        if len(v) <= 5:
            continue
        q = np.percentile(v, QUANTILES)
        rows.append({"quantity": quantity, "level": level, "mode": mode, "n": len(v),
                     **{f"p{p}": round(x, 3) for p, x in zip(QUANTILES, q)},
                     "mean": round(v.mean(), 3), "tu_reference": ref.get(mode, np.nan)})
    return rows


def density_maps(point_files: list[Path], seg: pd.DataFrame, out: Path) -> None:
    """GPS points per cell and predicted mode, on a grid over 99.8% of segment ends."""
    ends_lat = pd.concat([seg["start_lat"], seg["end_lat"]])
    ends_lon = pd.concat([seg["start_lon"], seg["end_lon"]])
    lat0, lat1 = ends_lat.quantile([0.001, 0.999])
    lon0, lon1 = ends_lon.quantile([0.001, 0.999])
    lat_edges, lon_edges = np.linspace(lat0, lat1, MAP_BINS + 1), np.linspace(lon0, lon1, MAP_BINS + 1)
    grids = {m: np.zeros((MAP_BINS, MAP_BINS), dtype=np.int64) for m in C.MODES}
    for f in point_files:
        p = pd.read_parquet(f, columns=["latitude", "longitude", "predicted_mode"])
        for mode, g in p.groupby("predicted_mode"):
            if mode in grids:
                h, _, _ = np.histogram2d(g["latitude"], g["longitude"], bins=[lat_edges, lon_edges])
                grids[mode] += h.astype(np.int64)
    np.savez_compressed(out / "density.npz", lat_edges=lat_edges, lon_edges=lon_edges,
                        modes=np.array(C.MODES), **grids)


def transit_endpoints(seg: pd.DataFrame, out: Path, gtfs_dir: Path | None) -> None:
    """Interactive map: where metro, train and bus segments start and end, and the stations."""
    try:
        import folium
    except ImportError:
        print("  transit endpoint map skipped (folium is not installed)")
        return
    transit = seg[seg["predicted_mode"].isin(["SUBWAY", "TRAIN", "BUS"])]
    if len(transit) < 5:
        return
    m = folium.Map(location=[55.68, 12.57], zoom_start=12, attr="Esri",
                   tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}")
    colors = {"SUBWAY": "#911eb4", "TRAIN": "#42d4f4", "BUS": "#e6194b"}
    for mode, color in colors.items():
        d = transit[transit["predicted_mode"] == mode]
        if d.empty:
            continue
        fg = folium.FeatureGroup(name=f"{mode} segments (n={len(d)})")
        for r in d.itertuples():
            for lat, lon, op, what in ((r.start_lat, r.start_lon, 0.6, "start"), (r.end_lat, r.end_lon, 0.3, "end")):
                folium.CircleMarker([lat, lon], radius=4, color=color, fill=True, fill_opacity=op,
                                    popup=f"{mode} {what}: {r.dist_km:.1f} km").add_to(fg)
        fg.add_to(m)
    if gtfs_dir is not None:
        from modedetect.features.stops import load_gtfs_stops
        folder = gtfs_dir
        if not list(gtfs_dir.glob("*.zip")):     # feeds by period: use the latest
            subdirs = [d for d in sorted(gtfs_dir.iterdir()) if d.is_dir() and list(d.glob("*.zip"))]
            folder = subdirs[-1] if subdirs else gtfs_dir
        stops = load_gtfs_stops(folder)
        for code, name, color in ((1, "Metro", "#911eb4"), (2, "Rail", "#42d4f4")):
            st = stops[stops["route_type_set"].apply(lambda s: code in s if isinstance(s, (list, set)) else False)]
            fg = folium.FeatureGroup(name=f"{name} stations ({len(st)}, {folder.name})")
            for r in st.itertuples():
                folium.CircleMarker([r.stop_lat, r.stop_lon], radius=8, color=color, fill=False, weight=2,
                                    popup=getattr(r, "stop_name", name)).add_to(fg)
            fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out / "transit_endpoints.html"))


# ── Car-only roads ────────────────────────────────────────────────────
# Danish motorways (motorvej) and motortrafikvej (OSM motorroad=yes) are closed to
# bicycles and pedestrians, so a trip that runs along one is in a motor vehicle.
CAR_ROAD_RADIUS_M = 25.0   # a point is on a car-only road within this distance of one
CAR_ROAD_MIN_KM = 1.0      # a trip "uses" car-only roads with at least this much along them
                           # (crossing a motorway on a bridge gives one or two points)
DENSIFY_M = 10.0


def car_only_road_points(roads_file: Path, bbox) -> np.ndarray:
    """(lat, lon) in radians every ~10 m along the car-only roads inside bbox."""
    import shapely
    r = pd.read_parquet(roads_file, columns=["highway", "motorroad", "geometry"])
    r = r[r["highway"].isin(["motorway", "motorway_link"]) | (r["motorroad"] == "yes")]
    parts = shapely.get_parts(shapely.from_wkb(r["geometry"].to_numpy()))
    xy, line = shapely.get_coordinates(parts, return_index=True)
    lon, lat = xy[:, 0], xy[:, 1]
    a = np.flatnonzero(line[1:] == line[:-1])
    b = a + 1
    n = np.maximum(np.ceil(C.NC.haversine_m(lat[a], lon[a], lat[b], lon[b]) / DENSIFY_M).astype(int), 1)
    k = np.repeat(np.arange(len(a)), n)
    f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    plat = np.r_[lat[a][k] + f * (lat[b] - lat[a])[k], lat]
    plon = np.r_[lon[a][k] + f * (lon[b] - lon[a])[k], lon]
    lat0, lat1, lon0, lon1 = bbox
    keep = (plat >= lat0) & (plat <= lat1) & (plon >= lon0) & (plon <= lon1)
    return np.radians(np.c_[plat[keep], plon[keep]])


def car_road_km(point_files: list[Path], seg: pd.DataFrame, roads_file: Path) -> pd.DataFrame:
    """Per segment: km between consecutive points that are both on a car-only road."""
    from sklearn.neighbors import BallTree
    m = 0.05
    bbox = (min(seg["start_lat"].min(), seg["end_lat"].min()) - m, max(seg["start_lat"].max(), seg["end_lat"].max()) + m,
            min(seg["start_lon"].min(), seg["end_lon"].min()) - m, max(seg["start_lon"].max(), seg["end_lon"].max()) + m)
    road = car_only_road_points(roads_file, bbox)
    print(f"  {len(road) * DENSIFY_M / 1000:,.0f} km of motorway / motortrafikvej in the area")
    tree = BallTree(road, metric="haversine")
    parts = []
    for f in point_files:
        p = pd.read_parquet(f, columns=["trip_key", "timestamp", "latitude", "longitude", "segment"]) \
            .sort_values(["trip_key", "timestamp"], kind="mergesort")
        X = np.radians(p[["latitude", "longitude"]].to_numpy())
        on = np.zeros(len(p), dtype=bool)
        for i in range(0, len(X), 500_000):
            d, _ = tree.query(X[i:i + 500_000], k=1)
            on[i:i + 500_000] = d[:, 0] * 6_371_000 <= CAR_ROAD_RADIUS_M
        tk, sg = p["trip_key"].to_numpy(), p["segment"].to_numpy()
        same = np.r_[False, (tk[1:] == tk[:-1]) & (sg[1:] == sg[:-1])]
        lat, lon = p["latitude"].to_numpy(), p["longitude"].to_numpy()
        step = C.NC.haversine_m(np.r_[lat[:1], lat[:-1]], np.r_[lon[:1], lon[:-1]], lat, lon)
        both = same & on & np.r_[False, on[:-1]]
        parts.append(pd.DataFrame({"trip_key": tk, "segment": sg, "car_road_km": np.where(both, step, 0.0) / 1000})
                     .groupby(["trip_key", "segment"], sort=False)["car_road_km"].sum().reset_index())
    return pd.concat(parts, ignore_index=True)


def car_road_table(seg: pd.DataFrame, trips: pd.DataFrame, km: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of trips / segments of each predicted mode that use car-only roads."""
    s = seg.merge(km, on=["trip_key", "segment"], how="left").fillna({"car_road_km": 0.0})
    t = trips.merge(s.groupby("trip_key")["car_road_km"].sum().rename("car_road_km"),
                    left_on="trip_key", right_index=True, how="left").fillna({"car_road_km": 0.0})
    rows = []
    for level, df in (("trips", t), ("segments", s)):
        for mode in ["ALL"] + [m for m in C.MODES if m in set(df["predicted_mode"])]:
            d = df if mode == "ALL" else df[df["predicted_mode"] == mode]
            using = d["car_road_km"] >= CAR_ROAD_MIN_KM
            rows.append({"level": level, "mode": mode, "n": len(d), "n_using": int(using.sum()),
                         "share_using": round(using.mean(), 4),
                         "share_of_km": round(d["car_road_km"].sum() / max(d["dist_km"].sum(), 1e-9), 4)})
    return pd.DataFrame(rows), t


# ── Console summary (as validate_tu_copenhagen.py) ────────────────────

def print_summary(trips, modal, overall, by_mode_dist, by_mode) -> None:
    print("\n" + "=" * 72)
    print("GPS predictions vs TU Copenhagen Area 2024")
    print("=" * 72)
    print(f"\nModal split (share of trips)\n  {'mode':<12}{'TU':>8}{'GPS':>8}{'diff':>8}{'trips':>12}")
    for r in modal.itertuples():
        print(f"  {r.tu_mode:<12}{r.tu:>7.1%}{r.gps:>8.1%}{r.gps - r.tu:>+8.1%}{r.trips:>12,}")
    print(f"\nTrip length: TU mean {TU.AVG_TRIP_LENGTH_KM:.1f} km; GPS mean {trips['dist_km'].mean():.1f} km, "
          f"median {trips['dist_km'].median():.1f} km")
    print(f"\nAll trips by distance\n  {'bin':<12}{'TU':>6}{'GPS':>6}{'weight':>9}")
    for r in overall[overall["shown"]].itertuples():
        w = f"{r.weight:.2f}x" if np.isfinite(r.weight) else "–"
        print(f"  {r.bin:<12}{r.tu:>6.0%}{r.gps:>6.0%}{w:>9}")
    hidden = overall[~overall["shown"]]
    if len(hidden):
        print(f"  (not compared: {', '.join(hidden['bin'])}, {int(hidden['trips'].sum()):,} GPS trips)")
    print("\nDistance by mode, reweighted (TU / GPS reweighted)")
    tab = by_mode_dist[by_mode_dist["shown"]].assign(cell=lambda d: [f"{t:.0%} / {g:.0%}" for t, g in zip(d["tu"], d["gps_reweighted"])])
    print(tab.pivot(index="bin", columns="tu_mode", values="cell").reindex([b for b in TU.DIST_BINS if b in set(tab["bin"])])[TU.TU_MODES].to_string())
    sp = by_mode[by_mode["quantity"] == "speed_kmh"]
    print(f"\nSegment median speed (km/h)\n  {'mode':<10}{'p25':>7}{'p50':>7}{'p75':>7}{'TU':>6}{'n':>11}")
    for r in sp.itertuples():
        print(f"  {r.mode:<10}{r.p25:>7.1f}{r.p50:>7.1f}{r.p75:>7.1f}{r.tu_reference:>6.0f}{r.n:>11,}")


# ── main ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=C.MAIN_VARIANT, help="output folder of predict.py")
    ap.add_argument("--years", nargs="+", type=int, default=None)
    ap.add_argument("--months", nargs="+", type=int, default=None)
    ap.add_argument("--gtfs-dir", type=Path, default=None,
                    help="GTFS folder for the stations on the transit endpoint map (default: none, no stations)")
    ap.add_argument("--no-maps", action="store_true", help="skip the density and transit endpoint maps")
    ap.add_argument("--roads", type=Path, default=C.OSM_ROUTES_DIR / "driving.parquet" if C.OSM_ROUTES_DIR else None,
                    help="OSM driving network with highway/motorroad tags (default: COLINE_OSM_ROUTES_DIR/driving.parquet)")
    ap.add_argument("--no-roads", action="store_true", help="skip the car-only road check")
    args = ap.parse_args()

    run_dir = C.OUTPUT_DIR / args.run
    files = month_files(run_dir, "segments", args.years, args.months)
    if not files:
        raise SystemExit(f"No predictions in {run_dir / 'segments'} (run predict.py first).")
    out = run_dir / "tu"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{args.run}] {len(files)} months: {files[0].stem} to {files[-1].stem}")

    seg = load_segments(files)
    trips = trips_from_segments(seg)
    cap = area_diagonal_km(trips)
    print(f"Area diagonal (98% of trip starts): {cap:.0f} km; distance bins starting beyond it are not shown")

    n = len(trips)
    modal = pd.DataFrame([{"tu_mode": m, "tu": TU.MODAL_SPLIT[m],
                           "trips": int((trips["tu_mode"] == m).sum()),
                           "gps": (trips["tu_mode"] == m).sum() / n} for m in TU.TU_MODES])
    overall, by_mode_dist = distance_tables(trips, cap)
    hourly = pd.DataFrame({"hour": range(24), "tu": TU.HOURLY_SHARE,
                           "gps": share(trips["dep_hour"], np.arange(25))})
    dow = pd.DataFrame({"dow": range(7), "day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                        "tu": TU.DOW_SHARE, "gps": share(trips["dep_dow"], np.arange(8))})
    hod = pd.crosstab(trips["dep_dow"], trips["dep_hour"]).reindex(index=range(7), columns=range(24), fill_value=0)
    by_mode = pd.DataFrame(
        mode_quantiles(seg, "median_speed_kmh", "speed_kmh", "segments", TU.SPEED_BY_MODE)
        + mode_quantiles(trips, "duration_min", "duration_min", "trips", TU.DURATION_BY_MODE, clip=(0, 180))
        + mode_quantiles(trips, "dist_km", "dist_km", "trips", {}))
    sample = seg.sample(min(SAMPLE_SEGMENTS, len(seg)), random_state=0)[["predicted_mode", "dist_km", "median_speed_kmh"]]

    summary = {
        "run": args.run, "months": [f.stem for f in files],
        "segments": int(len(seg)), "trips": n, "devices": int(trips["aid"].nunique()),
        "multi_modal_trips": round(float((trips["n_segments"] > 1).mean()), 4),
        "area_diagonal_km": round(cap, 1),
        "trip_km": {"mean": round(trips["dist_km"].mean(), 2), "median": round(trips["dist_km"].median(), 2),
                    "tu_mean": TU.AVG_TRIP_LENGTH_KM},
        "trip_min": {"mean": round(trips["duration_min"].mean(), 2),
                     "median": round(trips["duration_min"].median(), 2), "tu_mean": TU.AVG_TRIP_DURATION_MIN},
        "modal_split": {r.tu_mode: {"tu": r.tu, "gps": round(r.gps, 4)} for r in modal.itertuples()},
        "modal_split_abs_diff_pp": round(100 * float((modal["gps"] - modal["tu"]).abs().sum()) / 2, 1),
    }
    point_files = month_files(run_dir, "points", args.years, args.months)
    roads = None
    if not args.no_roads and args.roads is not None and args.roads.exists() and point_files:
        print("\nCar-only roads (motorway, motortrafikvej) ...")
        roads, trips_roads = car_road_table(seg, trips, car_road_km(point_files, seg, args.roads))
        roads.to_csv(out / "car_roads.csv", index=False)
        t_all = roads[(roads["level"] == "trips") & (roads["mode"] == "ALL")].iloc[0]
        on = trips_roads[trips_roads["car_road_km"] >= CAR_ROAD_MIN_KM]
        summary["car_only_roads"] = {
            "radius_m": CAR_ROAD_RADIUS_M, "min_km": CAR_ROAD_MIN_KM,
            "trips_using": float(t_all["share_using"]),
            "share_of_trip_km": float(t_all["share_of_km"]),
            "using_by_main_mode": {r.mode: r.share_using for r in roads[roads["level"] == "trips"].itertuples()
                                   if r.mode != "ALL"},
            "main_mode_of_trips_using": on["predicted_mode"].value_counts(normalize=True).round(4).to_dict(),
        }
    elif not args.no_roads:
        print(f"\nCar-only road check skipped (no road file {args.roads} or no points)")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    modal.to_csv(out / "modal_split.csv", index=False, float_format="%.4f")
    overall.to_csv(out / "distance_overall.csv", index=False, float_format="%.4f")
    by_mode_dist.to_csv(out / "distance_by_mode.csv", index=False, float_format="%.4f")
    hourly.to_csv(out / "hourly.csv", index=False, float_format="%.4f")
    dow.to_csv(out / "dow.csv", index=False, float_format="%.4f")
    hod.to_csv(out / "hourly_by_dow.csv")
    by_mode.to_csv(out / "by_mode.csv", index=False)
    sample.to_csv(out / "speed_vs_distance.csv", index=False, float_format="%.3f")
    seg.to_parquet(out / "segment_stats.parquet", index=False)
    trips.to_parquet(out / "trip_stats.parquet", index=False)

    print_summary(trips, modal, overall, by_mode_dist, by_mode)
    if roads is not None:
        cr = summary["car_only_roads"]
        print(f"\nCar-only roads: {cr['trips_using']:.1%} of all trips run >= {CAR_ROAD_MIN_KM:g} km along a motorway "
              f"or motortrafikvej ({cr['share_of_trip_km']:.1%} of all trip km)")
        print(f"  {'main mode':<10}{'trips':>10}{'using':>9}{'share of km':>13}")
        for r in roads[(roads["level"] == "trips") & (roads["mode"] != "ALL")].itertuples():
            print(f"  {r.mode:<10}{r.n:>10,}{r.share_using:>9.1%}{r.share_of_km:>13.1%}")
        print("  main mode of the trips that use them: "
              + ", ".join(f"{m} {v:.0%}" for m, v in cr["main_mode_of_trips_using"].items()))

    if not args.no_maps:
        print("\nMaps ...")
        density_maps(point_files, seg, out)
        transit_endpoints(seg, out, args.gtfs_dir)
    figures.make_tu_figures(out)
    print(f"\nWrote tables and figures to {out}")


if __name__ == "__main__":
    main()
