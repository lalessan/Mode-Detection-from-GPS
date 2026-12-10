"""Aggregates for the report's NetMob figures (Section 3). Run on the data server.

Writes small, non-identifying tables to outputs/report_figures/:

  density_grid.csv      GPS points per ~400 m grid cell; cells with < MIN_PEOPLE people are dropped
  trips_by_mode.csv     trips with GPS per (grouped) main mode, single- vs multi-modal
  trip_stats.csv        one row per trip: mode, duration, length, points, sampling interval, start hour
                        (no trip/person IDs, no coordinates)
  trip_features.csv     one row per training trip: mode + a few model features (no IDs)
  confidence.csv        held-out single-mode trips: results when keeping trips above a confidence threshold
  confidence_modal_split.csv   the same, modal split per mode and threshold

Usage (from netmob/):  python report_figure_data.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import common as C

OUT = C.OUTPUT_DIR / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

MIN_PEOPLE = 5
LON0, LON1, DLON = 1.40, 3.60, 0.0055   # ~400 m at 48.8° N
LAT0, LAT1, DLAT = 48.10, 49.25, 0.0036   # ~400 m
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def group_mode(s: pd.Series) -> pd.Series:
    s = s.replace(C.MODE_REMAP)
    return s.where(s.isin(C.MODES))   # dropped / unknown modes -> NaN


def main() -> None:
    gps = pd.read_parquet(C.GPS_LINKED, columns=["LATITUDE", "LONGITUDE", "FILE_NAME", "timestamp", "KEY"])
    trips = C.read_trips()
    print(f"{len(gps):,} points, {gps['KEY'].nunique():,} trips with GPS")
    print("raw Main_Mode values:", sorted(trips["Main_Mode"].dropna().unique()))

    # ── 1. density grid ───────────────────────────────────────────────
    lon, lat = gps["LONGITUDE"].to_numpy(), gps["LATITUDE"].to_numpy()
    ok = (lon >= LON0) & (lon < LON1) & (lat >= LAT0) & (lat < LAT1)
    nx = int(round((LON1 - LON0) / DLON))
    ix = ((lon[ok] - LON0) / DLON).astype(np.int64)
    iy = ((lat[ok] - LAT0) / DLAT).astype(np.int64)
    cell = iy * nx + ix
    person = pd.factorize(gps["FILE_NAME"].to_numpy()[ok])[0].astype(np.int64)
    n_points = np.bincount(cell)
    uniq = np.unique(cell * (person.max() + 1) + person) // (person.max() + 1)
    n_people = np.bincount(uniq, minlength=len(n_points))
    keep = np.flatnonzero(n_people >= MIN_PEOPLE)
    grid = pd.DataFrame({"ix": keep % nx, "iy": keep // nx,
                         "n_points": n_points[keep], "n_people": n_people[keep]})
    grid.attrs = {}
    grid.to_csv(OUT / "density_grid.csv", index=False)
    meta = pd.Series({"lon0": LON0, "lat0": LAT0, "dlon": DLON, "dlat": DLAT,
                      "nx": nx, "ny": int(round((LAT1 - LAT0) / DLAT)), "min_people": MIN_PEOPLE,
                      "points_in_bbox": int(ok.sum()), "points_in_kept_cells": int(grid["n_points"].sum())})
    meta.to_csv(OUT / "density_grid_meta.csv", header=False)
    print(f"density grid: {len(grid):,} cells kept ({MIN_PEOPLE}+ people)")
    del lon, lat, ix, iy, cell, person

    # ── 2. trips by mode ──────────────────────────────────────────────
    keys_with_gps = set(gps["KEY"].unique())
    t = trips[trips["KEY"].isin(keys_with_gps)].drop_duplicates("KEY").copy()
    gt = C.build_gt_sets(t).set_index("TRIP_KEY")
    t["mode"] = group_mode(t["Main_Mode"])
    t["multimodal"] = t["KEY"].map(gt["IS_MULTIMODAL"]).fillna(False)
    by_mode = (t.assign(mode=t["mode"].fillna("EXCLUDED"))
               .groupby(["mode", "multimodal"]).size().unstack(fill_value=0)
               .rename(columns={False: "single_mode", True: "multi_modal"}))
    by_mode.to_csv(OUT / "trips_by_mode.csv")
    print(by_mode)

    # ── 3. per-trip statistics ────────────────────────────────────────
    g = gps.sort_values(["KEY", "timestamp"], kind="mergesort")
    ts = pd.to_datetime(g["timestamp"])
    key = g["KEY"].to_numpy()
    first = np.r_[True, key[1:] != key[:-1]]
    dt = ts.diff().dt.total_seconds().to_numpy(copy=True)
    dt[first] = np.nan
    per = pd.DataFrame({"KEY": key, "dt": dt, "ts": ts.to_numpy()})
    agg = per.groupby("KEY").agg(start=("ts", "min"), end=("ts", "max"),
                                 points=("dt", "size"), median_interval_s=("dt", "median"))
    agg["length_km"] = C.trip_length_m(g).reindex(agg.index.astype(str)).to_numpy() / 1000
    agg["duration_min"] = (agg["end"] - agg["start"]).dt.total_seconds() / 60
    agg["start_hour"] = agg["start"].dt.hour + agg["start"].dt.minute / 60
    mode = t.set_index("KEY")
    agg["mode"] = mode["mode"].reindex(agg.index).fillna("EXCLUDED").to_numpy()
    agg["multimodal"] = mode["multimodal"].reindex(agg.index).fillna(False).to_numpy()
    cols = ["mode", "multimodal", "duration_min", "length_km", "points", "median_interval_s", "start_hour"]
    agg[cols].sample(frac=1, random_state=0).to_csv(OUT / "trip_stats.csv", index=False, float_format="%.4g")
    print(agg[cols].describe())
    del gps, g, per

    # ── 4. features of the training trips ─────────────────────────────
    ck = C.fit_cache_dir("full_clean", "heldout")
    f = pd.read_parquet(ck / "02_stats.parquet",
                        columns=["trip_key", "Main_Mode", "STRAIGHTNESS", "VELOCITY_ENTROPY", "MED_PT_DIST_WGS84", "GAP_MEAN"])
    for name, cols_ in [("02_pct_map.parquet", ["SPEED_P90"]),
                        ("04_route_features.parquet", ["train_match_pct", "tram_match_pct", "bus_match_pct",
                                                       "subway_match_pct", "cycling_match_pct"]),
                        ("03b_bus_seq_features.parquet", ["BUS_SEQ_STOPS"]),
                        ("03a_metro_ep_features.parquet", ["METRO_DIST_EP_MAX_M", "TRAIN_DIST_EP_MAX_M"])]:
        f = f.merge(pd.read_parquet(ck / name, columns=["trip_key"] + cols_), on="trip_key", how="left")
    f["mode"] = group_mode(f["Main_Mode"])
    f = f.dropna(subset=["mode"]).drop(columns=["trip_key", "Main_Mode"])
    f.sample(frac=1, random_state=0).to_csv(OUT / "trip_features.csv", index=False, float_format="%.4g")
    print("features:", f["mode"].value_counts().to_dict())

    # ── 5. confidence thresholds (held-out single-mode trips) ─────────
    p = pd.read_parquet(C.OUTPUT_DIR / "full_clean" / "level3_predictions.parquet")
    rows, split_rows = [], []
    all_true = p["true"].value_counts(normalize=True)
    for thr in THRESHOLDS:
        k = p[p["confidence"] >= thr]
        rows.append({"threshold": thr, "trips": len(k), "coverage": len(k) / len(p),
                     "accuracy": (k["true"] == k["pred"]).mean(),
                     "macro_f1": f1_score(k["true"], k["pred"], average="macro"),
                     "modal_split_error_vs_kept_pp": 50 * (k["pred"].value_counts(normalize=True)
                                                          .sub(k["true"].value_counts(normalize=True), fill_value=0).abs().sum()),
                     "modal_split_error_vs_all_pp": 50 * (k["pred"].value_counts(normalize=True)
                                                         .sub(all_true, fill_value=0).abs().sum())})
        kept_by_mode = k["true"].value_counts() / p["true"].value_counts()
        for m in C.MODES:
            split_rows.append({"threshold": thr, "mode": m,
                               "share_true_all": all_true.get(m, 0),
                               "share_true_kept": k["true"].value_counts(normalize=True).get(m, 0),
                               "share_pred_kept": k["pred"].value_counts(normalize=True).get(m, 0),
                               "kept_of_mode": kept_by_mode.get(m, 0)})
    pd.DataFrame(rows).to_csv(OUT / "confidence.csv", index=False, float_format="%.4f")
    pd.DataFrame(split_rows).to_csv(OUT / "confidence_modal_split.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
