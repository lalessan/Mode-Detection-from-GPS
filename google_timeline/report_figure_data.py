"""Aggregates for the report's Google Timeline data figure (Section 4). Run on the data server.

Both datasets are cleaned as the model sees them (modedetect ``clean_gps``, with the
report's settings: NetMob25 as in netmob/, Google Timeline with GOOGLE_SETTINGS), and
only binned counts are written, to outputs/report_figures/:

  intervals_hist.csv   time between consecutive points within a trip, log bins, per dataset
  length_hist.csv      trip length (km), log bins, per dataset
  duration_hist.csv    trip duration (min), log bins, per dataset
  summary.csv          per dataset: trips, points, medians (interval, points per trip, length, duration)
  cleaning.csv         Google Timeline: trips in, removed per cleaning step / reason, kept
  google_labels.csv    Google Timeline kept trips by Google's majority activity label
  speed_by_pair.csv    Google Timeline trips' median speed (km/h, 1 km/h bins) per pair of Google label
                       and predicted mode, for the run in --run (``--speed-only`` writes only this file)

No points, coordinates, dates or trip IDs are written.

Usage (from google_timeline/):  python report_figure_data.py [--speed-only] [--run <output folder>]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from modedetect import ModeDetector
from modedetect.cleaning import clean_gps

import common as C

NC = C.NC
OUT = C.OUTPUT_DIR / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

INTERVAL_BINS = np.logspace(0, np.log10(3600), 41)        # 1 s – 1 h
LENGTH_BINS = np.logspace(np.log10(0.05), np.log10(200), 41)  # 50 m – 200 km
DURATION_BINS = np.logspace(np.log10(1), np.log10(600), 41)   # 1 min – 10 h


def trip_stats(gps: pd.DataFrame, key: str, lat: str, lon: str, ts: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-trip length, duration, points and median interval; and all within-trip intervals (s)."""
    gps = gps.sort_values([key, ts], kind="mergesort")
    k = gps[key].to_numpy()
    t = pd.to_datetime(gps[ts]).to_numpy().astype("datetime64[ns]").astype("int64") / 1e9  # unit-safe
    same = np.r_[False, k[1:] == k[:-1]]
    dt = np.where(same, np.r_[0.0, np.diff(t)], np.nan)
    la, lo = np.radians(gps[lat].to_numpy()), np.radians(gps[lon].to_numpy())
    dlat, dlon = np.r_[0.0, np.diff(la)], np.r_[0.0, np.diff(lo)]
    a = np.sin(dlat / 2) ** 2 + np.cos(la) * np.cos(np.r_[la[:1], la[:-1]]) * np.sin(dlon / 2) ** 2
    step = np.where(same, 2 * 6_371_000 * np.arcsin(np.sqrt(a)), 0.0)
    speed = np.where(same & (dt > 0), step / np.where(dt > 0, dt, 1) * 3.6, np.nan)
    df = pd.DataFrame({"key": k, "t": t, "dt": dt, "step": step, "speed": speed})
    per = df.groupby("key", sort=False).agg(length_km=("step", lambda s: s.sum() / 1000),
                                            duration_min=("t", lambda s: (s.max() - s.min()) / 60),
                                            points=("t", "size"), median_interval_s=("dt", "median"),
                                            median_speed_kmh=("speed", "median"))
    return per, dt[~np.isnan(dt)]


def hist(values: np.ndarray, bins: np.ndarray, dataset: str) -> pd.DataFrame:
    counts, edges = np.histogram(np.clip(values, bins[0], bins[-1] * 0.999), bins=bins)
    return pd.DataFrame({"dataset": dataset, "bin_lo": edges[:-1], "bin_hi": edges[1:], "count": counts})


SPEED_BINS = np.arange(0, 41, 1.0)   # km/h; the last bin collects everything above 39


def speed_by_pair(g_per: pd.DataFrame, run: str) -> None:
    """Median trip speed per (Google label, predicted mode), from the run's trip predictions."""
    pred = pd.read_csv(C.OUTPUT_DIR / run / "trip_predictions.csv", usecols=["trip_key", "google", "predicted_mode"])
    pred = pred.dropna(subset=["google"]).join(g_per["median_speed_kmh"], on="trip_key")
    rows = []
    for (g, m), grp in pred.groupby(["google", "predicted_mode"]):
        v = grp["median_speed_kmh"].dropna().to_numpy()
        counts, edges = np.histogram(np.clip(v, 0, SPEED_BINS[-1] - 1e-6), bins=SPEED_BINS)
        q = np.percentile(v, [25, 50, 75]) if len(v) else [np.nan] * 3
        rows += [{"google": g, "predicted": m, "trips": len(v), "q25": q[0], "median": q[1], "q75": q[2],
                  "bin_lo": lo, "bin_hi": hi, "count": c} for lo, hi, c in zip(edges[:-1], edges[1:], counts)]
    pd.DataFrame(rows).to_csv(OUT / "speed_by_pair.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(rows).drop_duplicates(["google", "predicted"])[["google", "predicted", "trips", "q25", "median", "q75"]]
          .to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{C.MAIN_VARIANT}_gtfs2019", help="output folder with trip_predictions.csv")
    ap.add_argument("--speed-only", action="store_true")
    args = ap.parse_args()
    results = {}

    # ── Google Timeline: cleaned as in evaluate.py ────────────────────
    model = ModeDetector.load(C.model_path(C.MAIN_VARIANT))
    C.apply_settings(model, C.MAIN_VARIANT)
    raw = pd.read_parquet(C.GPS_TRIPS)
    report: dict = {}
    g_clean = clean_gps(raw[["trip_key", "timestamp", "latitude", "longitude"]], model.config, report=report)
    g_per, g_dt = trip_stats(g_clean, "trip_key", "latitude", "longitude", "timestamp")
    speed_by_pair(g_per, args.run)
    if args.speed_only:
        return
    results["Google Timeline"] = (g_per, g_dt, len(g_clean))

    rows = [("trips in", raw["trip_key"].nunique())]
    for step in ("spikes", "thin", "stationary", "unreliable"):
        if step in report:
            rows.append((f"removed: {step}", len(report[step]["trips_removed"])))
    for reason, keys in report.get("unreliable_reasons", {}).items():
        rows.append((f"unreliable reason: {reason}", len(keys)))
    rows.append(("kept", g_clean["trip_key"].nunique()))
    pd.DataFrame(rows, columns=["item", "trips"]).to_csv(OUT / "cleaning.csv", index=False)

    # Google's label per kept trip: majority of the transport activities of its cleaned points
    lab = raw[["trip_key", "timestamp", "google_activity"]].drop_duplicates(["trip_key", "timestamp"])
    pts = g_clean[["trip_key", "timestamp"]].merge(lab, on=["trip_key", "timestamp"], how="left")
    pts = pts[pts["google_activity"].isin(C.GOOGLE_ACCEPTS)]
    label = pts.groupby("trip_key")["google_activity"].agg(lambda s: s.value_counts().index[0])
    counts = label.map(lambda a: C.GOOGLE_LABELS.get(a, a)).value_counts()
    n_none = g_clean["trip_key"].nunique() - len(label)
    counts = pd.concat([counts, pd.Series({"No transport label": n_none})])
    counts.rename_axis("google_label").rename("trips").to_csv(OUT / "google_labels.csv")

    # ── NetMob25: all trips with GPS, cleaned with the report's settings ──
    gps, _ = NC.load_data("all")
    n_clean = clean_gps(gps, NC.make_config(NC.MAIN_VARIANT))
    n_per, n_dt = trip_stats(n_clean, NC.TRIP_KEY, "LATITUDE", "LONGITUDE", "timestamp")
    results["NetMob25"] = (n_per, n_dt, len(n_clean))

    # ── write ─────────────────────────────────────────────────────────
    ih, lh, dh, summ = [], [], [], []
    for name, (per, dt, n_points) in results.items():
        ih.append(hist(dt, INTERVAL_BINS, name))
        lh.append(hist(per["length_km"].to_numpy(), LENGTH_BINS, name))
        dh.append(hist(per["duration_min"].to_numpy(), DURATION_BINS, name))
        summ.append({"dataset": name, "trips": len(per), "points": n_points,
                     "median_interval_s": float(np.median(dt)),
                     "median_points_per_trip": float(per["points"].median()),
                     "median_length_km": float(per["length_km"].median()),
                     "median_duration_min": float(per["duration_min"].median())})
    pd.concat(ih).to_csv(OUT / "intervals_hist.csv", index=False)
    pd.concat(lh).to_csv(OUT / "length_hist.csv", index=False)
    pd.concat(dh).to_csv(OUT / "duration_hist.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(summ).to_string(index=False))
    print(pd.read_csv(OUT / "cleaning.csv").to_string(index=False))
    print(pd.read_csv(OUT / "google_labels.csv").to_string(index=False))


if __name__ == "__main__":
    main()
