"""Diagnostic: does predict()'s speed-outlier filter change the speed features?

fit() takes point speed from the GPS-reported SPEED column. predict() runs
``filter_speed_outliers_predict``, which, once any point exceeds the speed
ceiling, recomputes ``speed_ms`` for *all* points from coordinates. This script
predicts a sample of held-out single-mode trips three ways and compares:

  A  predict() as is
  B  the filter replaced by a version that drops the offending points but keeps
     the reported speed for every other point
  C  no predict-time speed filter at all
  D  speed, acceleration and jerk all from coordinates (col_speed_kmh=None),
     which is how predict_copenhagen.py / predict_google_timeline.py run

For B it also splits the result by whether a trip would have survived fit()'s
training filters (speed spike above the per-mode threshold; stationary
non-walking trip) and by whether the trip has a GPS gap > 300 s (predict()
splits those trips into parts, fit() does not).

Usage (from the repo root):
    python netmob/diagnose_speed.py [--trips 400] [--variant full]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import common as C
import modedetect.detector as det
from modedetect import ModeDetector


def keep_reported_speed(df, max_speed_ms, config, speed_col="speed_ms", max_iterations=10):
    """Drop points above the ceiling; do not overwrite the remaining speeds."""
    if speed_col not in df.columns:
        return df
    return df.loc[~(df[speed_col] > max_speed_ms)].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=400)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default="full")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    model = ModeDetector.load(C.model_path(args.variant, "heldout"))
    C.apply_eval_settings(model, args.variant)
    cfg = model.config
    print(f"max_speed_ms (ceiling) = {model._max_speed_ms:.2f} m/s; "
          f"per-mode thresholds = { {k: round(v, 1) for k, v in model._speed_thresholds.items()} }")

    gps, trips = C.load_data("test")
    extra = [c for c in C.GT_MODE_COLS[2:] if c in trips.columns]
    single = trips[~trips[extra].notna().any(axis=1)]
    label = single[C.MAIN_MODE].replace(C.MODE_REMAP)
    single = single.assign(true=label)[~label.isin(C.MODE_DROP) & label.notna()]
    have_gps = set(gps[C.TRIP_KEY])
    single = single[single[C.TRIP_KEY].isin(have_gps)]
    # up to trips/7 per mode (works across pandas versions)
    sample = single.sample(frac=1, random_state=0).groupby("true").head(max(1, args.trips // 7))
    sgps = gps[gps[C.TRIP_KEY].isin(set(sample[C.TRIP_KEY]))]
    truth = dict(zip(sample[C.TRIP_KEY].astype(str), sample["true"]))
    print(f"sample: {len(sample)} single-mode test trips, {len(sgps):,} points")

    # Reported vs coordinate speed on the raw sample
    p = det.extract_point_features(sgps, cfg)
    lat, lon = p["LATITUDE"].to_numpy(), p["LONGITUDE"].to_numpy()
    dist = np.r_[np.nan, C.haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])]
    dt = p["timestamp"].diff().dt.total_seconds().to_numpy()
    coord = np.where(dt > 0, dist / np.where(dt > 0, dt, 1), np.nan)
    coord[np.r_[True, p[C.TRIP_KEY].to_numpy()[1:] != p[C.TRIP_KEY].to_numpy()[:-1]]] = np.nan
    p = p.assign(coord_speed=coord, true=p[C.TRIP_KEY].astype(str).map(truth))
    tab = p.groupby("true").agg(reported_median=("speed_ms", "median"),
                                coord_median=("coord_speed", "median"),
                                reported_p95=("speed_ms", lambda s: s.quantile(.95)),
                                coord_p95=("coord_speed", lambda s: s.quantile(.95)),
                                median_dt_s=("dt", "median"))
    print("\nPoint speed by labelled mode (m/s): reported SPEED/3.6 vs from coordinates")
    print(tab.round(2).to_string())

    # Would fit() have kept this trip? (same rules as ModeDetector.fit)
    thr = model._speed_thresholds
    spike = p.groupby(C.TRIP_KEY).apply(
        lambda g: bool((g["speed_ms"] > thr.get(truth[str(g.name)], np.inf)).any()))
    cen = p.groupby(C.TRIP_KEY)[["LATITUDE", "LONGITUDE"]].transform("mean")
    rng_m = pd.Series(C.haversine_m(p["LATITUDE"], p["LONGITUDE"], cen["LATITUDE"], cen["LONGITUDE"]),
                      index=p.index).groupby(p[C.TRIP_KEY]).max()
    stationary = (rng_m < cfg.max_range_threshold_m) & (rng_m.index.astype(str).map(truth) != "WALKING")
    kept_by_fit = {str(k) for k in spike.index if not spike[k] and not stationary.get(k, False)}
    gap = p.groupby(C.TRIP_KEY)["timestamp"].apply(lambda t: bool((t.diff().dt.total_seconds() > 300).any()))
    has_gap = {str(k) for k, v in gap.items() if v}

    def run(name, fn, speed_col):
        det.filter_speed_outliers_predict = fn
        model.config.col_speed_kmh = speed_col
        proba = model.predict_proba(sgps, segment=False)
        classes = list(model._encoder.classes_)
        proba["base"] = C.base_trip_key(proba["trip_key"])
        per = proba.groupby("base")[classes].mean()
        return per.idxmax(axis=1)

    def score(pred, keys=None):
        if keys is not None:
            pred = pred[pred.index.isin(keys)]
        if len(pred) == 0:
            return {"trips": 0}
        y = pred.index.map(truth)
        return {"trips": len(pred), "accuracy": round(accuracy_score(y, pred), 3),
                "macro_f1": round(f1_score(y, pred, average="macro"), 3),
                "predicted CAR share": round((pred == "CAR").mean(), 3)}

    original, reported = det.filter_speed_outliers_predict, cfg.col_speed_kmh
    preds = {
        "A predict() as is": run("A", original, reported),
        "B drop points, keep reported speed": run("B", keep_reported_speed, reported),
        "C no speed filter": run("C", lambda df, *a, **k: df, reported),
        "D all motion from coordinates (Copenhagen setup)": run("D", original, None),
    }
    det.filter_speed_outliers_predict, model.config.col_speed_kmh = original, reported

    print("\nHeld-out sample, one prediction per trip:")
    print(pd.DataFrame({k: score(v) for k, v in preds.items()}).T.to_string())

    b = preds["B drop points, keep reported speed"]
    all_keys = set(b.index)
    rows = {
        "B, trips fit() would keep": score(b, kept_by_fit),
        "B, trips fit() would drop": score(b, all_keys - kept_by_fit),
        "B, no GPS gap > 300 s": score(b, all_keys - has_gap),
        "B, with GPS gap > 300 s": score(b, has_gap),
    }
    print("\nVersion B broken down:")
    print(pd.DataFrame(rows).T.to_string())

    per_mode = pd.DataFrame({k: pd.Series(f1_score(v.index.map(truth), v, average=None,
                                                   labels=sorted(set(truth.values()))),
                                          index=sorted(set(truth.values())))
                             for k, v in preds.items()}).round(3)
    print("\nPer-mode F1:")
    print(per_mode.to_string())


if __name__ == "__main__":
    main()
