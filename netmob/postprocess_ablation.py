"""Which post-processing rule hurts Level 4?

Re-scores the held-out Level 4 segment predictions of one model with each
modedetect post-processing rule alone, with all rules, and with all rules but
one. It reads the segment features cached by `evaluate.py --variant X`, so it
takes about a minute.

Rules (modedetect.postprocessing.postprocess_segments):
  endpoint    SUBWAY/TRAIN/TRAMWAY segments whose start or end is > 300 m
              from a station get their next most likely mode
  car_to_bus  CAR segments with bus evidence and mean speed <= 25 m/s -> BUS
  sandwich    short CAR segment between two BUS segments -> BUS
  merge       adjacent segments with the same mode are merged

The library has no switch per rule, so a rule is turned off by hiding its
inputs: endpoint without the *_DIST_EP_MAX_M columns, car_to_bus with
SPEED_AVG = inf (fails its speed check), sandwich without GPS_POINTS and
TOTAL_TIME (then treated as long), merge by restoring the segment numbers.
Each rule uses nothing that another rule needs from those inputs.

Outputs in outputs/<variant>_pp_ablation/:
  ablation.csv  Level 4 metrics per combination ("none" must equal
                <variant>, "all" must equal <variant>_pp)
  changes.csv   every segment a rule changes on its own, with the trip's
                labelled modes and whether the change helped or hurt

    python postprocess_ablation.py [--variant full_clean]
"""
from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np
import pandas as pd

from modedetect import ModeDetector
from modedetect.postprocessing import EP_THRESHOLDS, postprocess_segments

import common as C
import evaluate as E

RULES = ("endpoint", "car_to_bus", "sandwich", "merge")
EP_COLS = [col for col, _ in EP_THRESHOLDS.values()]

COMBOS = {"none": ()}
COMBOS.update({r: (r,) for r in RULES})
COMBOS["all"] = RULES
COMBOS.update({f"all but {r}": tuple(x for x in RULES if x != r) for r in RULES})


def hide_inputs(feats: pd.DataFrame, off: set[str]) -> pd.DataFrame:
    f = feats.copy()
    if "endpoint" in off:
        f = f.drop(columns=[c for c in EP_COLS if c in f.columns])
    if "car_to_bus" in off:
        f["SPEED_AVG"] = np.inf
    if "sandwich" in off:
        f = f.drop(columns=[c for c in ("GPS_POINTS", "TOTAL_TIME") if c in f.columns])
    return f


def apply_rules(model, feats, proba, classes, base, on) -> pd.DataFrame:
    if not on:
        return base
    res = postprocess_segments(base[["trip_key", "segment", "predicted_mode"]],
                               hide_inputs(feats, set(RULES) - set(on)),
                               model.config, proba=proba, class_names=classes)
    assert len(res) == len(base) and (res["trip_key"].values == base["trip_key"].values).all()
    if "merge" not in on:
        res["segment"] = base["segment"].values
    trip_conf = base.groupby("trip_key")["confidence"].agg(trip_conf_min="min", trip_conf_mean="mean")
    return res.merge(trip_conf, left_on="trip_key", right_index=True, how="left")


def changed_segments(rule, base, res, gt_df) -> pd.DataFrame:
    d = pd.DataFrame({"rule": rule,
                      "TRIP_KEY": C.base_trip_key(base["trip_key"]).values,
                      "from": base["predicted_mode"].values,
                      "to": res["predicted_mode"].values})
    d = d[d["from"] != d["to"]].merge(gt_df, on="TRIP_KEY")
    d = d[~d["OOS"]]
    d["labelled_modes"] = d["GT_SET"].map(lambda s: "+".join(sorted(s)))
    helped = np.array([t in g and f not in g for f, t, g in zip(d["from"], d["to"], d["GT_SET"])], dtype=bool)
    hurt = np.array([f in g and t not in g for f, t, g in zip(d["from"], d["to"], d["GT_SET"])], dtype=bool)
    d["effect"] = np.select([helped, hurt], ["helped", "hurt"], "neutral")
    return d.drop(columns=["GT_SET", "OOS"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default="full_clean")
    args = ap.parse_args()

    model_file = C.model_path(args.variant, "heldout")
    model = ModeDetector.load(model_file)
    C.apply_eval_settings(model, args.variant, postprocess=True)
    cache = E.FeatureCache(args.variant, "heldout", model_file)
    feats_path = cache.dir / f"segment_features_{E.pelt_tag(model.config)}.parquet"
    if not feats_path.exists():
        raise SystemExit(f"No cached segment features at {feats_path}; run evaluate.py --variant {args.variant} first.")
    feats = pd.read_parquet(feats_path)

    trips = C.read_trips()
    trips = trips[trips[C.PERSON_ID].astype(str).isin(C.load_people("test"))]
    gt_df = C.build_gt_sets(trips)
    gt_df["TRIP_KEY"] = gt_df["TRIP_KEY"].astype(str)

    proba = E.classify(model, feats)
    classes = list(model._encoder.classes_)
    base = pd.DataFrame({"trip_key": feats["trip_key"].values, "segment": feats["segment"].values,
                         "predicted_mode": np.array(classes)[proba.argmax(axis=1)],
                         "confidence": proba.max(axis=1)})

    out = C.OUTPUT_DIR / f"{args.variant}_pp_ablation"
    rows, changes = [], []
    for name, on in COMBOS.items():
        res = apply_rules(model, feats, proba, classes, base, on)
        (out / name.replace(" ", "_")).mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            s = E.level4_analysis(res, gt_df, out / name.replace(" ", "_"))
        rows.append({"rules": name,
                     "all: exact excl. walk": s["all"]["exact_match_no_walk"],
                     "multi-modal: exact excl. walk": s["multi_modal"]["exact_match_no_walk"],
                     "single-mode: exact excl. walk": s["single_modal"]["exact_match_no_walk"],
                     "single-mode: falsely segmented": s["single_modal"]["falsely_segmented"],
                     "single-mode: falsely segmented excl. walk": s["single_modal"]["falsely_segmented_no_walk"]})
        if len(on) == 1:
            changes.append(changed_segments(name, base, res, gt_df))

    table = pd.DataFrame(rows).set_index("rules")
    table.to_csv(out / "ablation.csv")
    changes = pd.concat(changes, ignore_index=True)
    changes.to_csv(out / "changes.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"[{args.variant}] Level 4, held-out ('none' = {args.variant}, 'all' = {args.variant}_pp)\n")
    print(table.to_string())
    print("\nSegments each rule changes on its own (trips with modes in scope):\n")
    print(changes.groupby(["rule", "from", "to", "effect"]).size().unstack("effect", fill_value=0).to_string())
    print("\nLabelled modes of the trips whose segments each rule changes (top 5 per rule):\n")
    for rule, d in changes.groupby("rule"):
        print(f"{rule}: " + ", ".join(f"{k} {v}" for k, v in d["labelled_modes"].value_counts().head(5).items()))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
