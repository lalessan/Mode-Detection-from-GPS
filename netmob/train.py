"""Step 2: train a modedetect model on the training people.

The package drops multi-modal trips itself and runs 5-fold CV internally; the
out-of-fold (OOF) predictions are saved next to the model.

Feature caches: fit() saves its intermediate features in
``models/fit_cache_<variant>_heldout/`` and reloads them on the next run, so
retraining only redoes the classifier. ``gtfs_clean`` and ``motion_clean``
reuse the context-independent parts of the ``full_clean`` cache (GPS cleaning,
motion statistics; for ``gtfs_clean`` also the stop features), and
``full_clean_dwell`` reuses everything except the stop features, so train
``full_clean`` first. The per-mode speed thresholds learned in the first fit
are kept in ``speed_thresholds.json`` and restored when caches are reused (the
package would otherwise recompute them from already-cleaned GPS).

Usage:
    python train.py --variant full_clean [--fresh]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

import common as C
from modedetect import ModeDetector


FULL = "full_clean"
# fit() checkpoint files that do not depend on GTFS/OSM, per variant
SHARED_FROM_FULL = {
    "motion": ["01_gps_motion.parquet", "02_stats.parquet", "02_pct_map.parquet"],
    "gtfs": ["01_gps_motion.parquet", "02_stats.parquet", "02_pct_map.parquet",
             "03_stop_features.parquet", "03a_metro_ep_features.parquet",
             "03b_bus_seq_features.parquet"],
}
THRESHOLDS_FILE = "speed_thresholds.json"
# *_dwell variants only add stop-level features: reuse everything else,
# including the per-point stop lookup (03_stop_point_cache.npz)
SHARED_FOR_DWELL = ["01_gps_motion.parquet", "02_stats.parquet", "02_pct_map.parquet",
                    "03_stop_point_cache.npz", "03a_metro_ep_features.parquet",
                    "03b_bus_seq_features.parquet", "04_route_features.parquet",
                    "04_route_signals.parquet"]


def link_shared_cache(variant: str, ckpt: Path) -> None:
    """Symlink full_clean's checkpoints that this variant shares into its cache."""
    if C.drops_tram_endpoints(variant) and C.base_variant(variant) == "full":
        # same features as full_clean, three columns left out: reuse all of them.
        # Other *_notram variants (e.g. gtfs_clean_notram) fall through to their base's list,
        # so they do not pick up OSM route features their config cannot compute at prediction.
        names = sorted(p.name for p in C.fit_cache_dir(FULL).iterdir()
                       if not p.name.startswith("05_") and p.name != THRESHOLDS_FILE)
    elif C.has_dwell(variant):
        names = SHARED_FOR_DWELL
    elif variant == FULL:
        return
    else:
        names = SHARED_FROM_FULL[C.base_variant(variant)]
    src = C.fit_cache_dir(FULL)
    names = names + [THRESHOLDS_FILE]
    linked = []
    for name in names:
        if (src / name).exists() and not (ckpt / name).exists():
            os.symlink((src / name).resolve(), ckpt / name)
            linked.append(name)
    if linked:
        print(f"  reusing from {src.name}: {', '.join(linked)}")


def known_thresholds(ckpt: Path) -> dict | None:
    """Speed thresholds from the fit that originally built 01_gps_motion."""
    for path in (ckpt / THRESHOLDS_FILE, C.fit_cache_dir(FULL) / THRESHOLDS_FILE):
        if path.exists():
            return json.loads(path.read_text())
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=FULL)
    ap.add_argument("--fresh", action="store_true", help="delete cached intermediate features first")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s — %(message)s", datefmt="%H:%M:%S")
    cfg = C.make_config(args.variant)

    gps, trips = C.load_data("train")
    print(f"[{args.variant}] training on {trips[C.PERSON_ID].nunique():,} people, "
          f"{gps[C.TRIP_KEY].nunique():,} trips with GPS, {len(gps):,} points")

    ckpt = C.fit_cache_dir(args.variant)
    if args.fresh and ckpt.exists():
        for f in ckpt.iterdir():
            f.unlink()
    ckpt.mkdir(parents=True, exist_ok=True)
    if not args.fresh:
        link_shared_cache(args.variant, ckpt)
    gps_from_cache = (ckpt / "01_gps_motion.parquet").exists()

    t0 = time.time()
    model = ModeDetector(cfg)
    model.fit(gps, trips, checkpoint_dir=ckpt)
    elapsed = time.time() - t0
    print(f"  fit() completed in {elapsed:.1f}s")

    if not gps_from_cache:
        (ckpt / THRESHOLDS_FILE).write_text(json.dumps(model._speed_thresholds, indent=2))
    else:
        thr = known_thresholds(ckpt)
        if thr:
            model._speed_thresholds = thr
            model._max_speed_ms = max(thr.values())
            if not (ckpt / THRESHOLDS_FILE).exists():
                (ckpt / THRESHOLDS_FILE).write_text(json.dumps(thr, indent=2))
            print("  restored speed thresholds from the original fit")
        else:
            print("  WARNING: speed thresholds were recomputed from cached (already filtered) GPS;\n"
                  "  they can differ slightly from a fresh fit. Use --fresh for an exact retrain.")

    out = C.model_path(args.variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)

    info = {
        "variant": args.variant,
        "description": C.VARIANTS[args.variant],
        "train_people": int(trips[C.PERSON_ID].nunique()),
        "n_features": len(model._feature_list) if model._feature_list else None,
        "classes": list(model._encoder.classes_) if getattr(model, "_encoder", None) is not None else None,
        "fit_seconds": round(elapsed),
        "max_speed_ms": model._max_speed_ms,
    }
    oof = model._oof_predictions
    if oof is not None:
        info["oof_trips"] = len(oof)
        info["oof_macro_f1"] = round(f1_score(oof["true_label"], oof["pred_label"], average="macro"), 4)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2))

    print(json.dumps(info, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
