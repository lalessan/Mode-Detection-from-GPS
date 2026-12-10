"""Step 2: train a modedetect model, as validate_pipeline.run_modedetect_pipeline() does.

    --split heldout   train on the training people only (default; evaluate on the rest)
    --split all       train on everyone, exactly like validate_pipeline.py

The package drops multi-modal trips itself and runs 5-fold CV internally; the
out-of-fold (OOF) predictions are saved next to the model.

Feature caches: fit() saves its intermediate features in
``models/fit_cache_<variant>_<split>/`` and reloads them on the next run, so
retraining only redoes the classifier. The ``gtfs`` and ``motion`` variants
reuse the context-independent parts of the ``full`` cache (GPS cleaning,
motion statistics; for ``gtfs`` also the stop features), so they only add the
classifier step. The per-mode speed thresholds learned in the first fit are
kept in ``speed_thresholds.json`` and restored when caches are reused (the
package would otherwise recompute them from already-filtered GPS).

Usage:
    python train.py --variant full [--split heldout|all] [--hierarchical] [--fresh]
    python train.py --variant full_clean     # cleaned GPS + coordinate speed (see common.py)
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


def link_shared_cache(variant: str, split: str, ckpt: Path) -> None:
    """Symlink the full variant's context-independent checkpoints into this cache."""
    if C.has_dwell(variant):
        src = C.fit_cache_dir(variant.removesuffix(C.DWELL_SUFFIX), split)
        names = SHARED_FOR_DWELL + [THRESHOLDS_FILE]
    elif C.base_variant(variant) == "full":
        return
    else:
        src = C.fit_cache_dir(full_of(variant), split)
        names = SHARED_FROM_FULL[C.base_variant(variant)] + [THRESHOLDS_FILE]
    linked = []
    for name in names:
        if (src / name).exists() and not (ckpt / name).exists():
            os.symlink((src / name).resolve(), ckpt / name)
            linked.append(name)
    if linked:
        print(f"  reusing from {src.name}: {', '.join(linked)}")


def full_of(variant: str) -> str:
    """The full variant whose cache this variant shares (full or full_clean)."""
    return "full" + (C.CLEAN_SUFFIX if C.is_clean(variant) else "")


def known_thresholds(variant: str, split: str, ckpt: Path) -> dict | None:
    """Speed thresholds from the fit that originally built 01_gps_motion."""
    for path in (ckpt / THRESHOLDS_FILE, C.fit_cache_dir(full_of(variant), split) / THRESHOLDS_FILE):
        if path.exists():
            return json.loads(path.read_text())
    # Caches built before this file existed: the full model's own bundle has them
    zip_path = C.model_path(full_of(variant), split)
    if zip_path.exists():
        return dict(ModeDetector.load(zip_path)._speed_thresholds or {}) or None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default="full")
    ap.add_argument("--split", choices=["heldout", "all"], default="heldout")
    ap.add_argument("--hierarchical", action="store_true",
                    help="hierarchical model (non-motorized/motorized -> subclass)")
    ap.add_argument("--fresh", action="store_true", help="delete cached intermediate features first")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s — %(message)s", datefmt="%H:%M:%S")
    cfg = C.make_config(args.variant, hierarchical=args.hierarchical)

    gps, trips = C.load_data("train" if args.split == "heldout" else "all")
    print(f"[{args.variant}/{args.split}] training on {trips[C.PERSON_ID].nunique():,} people, "
          f"{gps[C.TRIP_KEY].nunique():,} trips with GPS, {len(gps):,} points")

    ckpt = C.fit_cache_dir(args.variant, args.split)
    if args.fresh and ckpt.exists():
        for f in ckpt.iterdir():
            f.unlink()
    ckpt.mkdir(parents=True, exist_ok=True)
    if not args.fresh:
        link_shared_cache(args.variant, args.split, ckpt)
    gps_from_cache = (ckpt / "01_gps_motion.parquet").exists()

    t0 = time.time()
    model = ModeDetector(cfg)
    model.fit(gps, trips, checkpoint_dir=ckpt)
    elapsed = time.time() - t0
    print(f"  fit() completed in {elapsed:.1f}s")

    if not gps_from_cache:
        (ckpt / THRESHOLDS_FILE).write_text(json.dumps(model._speed_thresholds, indent=2))
    else:
        thr = known_thresholds(args.variant, args.split, ckpt)
        if thr:
            model._speed_thresholds = thr
            model._max_speed_ms = max(thr.values())
            if not (ckpt / THRESHOLDS_FILE).exists():
                (ckpt / THRESHOLDS_FILE).write_text(json.dumps(thr, indent=2))
            print("  restored speed thresholds from the original fit")
        else:
            print("  WARNING: speed thresholds were recomputed from cached (already filtered) GPS;\n"
                  "  they can differ slightly from a fresh fit. Use --fresh for an exact retrain.")

    out = C.model_path(args.variant, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)

    info = {
        "variant": args.variant,
        "split": args.split,
        "hierarchical": args.hierarchical,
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
