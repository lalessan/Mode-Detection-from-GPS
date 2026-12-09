"""Step 2: train a modedetect model, as validate_pipeline.run_modedetect_pipeline() does.

    --split heldout   train on the training people only (default; evaluate on the rest)
    --split all       train on everyone, exactly like validate_pipeline.py

The package drops multi-modal trips itself and runs 5-fold CV internally; the
out-of-fold (OOF) predictions are saved next to the model.

Usage:
    python train.py --variant full [--split heldout|all] [--hierarchical] [--fresh]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd
from sklearn.metrics import f1_score

import common as C
from modedetect import ModeDetector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default="full")
    ap.add_argument("--split", choices=["heldout", "all"], default="heldout")
    ap.add_argument("--hierarchical", action="store_true",
                    help="hierarchical model (non-motorized/motorized -> subclass)")
    ap.add_argument("--fresh", action="store_true", help="delete cached intermediate features first")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")
    cfg = C.make_config(args.variant, hierarchical=args.hierarchical)

    gps, trips = C.load_data("train" if args.split == "heldout" else "all")
    print(f"[{args.variant}/{args.split}] training on {trips[C.PERSON_ID].nunique():,} people, "
          f"{gps[C.TRIP_KEY].nunique():,} trips with GPS, {len(gps):,} points")

    ckpt = C.fit_cache_dir(args.variant, args.split)
    if args.fresh and ckpt.exists():
        for f in ckpt.iterdir():
            f.unlink()

    t0 = time.time()
    model = ModeDetector(cfg)
    model.fit(gps, trips, checkpoint_dir=ckpt)
    elapsed = time.time() - t0
    print(f"  fit() completed in {elapsed:.1f}s")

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
