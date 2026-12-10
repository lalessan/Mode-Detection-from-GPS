"""Step 4: collect results from all evaluated runs into report tables.

Writes to ``outputs/``:
  summary.md, summary_headline.csv   headline metrics per run
  summary_per_mode_f1.csv            per-mode F1 per run
  fig_per_mode_f1.png/.pdf           per-mode F1, runs side by side

Usage:
    python summarize.py
"""

from __future__ import annotations

import json

import pandas as pd

import common as C
import figures


def main() -> None:
    runs = sorted(C.OUTPUT_DIR.glob("*/metrics.json"))
    if not runs:
        raise SystemExit(f"No metrics.json found under {C.OUTPUT_DIR}; run evaluate.py first.")

    head_rows, f1_cols, n_trips = [], {}, None
    for path in runs:
        m = json.loads(path.read_text())
        name = path.parent.name
        l3, l4 = m["level3"], m.get("level4", {})
        lo, hi = l3["macro_f1_ci95"]
        head_rows.append({
            "run": name,
            "inputs": m["description"],
            "evaluated on": "held-out people" if m["split"] == "heldout" else "OOF (all people)",
            "postprocess": m["postprocess"],
            "L3 trips": l3["trips"],
            "L3 accuracy": l3["accuracy"],
            "L3 macro F1 [95% CI]": f"{l3['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]",
            "modal split error, trips (pp)": l3["modal_split_error_pp"]["trips"],
            "modal split error, distance (pp)": l3["modal_split_error_pp"]["distance"],
            "L4 all: exact excl. walk": l4.get("all", {}).get("exact_match_no_walk"),
            "L4 multi-modal: exact excl. walk": l4.get("multi_modal", {}).get("exact_match_no_walk"),
            "L4 single-mode falsely segmented": l4.get("single_modal", {}).get("falsely_segmented"),
            "L4 single-mode falsely segmented excl. walk": l4.get("single_modal", {}).get("falsely_segmented_no_walk"),
        })
        per_mode = pd.read_csv(path.parent / "level3_per_mode.csv", index_col="mode")
        f1_cols[name] = per_mode["f1"]
        if m["split"] == "heldout":
            n_trips = per_mode["n_trips"]

    head = pd.DataFrame(head_rows).set_index("run")
    f1 = pd.DataFrame(f1_cols)
    if n_trips is not None:
        f1["n_trips (test)"] = n_trips

    head.to_csv(C.OUTPUT_DIR / "summary_headline.csv")
    f1.to_csv(C.OUTPUT_DIR / "summary_per_mode_f1.csv", index_label="mode")
    md = ["# NetMob25 results", "",
          "## Headline", "", head.to_markdown(), "",
          "## Per-mode F1 (Level 3, single-mode trips)", "", f1.round(3).to_markdown(), ""]
    (C.OUTPUT_DIR / "summary.md").write_text("\n".join(md))
    figures.per_mode_f1(C.OUTPUT_DIR / "summary_per_mode_f1.csv", C.OUTPUT_DIR / "fig_per_mode_f1")
    print("\n".join(md))


if __name__ == "__main__":
    main()
