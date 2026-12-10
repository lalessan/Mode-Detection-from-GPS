"""Figures for the Google Timeline validation, drawn from the CSVs evaluate.py writes.

Restyle without re-running the model:
    python figures.py              # every outputs/<run>/ folder

Same palette and style as netmob/figures.py. Each figure is saved as PNG (300 dpi)
and PDF.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import common as C

TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c8c8c8"
SERIES = ["#257de0", "#f47230", "#00b894"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
             if f in _installed), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 9.5, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 10, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": TEXT_2, "ytick.labelcolor": TEXT, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})


def _save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def fig_confusion(run_dir: Path, min_trips: int = 5) -> None:
    """Rows: Google's label; columns: predicted mode; cells: share of the row's trips.
    Outlined cells are the predictions that count as agreeing."""
    tab = pd.read_csv(run_dir / "confusion_trips.csv", index_col=0)
    tab = tab[tab.sum(axis=1) >= min_trips]
    if tab.empty:
        return
    share = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(0.75 * len(tab.columns) + 2.2, 0.5 * len(tab) + 1.3))
    ax.imshow(share.to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, g in enumerate(share.index):
        for j, m in enumerate(share.columns):
            v = share.iloc[i, j]
            ax.text(j, i, f"{v:.0%}" if tab.iloc[i, j] else "", ha="center", va="center",
                    fontsize=8.5, color="white" if v > 0.55 else TEXT)
            if m in C.GOOGLE_ACCEPTS.get(g, ()):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.6, ec=SERIES[1]))
    ax.set_xticks(range(len(share.columns)), [C.MODE_LABELS.get(m, m) for m in share.columns])
    ax.set_yticks(range(len(share)), [f"{C.GOOGLE_LABELS.get(g, g)} ({int(tab.loc[g].sum())})"
                                      for g in share.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted mode (most time in trip)", color=TEXT_2)
    ax.set_title("Predicted mode by Google activity, share of trips")
    _save(fig, run_dir / "fig_confusion")


def fig_confidence(run_dir: Path) -> None:
    """Agreement with Google as low-confidence trips are left out."""
    df = pd.read_csv(run_dir / "confidence.csv")
    df = df[df["trip_confidence"] == "conf_mean"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for color, (subset, label) in zip(SERIES, [("all", "All trips"), ("verifiable", "Verifiable only")]):
        d = df[df["trips"] == subset]
        ax.plot(d["coverage"], d["agreement"], "-o", color=color, ms=3.5, lw=1.6, label=label)
    ax.set_xlim(1.02, 0)
    ax.set_xlabel("Share of trips kept (mean segment confidence ≥ threshold)", color=TEXT_2)
    ax.set_ylabel("Agreement with Google", color=TEXT_2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right")
    ax.set_title("Agreement vs. confidence")
    _save(fig, run_dir / "fig_confidence")


def fig_modal_split(run_dir: Path) -> None:
    """Share of moving time by predicted mode."""
    split = pd.read_csv(run_dir / "modal_split.csv", index_col=0)["time"]
    fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(split) + 0.9))
    y = np.arange(len(split))
    ax.barh(y, split.to_numpy(), color=SERIES[0], height=0.62)
    for i, v in enumerate(split.to_numpy()):
        ax.text(v + 0.008, i, f"{v:.1%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [C.MODE_LABELS.get(m, m) for m in split.index])
    ax.invert_yaxis()
    ax.set_xlim(0, split.max() * 1.18)
    ax.xaxis.set_visible(False)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Predicted modes, share of moving time")
    _save(fig, run_dir / "fig_modal_split")


def make_run_figures(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    fig_confusion(run_dir)
    fig_confidence(run_dir)
    fig_modal_split(run_dir)


if __name__ == "__main__":
    for d in sorted(C.OUTPUT_DIR.glob("*/")):
        if (d / "confusion_trips.csv").exists():
            make_run_figures(d)
            print(f"figures: {d}")
