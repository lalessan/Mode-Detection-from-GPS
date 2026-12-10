"""Report figures, drawn from the CSVs that evaluate.py / summarize.py write.

Restyle without re-running the models:
    python figures.py              # every outputs/<run>/ folder + cross-variant figure

Each figure is saved as PNG (300 dpi) and PDF (vector, for the report).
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
from matplotlib.patches import FancyBboxPatch

import common as C

# ── Palette (dataviz reference palette) ───────────────────────────────
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"
AXIS = "#c8c8c8"
SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3: blue, orange, aqua
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# Use the first installed font; never ask matplotlib for a missing one
# (each miss logs a warning per text element).
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
             if f in _installed), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 9.5,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": TEXT_2,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def label(mode: str) -> str:
    return C.MODE_LABELS.get(mode, mode.title())


def save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def clean_axes(ax, keep=("bottom",)):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


# ── Confusion matrix ──────────────────────────────────────────────────

def confusion_matrix(counts_csv: Path, path: Path) -> None:
    counts = pd.read_csv(counts_csv, index_col=0)
    modes = list(counts.index)
    cm = counts.to_numpy(dtype=float)
    n_row = cm.sum(axis=1)
    pct = cm / np.clip(n_row[:, None], 1, None) * 100
    k = len(modes)

    fig, ax = plt.subplots(figsize=(0.62 * k + 1.9, 0.56 * k + 1.0))
    gap = 0.05
    for i in range(k):
        for j in range(k):
            v = pct[i, j]
            face = SEQ(v / 100) if v > 0 else "#fafafa"
            ax.add_patch(FancyBboxPatch((j - 0.5 + gap, i - 0.5 + gap), 1 - 2 * gap, 1 - 2 * gap,
                                        boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=face, edgecolor="none"))
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v >= 50 else TEXT,
                        fontweight="bold" if i == j else "normal")
        ax.text(k - 0.5 + 0.25, i, f"{int(n_row[i]):,}", ha="left", va="center", fontsize=8.5, color=TEXT_2)
    ax.text(k - 0.5 + 0.25, -0.85, "trips", ha="left", va="center", fontsize=8.5, color=TEXT_2)

    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(k - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(k), [label(m) for m in modes])
    ax.set_yticks(range(k), [label(m) for m in modes])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0, labelcolor=TEXT, pad=4)
    ax.set_xlabel("Predicted mode", color=TEXT_2, labelpad=8)
    ax.set_ylabel("Labelled mode", color=TEXT_2, labelpad=6)
    clean_axes(ax, keep=())
    save(fig, path)


# ── Modal split (dumbbell) ────────────────────────────────────────────

def modal_split(split_csv: Path, path: Path) -> None:
    split = pd.read_csv(split_csv, index_col="mode")
    modes = list(split.index)
    y = np.arange(len(modes))
    xmax = float(split.max().max()) * 100

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.38 * len(modes) + 1.4), sharey=True)
    for ax, kind, title in [(axes[0], "trips", "Share of trips"), (axes[1], "distance", "Share of distance")]:
        t, p = split[f"{kind}_true"].to_numpy() * 100, split[f"{kind}_pred"].to_numpy() * 100
        ax.hlines(y, np.minimum(t, p), np.maximum(t, p), color="#bdbdbd", lw=2, zorder=1)
        ax.scatter(p, y, s=46, color=SERIES[1], edgecolor="white", linewidth=1.0, zorder=3, label="Predicted")
        # Labelled = ring, so it stays visible when it coincides with the prediction
        ax.scatter(t, y, s=110, facecolor="none", edgecolor=SERIES[0], linewidth=2.0, zorder=4, label="Labelled")
        for yi, d in zip(y, p - t):
            ax.text(xmax * 1.24, yi, "0.0 pp" if abs(d) < 0.05 else f"{d:+.1f} pp",
                    ha="right", va="center", fontsize=8.5, color=TEXT_2)
        ax.text(xmax * 1.24, -0.85, "pred − label", ha="right", va="center", fontsize=8, color=TEXT_2)
        ax.set_xlim(0, xmax * 1.25)
        ax.set_xticks([v for v in ax.get_xticks() if v <= xmax * 1.02])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.tick_params(axis="y", length=0)
        clean_axes(ax)
    axes[0].set_yticks(y, [label(m) for m in modes])
    axes[0].set_ylim(len(modes) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.93))
    fig.legend(handles[::-1], labels[::-1], loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.0),
               handletextpad=0.3, columnspacing=1.4, labelcolor=TEXT)
    save(fig, path)


# ── Confidence vs coverage ────────────────────────────────────────────

def confidence(l3_csv: Path, l4_csv: Path | None, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    series = [(pd.read_csv(l3_csv), "coverage", "accuracy", "Single-mode trips: correct mode")]
    if l4_csv is not None and l4_csv.exists():
        l4 = pd.read_csv(l4_csv)
        l4 = l4[l4["trip_confidence"] == "conf_min"]
        series.append((l4, "coverage", "exact_no_walk", "All trips: correct set of modes (excl. walking)"))

    lows, lefts = [], []
    for k, ((df, x, yk, name), color) in enumerate(zip(series, SERIES)):
        xs, ys = df[x].to_numpy() * 100, df[yk].to_numpy() * 100
        lows.append(ys.min())
        lefts.append(xs.min())
        ax.plot(xs, ys, color=color, lw=2, zorder=2, label=name)
        ax.scatter(xs, ys, s=30, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        for xv, yv, t in zip(xs, ys, df["threshold"]):
            if t in (0.5, 0.7, 0.9):
                ax.annotate(f"≥{t:g}", (xv, yv), xytext=(0, 8 if k == 0 else -13),
                            textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)
    ax.set_xlim(102, max(0, min(lefts) - 4))   # reversed: 100% coverage on the left
    ax.set_ylim(max(0, min(lows) - 6), 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Trips kept (coverage)  ·  labels: minimum confidence", color=TEXT_2)
    ax.set_ylabel("Correct", color=TEXT_2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean_axes(ax, keep=("bottom", "left"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), labelcolor=TEXT, fontsize=8.5,
              handlelength=1.6)
    save(fig, path)


# ── Per-mode F1 across variants ───────────────────────────────────────

def run_label(run: str) -> str:
    variant = run.removesuffix("_pp").removesuffix("_alltrain")
    text = C.VARIANTS.get(variant, variant)
    if "_alltrain" in run:
        text += " (OOF)"
    if run.endswith("_pp"):
        text += " + rules"
    return text


def per_mode_f1(f1_csv: Path, path: Path) -> None:
    f1 = pd.read_csv(f1_csv, index_col="mode")
    runs = [c for c in f1.columns if c != "n_trips (test)"]
    modes = [m for m in C.MODES if m in f1.index] + [m for m in f1.index if m not in C.MODES]
    f1 = f1.loc[modes]
    y = np.arange(len(modes))

    fig, ax = plt.subplots(figsize=(6.0, 0.4 * len(modes) + 1.2))
    vals = f1[runs].to_numpy()
    ax.hlines(y, np.nanmin(vals, axis=1), np.nanmax(vals, axis=1), color="#d6d6d6", lw=2, zorder=1)
    for run, color in zip(runs, SERIES + ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]):
        ax.scatter(f1[run], y, s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                   label=run_label(run), clip_on=False)
    ax.set_yticks(y, [label(m) for m in modes])
    ax.set_ylim(len(modes) - 0.5, -0.5)
    lo = np.floor(np.nanmin(vals) * 10) / 10
    ax.set_xlim(max(0.0, lo - 0.05), 1.0)
    ax.set_xlabel("F1 score (single-mode trips)", color=TEXT_2)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    clean_axes(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1 if len(runs) > 2 else len(runs),
              handletextpad=0.3, labelcolor=TEXT, columnspacing=1.4)
    save(fig, path)


# ── Entry points ──────────────────────────────────────────────────────

def make_run_figures(out: Path) -> None:
    if (out / "level3_confusion_counts.csv").exists():
        confusion_matrix(out / "level3_confusion_counts.csv", out / "fig_confusion_matrix")
    if (out / "modal_split.csv").exists():
        modal_split(out / "modal_split.csv", out / "fig_modal_split")
    if (out / "level3_confidence.csv").exists():
        confidence(out / "level3_confidence.csv", out / "level4_confidence.csv", out / "fig_confidence")


def main() -> None:
    runs = sorted(p.parent for p in C.OUTPUT_DIR.glob("*/metrics.json"))
    for out in runs:
        make_run_figures(out)
        print(f"figures: {out}")
    if (C.OUTPUT_DIR / "summary_per_mode_f1.csv").exists():
        per_mode_f1(C.OUTPUT_DIR / "summary_per_mode_f1.csv", C.OUTPUT_DIR / "fig_per_mode_f1")
        print(f"figures: {C.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
