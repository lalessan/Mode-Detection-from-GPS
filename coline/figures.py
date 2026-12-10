"""Figures for the TU comparison, drawn from the tables validate_tu.py writes.

Restyle without re-running anything:
    python figures.py              # every outputs/<run>/tu/ folder

Same palette and style as netmob/ and google_timeline/figures.py. TU is blue, the
GPS predictions orange. Each figure is saved as PNG (300 dpi) and PDF.
Box plots: box = 25-75%, line = median, whiskers = 5-95%.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import PercentFormatter

import common as C
import tu_reference as TU

TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c8c8c8"
SERIES = ["#257de0", "#f47230", "#00b894"]
TU_COLOR, GPS_COLOR = SERIES[0], SERIES[1]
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


def _style(ax, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _paired_bars(ax, labels, tu, gps, n_gps: int | None = None, pct_labels: bool = True) -> None:
    x, w = np.arange(len(labels)), 0.38
    ax.bar(x - w / 2, tu, w, color=TU_COLOR, label="TU 2024")
    ax.bar(x + w / 2, gps, w, color=GPS_COLOR, label="GPS" + (f" ({n_gps:,} trips)" if n_gps else ""))
    if pct_labels:
        for i, (a, b) in enumerate(zip(tu, gps)):
            ax.text(i - w / 2, a, f"{a:.0%}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
            ax.text(i + w / 2, b, f"{b:.0%}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.3 * max(np.max(tu), np.max(gps), 1e-9))     # room for the legend
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="x", length=0)
    _style(ax)


def fig_modal_split(d: Path, n: int) -> None:
    df = pd.read_csv(d / "modal_split.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    _paired_bars(ax, [TU.TU_MODE_LABELS[m] for m in df["tu_mode"]], df["tu"], df["gps"], n)
    ax.legend(loc="upper left")
    ax.set_title("Modal split, share of trips (main mode)")
    _save(fig, d / "fig_modal_split")


def fig_distance(d: Path, n: int) -> None:
    """Left: all trips (shows the panel's bias). Right: per TU mode, reweighted to TU's overall distances."""
    overall = pd.read_csv(d / "distance_overall.csv")
    by_mode = pd.read_csv(d / "distance_by_mode.csv")
    shown = overall["shown"].to_numpy()
    bins = overall.loc[shown, "bin"].tolist()

    fig = plt.figure(figsize=(9.6, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], wspace=0.35, hspace=0.6)
    ax = fig.add_subplot(gs[:, 0])
    tu, gps = overall.loc[shown, "tu"], overall.loc[shown, "gps"]
    _paired_bars(ax, bins, tu / tu.sum(), gps / gps.sum(), n)
    ax.tick_params(axis="x", rotation=40)
    ax.legend(loc="upper right")
    ax.set_title("All trips by distance")
    for i, mode in enumerate(TU.TU_MODES):
        ax = fig.add_subplot(gs[i // 2, 1 + i % 2])
        m = by_mode[(by_mode["tu_mode"] == mode) & by_mode["shown"]]
        tu, gps = m["tu"], m["gps_reweighted"]
        _paired_bars(ax, bins, tu / max(tu.sum(), 1e-9), gps / max(gps.sum(), 1e-9), pct_labels=False)
        ax.tick_params(axis="x", rotation=40, labelsize=7.5)
        ax.set_title(f"{TU.TU_MODE_LABELS[mode]} ({int(m['trips'].sum()):,})", fontsize=9.5)
    fig.text(0.42, 1.0, "By main mode, reweighted to TU's overall distances", fontsize=10.5,
             fontweight="bold", ha="left")
    _save(fig, d / "fig_distance")


def fig_timing(d: Path, n: int) -> None:
    hourly, dow = pd.read_csv(d / "hourly.csv"), pd.read_csv(d / "dow.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [2.3, 1]})
    a1.plot(hourly["hour"], hourly["tu"], "-o", color=TU_COLOR, ms=3, lw=1.6, label="TU 2024 (approx.)")
    a1.plot(hourly["hour"], hourly["gps"], "-o", color=GPS_COLOR, ms=3, lw=1.6, label=f"GPS ({n:,} trips)")
    a1.set_xticks(range(0, 24, 3))
    a1.set_xlabel("Departure hour (local time)", color=TEXT_2)
    a1.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _style(a1)
    a1.legend(loc="upper left")
    a1.set_title("Departures by hour")
    _paired_bars(a2, dow["day"], dow["tu"], dow["gps"], pct_labels=False)
    a2.set_title("Trips by weekday")
    _save(fig, d / "fig_timing")


def fig_hourly_by_dow(d: Path) -> None:
    hod = pd.read_csv(d / "hourly_by_dow.csv", index_col=0).to_numpy(dtype=float)
    share = hod / np.maximum(hod.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9.6, 2.8))
    im = ax.imshow(share, cmap=SEQ, aspect="auto", vmin=0)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(24), [f"{h:02d}" for h in range(24)], fontsize=7.5)
    ax.tick_params(length=0)
    ax.axhline(4.5, color="white", lw=2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01, format=PercentFormatter(1, decimals=0))
    cb.outline.set_visible(False)
    ax.set_xlabel("Departure hour (local time)", color=TEXT_2)
    ax.set_title("Share of each day's trips by departure hour (GPS)")
    _save(fig, d / "fig_hourly_by_dow")


def _box_by_mode(d: Path, quantity: str, ylabel: str, title: str, fname: str, ref_label: str | None,
                 log: bool = False, ref_line: float | None = None) -> None:
    q = pd.read_csv(d / "by_mode.csv")
    q = q[q["quantity"] == quantity]
    if q.empty:
        return
    if quantity == "speed_kmh":
        q = q.sort_values("p50")
    stats = [{"label": f"{C.MODE_LABELS.get(r.mode, r.mode)}\n({r.n:,})", "whislo": r.p5, "q1": r.p25,
              "med": r.p50, "q3": r.p75, "whishi": r.p95} for r in q.itertuples()]
    fig, ax = plt.subplots(figsize=(0.85 * len(stats) + 1.6, 3.2))
    bp = ax.bxp(stats, showfliers=False, patch_artist=True, widths=0.55)
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor="#6aabf1", lw=0.8)
    for k in ("whiskers", "caps"):
        for line in bp[k]:
            line.set(color="#9dc8f7", lw=0.8)
    for line in bp["medians"]:
        line.set(color=TEXT, lw=1.4)
    if ref_label:
        refs = q["tu_reference"].to_numpy()
        has = ~np.isnan(refs)
        ax.plot(np.arange(1, len(q) + 1)[has], refs[has], "D", color=GPS_COLOR, ms=6, mec="white",
                mew=1, label=ref_label, zorder=5)
    if ref_line is not None:
        ax.axhline(ref_line, color=GPS_COLOR, ls="--", lw=0.9, alpha=0.7, label=f"TU mean, all trips ({ref_line:g})")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(axis="x", length=0)
    _style(ax)
    if ref_label or ref_line is not None:
        ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title)
    _save(fig, d / fname)


def fig_speed_vs_distance(d: Path) -> None:
    s = pd.read_csv(d / "speed_vs_distance.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    for mode, color in zip(C.MODES, palette):
        g = s[s["predicted_mode"] == mode]
        if len(g) >= 5:
            ax.scatter(g["dist_km"], g["median_speed_kmh"], s=3, alpha=0.25, color=color, lw=0,
                       label=f"{C.MODE_LABELS[mode]} ({len(g):,})", rasterized=True)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 200)
    ax.set_ylim(0, 120)
    ax.set_xlabel("Segment distance (km)", color=TEXT_2)
    ax.set_ylabel("Median speed (km/h)", color=TEXT_2)
    _style(ax, "both")
    ax.legend(markerscale=4, fontsize=8, loc="upper left")
    ax.set_title(f"Speed vs distance, sample of {len(s):,} segments")
    _save(fig, d / "fig_speed_vs_distance")


def fig_density(d: Path) -> None:
    """GPS points per map cell for each predicted mode (log colour scale)."""
    f = d / "density.npz"
    if not f.exists():
        return
    z = np.load(f)
    lat, lon = z["lat_edges"], z["lon_edges"]
    modes = [m for m in z["modes"] if z[m].sum() >= 10]
    grids = {"All modes": sum(z[m] for m in modes), **{C.MODE_LABELS[m]: z[m] for m in modes}}
    ncol = 4
    nrow = int(np.ceil(len(grids) / ncol))
    aspect = 1 / np.cos(np.radians(lat.mean()))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow * (lat[-1] - lat[0]) * aspect
                                                  / (lon[-1] - lon[0]) + 0.4 * nrow), squeeze=False)
    for ax, (name, g) in zip(axes.flat, grids.items()):
        ax.pcolormesh(lon, lat, np.where(g > 0, g, np.nan), cmap=SEQ, norm=LogNorm(vmin=1, vmax=max(g.max(), 2)),
                      rasterized=True)
        ax.set_aspect(aspect)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(f"{name} ({int(g.sum()):,} points)", fontsize=9)
    for ax in list(axes.flat)[len(grids):]:
        ax.set_visible(False)
    _save(fig, d / "fig_density")


def fig_car_roads(d: Path) -> None:
    """Share of trips, by predicted main mode, that run >= 1 km along a motorway or
    motortrafikvej (closed to bikes and pedestrians)."""
    f = d / "car_roads.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    r = r[(r["level"] == "trips") & (r["n"] >= 20)]
    allr = r[r["mode"] == "ALL"].iloc[0]
    r = r[r["mode"] != "ALL"]
    fig, ax = plt.subplots(figsize=(4.8, 0.34 * len(r) + 1.0))
    y = np.arange(len(r))
    ax.barh(y, r["share_using"], color=[GPS_COLOR if m == "CAR" else SERIES[0] for m in r["mode"]], height=0.62)
    for i, row in enumerate(r.itertuples()):
        ax.text(row.share_using + 0.006, i, f"{row.share_using:.1%}  ({row.n_using:,} of {row.n:,})",
                va="center", fontsize=8.5, color=TEXT)
    ax.axvline(allr["share_using"], color=TEXT_2, ls="--", lw=0.9)
    ax.text(allr["share_using"] + 0.005, 0.02, f"all trips {allr['share_using']:.1%}", fontsize=8, color=TEXT_2,
            ha="left", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_yticks(y, [C.MODE_LABELS.get(m, m) for m in r["mode"]])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["share_using"].max(), allr["share_using"]) * 1.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Trips with ≥ 1 km on a motorway or motortrafikvej", color=TEXT_2)
    ax.set_title("Trips on car-only roads, by predicted main mode")
    _save(fig, d / "fig_car_roads")


def make_tu_figures(d: Path) -> None:
    d = Path(d)
    n = json.loads((d / "summary.json").read_text())["trips"]
    fig_modal_split(d, n)
    fig_distance(d, n)
    fig_timing(d, n)
    fig_hourly_by_dow(d)
    _box_by_mode(d, "speed_kmh", "Median speed (km/h)", "Segment speed by predicted mode",
                 "fig_speed_by_mode", "TU / literature typical speed")
    _box_by_mode(d, "duration_min", "Trip duration (min)", "Trip duration by main mode (trips < 3 h)",
                 "fig_duration_by_mode", "TU-derived typical duration", ref_line=TU.AVG_TRIP_DURATION_MIN)
    _box_by_mode(d, "dist_km", "Trip distance (km)", "Trip distance by main mode",
                 "fig_distance_by_mode", None, log=True)
    fig_speed_vs_distance(d)
    fig_density(d)
    fig_car_roads(d)


if __name__ == "__main__":
    for d in sorted(C.OUTPUT_DIR.glob("*/tu/")):
        if (d / "summary.json").exists():
            make_tu_figures(d)
            print(f"figures: {d}")
