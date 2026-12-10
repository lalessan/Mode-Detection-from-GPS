"""Compare mode detection results against TU Copenhagen Area 2024 survey.

Loads predicted parquet files and compares trip distance distributions,
modal split, and temporal patterns against published TU reference data.

Reference: Christiansen & Anderson (2025), "The Danish National Travel Survey
Annual Statistical Report: Copenhagen Area 2024", DTU.
DOI: 10.11581/dtu:00000034

Usage:
    python validate_tu_copenhagen.py --input output_copenhagen/copenhagen_2023_03.parquet
    python validate_tu_copenhagen.py --input output_copenhagen/  # all parquets in dir
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── TU Copenhagen Area 2024 reference data ────────────────────────────

# Table 11a: Journey length by chain type (share of journeys per mode)
TU_DIST_BINS = ["<2 km", "2-3.9 km", "4-9.9 km", "10-19 km", "20-49 km", "≥50 km"]
TU_DIST_EDGES = [0, 2, 4, 10, 20, 50, np.inf]  # km

TU_DIST_BY_MODE = {
    "WALKING":    [0.52, 0.26, 0.20, 0.02, 0.00, 0.00],
    "BIKE":       [0.10, 0.19, 0.41, 0.25, 0.06, 0.00],
    "CAR":        [0.03, 0.07, 0.18, 0.24, 0.27, 0.21],
    "COLLECTIVE": [0.00, 0.02, 0.13, 0.28, 0.42, 0.15],
}

# Table 4: Modal split, journeys by mode chain type (Copenhagen Area 2024)
TU_MODAL_SPLIT = {
    "WALKING": 0.247,
    "BIKE":    0.249,
    "CAR":     0.359,
    "COLLECTIVE": 0.145,  # train + bus + combinations
}

# Overall TU distance distribution (Table 11a marginals, computed from mode shares)
TU_DIST_OVERALL = np.zeros(len(TU_DIST_BINS))
for _m, _s in TU_MODAL_SPLIT.items():
    TU_DIST_OVERALL += _s * np.array(TU_DIST_BY_MODE[_m])
# Normalize (rounding may leave sum slightly off 1)
TU_DIST_OVERALL = TU_DIST_OVERALL / TU_DIST_OVERALL.sum()

# Table 3: Average mileage by mode (km/pers/day, excl. commercial transport)
TU_AVG_MILEAGE = {
    "WALKING": 1.3,
    "BIKE":    2.7,
    "CAR":    17.5,
    "TRAIN":   4.7,
    "BUS":     1.0,
}

# Table 2: Average trip length = 9.6 km (excl. commercial transport)
TU_AVG_TRIP_LENGTH = 9.6

# Table 5 (approximate): Share of weekly trips by day of week (Copenhagen Area 2024)
# Weekdays roughly equal, weekend lower (especially Sunday)
TU_DOW_SHARE = {
    0: 0.155,  # Mon
    1: 0.160,  # Tue
    2: 0.160,  # Wed
    3: 0.155,  # Thu
    4: 0.150,  # Fri
    5: 0.120,  # Sat
    6: 0.100,  # Sun
}

# Table 10 (approximate): Hourly departure distribution (Copenhagen Area 2024)
# Two peaks: morning 7-9, afternoon 15-17
TU_HOURLY_SHARE = np.array([
    0.005, 0.003, 0.002, 0.002, 0.003, 0.010,  # 0-5
    0.035, 0.070, 0.075, 0.055, 0.045, 0.050,  # 6-11
    0.055, 0.055, 0.060, 0.080, 0.075, 0.055,  # 12-17
    0.045, 0.040, 0.035, 0.030, 0.020, 0.010,  # 18-23
])
TU_HOURLY_SHARE = TU_HOURLY_SHARE / TU_HOURLY_SHARE.sum()  # normalize

# Table 2: Average trip duration = 23 min (all modes, excl. commercial)
TU_AVG_TRIP_DURATION_MIN = 23.0

# Derived per-mode median durations (minutes) from TU Table 3 avg mileage,
# TU modal split (≈2.9 trips/person/day) and typical Copenhagen speeds.
TU_DURATION_BY_MODE = {
    "WALKING": 18, "BIKE": 15, "CAR": 22,
    "BUS": 30, "SUBWAY": 25, "TRAIN": 40,
}


# ── Mode mapping ─────────────────────────────────────────────────────

def map_to_tu_mode(mode):
    """Map modedetect predictions to TU categories."""
    mapping = {
        "WALKING": "WALKING", "ON_FOOT": "WALKING",
        "BIKE": "BIKE", "ON_BICYCLE": "BIKE", "CYCLING": "BIKE",
        "CAR": "CAR", "IN_VEHICLE": "CAR",
        "BUS": "COLLECTIVE", "SUBWAY": "COLLECTIVE",
        "TRAIN": "COLLECTIVE", "TRAMWAY": "COLLECTIVE",
    }
    return mapping.get(mode, "OTHER")


# ── Loading ──────────────────────────────────────────────────────────

def load_predictions(input_path: Path) -> pd.DataFrame:
    """Load parquet file(s) with predictions."""
    if input_path.is_dir():
        files = sorted(input_path.glob("copenhagen_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files in {input_path}")
        dfs = [pd.read_parquet(f) for f in files]
        print(f"Loaded {len(files)} parquet files")
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_parquet(input_path)
        print(f"Loaded {input_path.name}")

    print(f"  {len(df)} rows, {df['aid'].nunique()} users")
    print(f"  Modes: {df['predicted_mode'].value_counts().to_dict()}")
    return df


def compute_trip_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-segment statistics from point-level predictions.

    Groups by (aid, trip_id, segment, predicted_mode) so each contiguous
    segment gets its own row with speed/distance computed only from that
    segment's points.  This avoids blending walking and car speeds within
    a single multi-modal trip.
    """
    from modedetect._geo import haversine_m

    trips = df[df["state"] == "move"].copy()
    if "predicted_mode" not in trips.columns or trips["predicted_mode"].isna().all():
        raise ValueError("No predictions found in data")

    trips = trips.dropna(subset=["predicted_mode", "trip_id"])

    # Need segment column; if missing, treat whole trip as one segment
    if "segment" not in trips.columns or trips["segment"].isna().all():
        trips["segment"] = 0

    trips["trip_key"] = trips["aid"].astype(str) + "_" + trips["trip_id"].astype(int).astype(str)
    trips["seg_key"] = trips["trip_key"] + "_s" + trips["segment"].astype(int).astype(str)

    stats = []
    for sk, grp in trips.groupby("seg_key", sort=False):
        grp = grp.sort_values("t")
        if len(grp) < 2:
            continue

        lats, lons = grp["latitude"].values, grp["longitude"].values
        ts = grp["t"].values

        # Distance
        seg_dists = haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
        total_dist_km = seg_dists.sum() / 1000

        # Duration
        dt_s = np.diff(ts).astype("timedelta64[s]").astype(float)
        duration_min = dt_s.sum() / 60
        if duration_min <= 0:
            continue

        # Speed
        valid = dt_s > 0
        if valid.any():
            speeds = seg_dists[valid] / dt_s[valid] * 3.6
            med_speed = np.median(speeds)
        else:
            continue

        # Mode (all points in a segment have the same predicted_mode)
        mode = grp["predicted_mode"].iloc[0]

        # Hour of departure
        dep_hour = pd.Timestamp(ts[0]).hour

        # Day of week
        dep_dow = pd.Timestamp(ts[0]).day_of_week  # 0=Mon, 6=Sun

        stats.append({
            "trip_key": grp["trip_key"].iloc[0],
            "seg_key": sk,
            "aid": grp["aid"].iloc[0],
            "mode": mode,
            "tu_mode": map_to_tu_mode(mode),
            "dist_km": total_dist_km,
            "duration_min": duration_min,
            "med_speed_kmh": med_speed,
            "dep_hour": dep_hour,
            "dep_dow": dep_dow,
            "start_lat": lats[0], "start_lon": lons[0],
            "end_lat": lats[-1], "end_lon": lons[-1],
            "n_points": len(grp),
        })

    return pd.DataFrame(stats)


def aggregate_to_trips(seg_stats: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segment-level stats to trip-level using longest-leg rule.

    The TU survey assigns one mode per trip based on the main transport mode.
    We replicate this by picking the mode of the segment with the longest
    distance within each trip.  Trip-level distance, duration and speed are
    computed from the full trip (all segments combined).
    """
    trips = []
    for tk, grp in seg_stats.groupby("trip_key", sort=False):
        # Main mode = mode of the longest-distance segment
        main_seg = grp.loc[grp["dist_km"].idxmax()]
        main_mode = main_seg["mode"]

        # Trip-level aggregates
        total_dist = grp["dist_km"].sum()
        total_dur = grp["duration_min"].sum()
        # Distance-weighted average speed
        if total_dist > 0:
            avg_speed = total_dist / (total_dur / 60) if total_dur > 0 else 0
        else:
            avg_speed = 0

        trips.append({
            "trip_key": tk,
            "aid": grp["aid"].iloc[0],
            "mode": main_mode,
            "tu_mode": map_to_tu_mode(main_mode),
            "dist_km": total_dist,
            "duration_min": total_dur,
            "med_speed_kmh": avg_speed,
            "dep_hour": grp["dep_hour"].iloc[0],
            "dep_dow": grp["dep_dow"].iloc[0],
            "start_lat": grp.iloc[0]["start_lat"],
            "start_lon": grp.iloc[0]["start_lon"],
            "end_lat": grp.iloc[-1]["end_lat"],
            "end_lon": grp.iloc[-1]["end_lon"],
            "n_segments": len(grp),
            "n_points": grp["n_points"].sum(),
        })

    return pd.DataFrame(trips)


def compute_distance_cap(trip_stats: pd.DataFrame) -> float:
    """Estimate the max meaningful trip distance from the data bounding box."""
    from modedetect._geo import haversine_m

    lat_min, lat_max = trip_stats["start_lat"].quantile(0.01), trip_stats["start_lat"].quantile(0.99)
    lon_min, lon_max = trip_stats["start_lon"].quantile(0.01), trip_stats["start_lon"].quantile(0.99)

    # Diagonal of the bounding box
    diag_km = haversine_m(
        np.array([lat_min]), np.array([lon_min]),
        np.array([lat_max]), np.array([lon_max]),
    )[0] / 1000

    print(f"\n  Data bounding box: lat [{lat_min:.2f}, {lat_max:.2f}], "
          f"lon [{lon_min:.2f}, {lon_max:.2f}]")
    print(f"  Bounding box diagonal: {diag_km:.0f} km")
    return diag_km


# ── Validation plots ─────────────────────────────────────────────────

def plot_overall_distance_distribution(trip_stats: pd.DataFrame, out_dir: Path,
                                       dist_cap_km: float | None = None):
    """Step 1: Compare overall trip distance distribution (GPS vs TU).

    Shows the sampling bias — GPS data tends to have fewer short trips
    and more medium-distance trips than the representative TU survey.
    If dist_cap_km is set, only bins with lower edge < cap are shown,
    and both distributions are renormalized over those bins.
    """
    # Determine which bins to show
    if dist_cap_km is not None:
        keep = [i for i, edge in enumerate(TU_DIST_EDGES[:-1]) if edge < dist_cap_km]
    else:
        keep = list(range(len(TU_DIST_BINS)))
    bins_show = [TU_DIST_BINS[i] for i in keep]
    edges_show = [TU_DIST_EDGES[i] for i in keep] + [TU_DIST_EDGES[keep[-1] + 1]]

    fig, ax = plt.subplots(figsize=(10, 6))
    cap_note = f" (trips < {dist_cap_km:.0f} km)" if dist_cap_km else ""
    fig.suptitle(f"Overall trip distance distribution: GPS vs TU Copenhagen 2024{cap_note}",
                 fontsize=14, fontweight="bold")

    # GPS overall (renormalized over kept bins)
    gps_counts, _ = np.histogram(trip_stats["dist_km"], bins=edges_show)
    gps_pct = gps_counts / gps_counts.sum()

    # TU overall (renormalized over kept bins)
    tu_kept = np.array([TU_DIST_OVERALL[i] for i in keep])
    tu_pct = tu_kept / tu_kept.sum()

    x = np.arange(len(bins_show))
    w = 0.35

    ax.bar(x - w/2, tu_pct, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
    ax.bar(x + w/2, gps_pct, w, label=f"GPS (n={len(trip_stats):,})", color="#FF9800", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bins_show, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Share of trips")
    ax.legend(fontsize=10)

    # Add percentages
    for i in range(len(bins_show)):
        ax.text(i - w/2, tu_pct[i] + 0.01, f"{tu_pct[i]:.0%}",
                ha="center", fontsize=8, color="#1565C0")
        ax.text(i + w/2, gps_pct[i] + 0.01, f"{gps_pct[i]:.0%}",
                ha="center", fontsize=8, color="#E65100")

    plt.tight_layout()
    out_path = out_dir / "validation_overall_distance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)

    # Return full-range gps_overall for reweighting (not capped)
    gps_counts_full, _ = np.histogram(trip_stats["dist_km"], bins=TU_DIST_EDGES)
    return gps_counts_full / gps_counts_full.sum()


def plot_distance_distribution(trip_stats: pd.DataFrame, out_dir: Path,
                               gps_overall: np.ndarray | None = None,
                               dist_cap_km: float | None = None):
    """Step 2: Per-mode distance distributions, reweighted for sampling bias.

    If gps_overall is provided, the GPS per-mode distributions are reweighted
    so that the overall distance distribution matches TU.  This isolates
    classification quality from the GPS sampling bias toward longer trips.
    If dist_cap_km is set, bins beyond the cap are excluded and both
    TU and GPS are renormalized.
    """
    # Determine which bins to show
    if dist_cap_km is not None:
        keep = [i for i, edge in enumerate(TU_DIST_EDGES[:-1]) if edge < dist_cap_km]
    else:
        keep = list(range(len(TU_DIST_BINS)))
    bins_show = [TU_DIST_BINS[i] for i in keep]
    edges_show = [TU_DIST_EDGES[i] for i in keep] + [TU_DIST_EDGES[keep[-1] + 1]]

    # Compute reweighting factors: w(bin) = TU_overall / GPS_overall
    if gps_overall is not None:
        weights_full = np.where(gps_overall > 0, TU_DIST_OVERALL / gps_overall, 0)
        weights = np.array([weights_full[i] for i in keep])
        title_suffix = " (reweighted for distance bias)"
    else:
        weights = np.ones(len(keep))
        title_suffix = ""

    cap_note = f", < {dist_cap_km:.0f} km" if dist_cap_km else ""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Trip distance by mode: GPS vs TU Copenhagen 2024{title_suffix}{cap_note}",
                 fontsize=14, fontweight="bold")

    for ax, (tu_mode, tu_dist_full) in zip(axes.flat, TU_DIST_BY_MODE.items()):
        mode_trips = trip_stats[trip_stats["tu_mode"] == tu_mode]

        # Renormalize TU over kept bins
        tu_dist = np.array([tu_dist_full[i] for i in keep])
        tu_sum = tu_dist.sum()
        tu_dist = tu_dist / tu_sum if tu_sum > 0 else tu_dist

        if len(mode_trips) == 0:
            ax.set_title(f"{tu_mode} (n=0)")
            continue

        # Bin GPS predictions
        gps_counts, _ = np.histogram(mode_trips["dist_km"], bins=edges_show)

        # Apply reweighting
        gps_weighted = gps_counts.astype(float) * weights
        gps_pct = gps_weighted / gps_weighted.sum() if gps_weighted.sum() > 0 else gps_weighted

        x = np.arange(len(bins_show))
        w = 0.35

        ax.bar(x - w/2, tu_dist, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
        ax.bar(x + w/2, gps_pct, w, label=f"GPS (n={len(mode_trips)})", color="#FF9800", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(bins_show, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Share of trips")
        ax.set_title(f"{tu_mode}")
        ax.legend(fontsize=8)
        ax.set_ylim(0, max(max(tu_dist), max(gps_pct)) * 1.2 if gps_weighted.sum() > 0 else 1)

    plt.tight_layout()
    out_path = out_dir / "validation_distance_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_modal_split(trip_stats: pd.DataFrame, out_dir: Path):
    """Compare modal split (by trip count) against TU."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("Modal split: GPS predictions vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    modes = ["WALKING", "BIKE", "CAR", "COLLECTIVE"]
    tu_vals = [TU_MODAL_SPLIT[m] for m in modes]

    total = len(trip_stats)
    gps_vals = [len(trip_stats[trip_stats["tu_mode"] == m]) / total for m in modes]

    x = np.arange(len(modes))
    w = 0.35
    ax.bar(x - w/2, tu_vals, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
    ax.bar(x + w/2, gps_vals, w, label="GPS predictions", color="#FF9800", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Share of trips")
    ax.legend()

    for i, (tv, gv) in enumerate(zip(tu_vals, gps_vals)):
        ax.text(i - w/2, tv + 0.01, f"{tv:.0%}", ha="center", fontsize=9, color="#1565C0")
        ax.text(i + w/2, gv + 0.01, f"{gv:.0%}", ha="center", fontsize=9, color="#E65100")

    plt.tight_layout()
    out_path = out_dir / "validation_modal_split.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_temporal_patterns(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot hourly departure distribution: GPS (all modes) vs TU reference."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Hourly departure distribution: GPS vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    hours = np.arange(24)

    # TU reference (all modes combined)
    ax.bar(hours - 0.2, TU_HOURLY_SHARE, 0.4, label="TU Copenhagen 2024",
           color="#2196F3", alpha=0.7)

    # GPS all modes
    gps_counts, _ = np.histogram(trip_stats["dep_hour"], bins=np.arange(25))
    gps_pct = gps_counts / gps_counts.sum()
    ax.bar(hours + 0.2, gps_pct, 0.4, label=f"GPS (n={len(trip_stats):,})",
           color="#FF9800", alpha=0.7)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of trips")
    ax.set_xticks(hours)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = out_dir / "validation_temporal_patterns.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_speed_distributions(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot speed distributions per mode as violin plots, sorted by median.

    Horizontal dashed lines show TU-consistent expected median speeds.
    """
    # Expected median speeds (km/h) from TU/literature
    tu_expected_speed = {
        "WALKING": 5, "BIKE": 16, "BUS": 25, "CAR": 40,
        "SUBWAY": 35, "TRAIN": 55,
    }
    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    modes_order = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    mode_data = []
    mode_names = []
    medians = []
    for m in modes_order:
        d = trip_stats[trip_stats["mode"] == m]["med_speed_kmh"]
        if len(d) > 5:
            mode_data.append(d.values)
            mode_names.append(m)
            medians.append(np.median(d))

    if not mode_data:
        return

    # Sort by median speed
    sort_idx = np.argsort(medians)
    mode_data = [mode_data[i] for i in sort_idx]
    mode_names = [mode_names[i] for i in sort_idx]
    medians = [medians[i] for i in sort_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Speed distribution by predicted mode (sorted by median)",
                 fontsize=14, fontweight="bold")

    parts = ax.violinplot(mode_data, positions=range(len(mode_data)),
                          showmedians=True, showextrema=False)

    for i, (body, m) in enumerate(zip(parts["bodies"], mode_names)):
        body.set_facecolor(colors_map.get(m, "gray"))
        body.set_alpha(0.6)

    # Mark TU expected speeds
    for i, m in enumerate(mode_names):
        if m in tu_expected_speed:
            ax.plot(i, tu_expected_speed[m], marker="D", color="#1565C0",
                    markersize=8, zorder=5)

    ax.plot([], [], marker="D", color="#1565C0", linestyle="none",
            label="TU expected median", markersize=8)
    parts["cmedians"].set_color("black")
    ax.plot([], [], color="black", linewidth=1.5, label="GPS median")

    n_labels = [f"{m}\n(n={len(d):,})" for m, d in zip(mode_names, mode_data)]
    ax.set_xticks(range(len(mode_names)))
    ax.set_xticklabels(n_labels)
    ax.set_ylabel("Speed (km/h)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = out_dir / "validation_speed_distributions.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_distance_by_mode_boxplot(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot trip distance distributions per mode (box plots)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Trip distance by predicted mode",
                 fontsize=14, fontweight="bold")

    modes_order = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    mode_data = []
    mode_labels = []
    for m in modes_order:
        d = trip_stats[trip_stats["mode"] == m]["dist_km"]
        if len(d) > 5:
            mode_data.append(d.values)
            mode_labels.append(f"{m}\n(n={len(d)})")

    if not mode_data:
        plt.close(fig)
        return

    bp = ax.boxplot(mode_data, labels=mode_labels, patch_artist=True, showfliers=False)

    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    for i, label in enumerate(mode_labels):
        actual_m = label.split("\n")[0]
        bp["boxes"][i].set_facecolor(colors_map.get(actual_m, "gray"))
        bp["boxes"][i].set_alpha(0.6)

    ax.set_ylabel("Trip distance (km)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = out_dir / "validation_distance_by_mode.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_day_of_week(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot trip share by day of week: GPS vs TU reference."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Trip share by day of week: GPS vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    x = np.arange(7)
    w = 0.35

    # TU reference
    tu_vals = np.array([TU_DOW_SHARE[d] for d in range(7)])

    # GPS
    gps_counts = trip_stats.groupby("dep_dow").size().reindex(range(7), fill_value=0)
    gps_pct = gps_counts / gps_counts.sum()

    ax.bar(x - w/2, tu_vals, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
    ax.bar(x + w/2, gps_pct.values, w, label=f"GPS (n={len(trip_stats):,})", color="#FF9800", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(days)
    ax.set_ylabel("Share of trips")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axvline(4.5, color="gray", linestyle="--", alpha=0.5)
    ax.text(5.5, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 0 else 0.18,
            "Weekend", ha="center", fontsize=9, color="gray")

    # Add percentages
    for i in range(7):
        ax.text(i - w/2, tu_vals[i] + 0.003, f"{tu_vals[i]:.0%}",
                ha="center", fontsize=8, color="#1565C0")
        ax.text(i + w/2, gps_pct.values[i] + 0.003, f"{gps_pct.values[i]:.0%}",
                ha="center", fontsize=8, color="#E65100")

    plt.tight_layout()
    out_path = out_dir / "validation_day_of_week.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_duration_by_mode(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot trip duration distributions per mode."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Trip duration by predicted mode", fontsize=14, fontweight="bold")

    modes_order = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    mode_data = []
    mode_labels = []
    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    for m in modes_order:
        d = trip_stats[trip_stats["mode"] == m]["duration_min"]
        if len(d) > 5:
            mode_data.append(d.values)
            mode_labels.append(f"{m}\n(n={len(d)})")

    if not mode_data:
        plt.close(fig)
        return

    bp = ax.boxplot(mode_data, labels=mode_labels, patch_artist=True, showfliers=False)
    for i, label in enumerate(mode_labels):
        actual_m = label.split("\n")[0]
        bp["boxes"][i].set_facecolor(colors_map.get(actual_m, "gray"))
        bp["boxes"][i].set_alpha(0.6)

    ax.set_ylabel("Trip duration (minutes)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = out_dir / "validation_duration_by_mode.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_hourly_by_dow(trip_stats: pd.DataFrame, out_dir: Path):
    """Heatmap of hourly departure share by day of week."""
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ct = pd.crosstab(trip_stats["dep_dow"], trip_stats["dep_hour"])
    matrix = np.zeros((7, 24))
    for d in ct.index:
        for h in ct.columns:
            matrix[int(d), int(h)] = ct.loc[d, h]

    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix_pct = matrix / row_sums

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle("Hourly departure share by day of week",
                 fontsize=14, fontweight="bold")

    im = ax.imshow(matrix_pct, aspect="auto", cmap="YlOrRd",
                   interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Share of day's trips")

    ax.set_yticks(range(7))
    ax.set_yticklabels(days)
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
    ax.set_xlabel("Hour of day")

    for d in range(7):
        for h in range(24):
            val = matrix_pct[d, h]
            if val > 0.005:
                color = "white" if val > matrix_pct.max() * 0.6 else "black"
                ax.text(h, d, f"{val:.0%}", ha="center", va="center",
                        fontsize=6, color=color)

    ax.axhline(4.5, color="white", linewidth=2)
    ax.text(23.8, 5.5, "Weekend", ha="left", va="center", fontsize=9,
            color="gray", style="italic")

    plt.tight_layout()
    out_path = out_dir / "validation_hourly_by_dow.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_duration_comparison(trip_stats: pd.DataFrame, out_dir: Path):
    """Trip duration distributions per mode with TU reference markers."""
    modes_order = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    mode_data = []
    mode_labels = []
    present_modes = []
    for m in modes_order:
        d = trip_stats[trip_stats["mode"] == m]["duration_min"]
        d = d[(d > 0) & (d < 180)]
        if len(d) > 5:
            mode_data.append(d.values)
            mode_labels.append(f"{m}\n(n={len(d)})")
            present_modes.append(m)

    if not mode_data:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Trip duration by mode: GPS vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    bp = ax.boxplot(mode_data, labels=mode_labels, patch_artist=True,
                    showfliers=False, widths=0.6)
    for i, m in enumerate(present_modes):
        bp["boxes"][i].set_facecolor(colors_map.get(m, "gray"))
        bp["boxes"][i].set_alpha(0.5)
        bp["medians"][i].set_color("black")
        bp["medians"][i].set_linewidth(1.5)

    for i, m in enumerate(present_modes):
        if m in TU_DURATION_BY_MODE:
            tu_dur = TU_DURATION_BY_MODE[m]
            ax.plot(i + 1, tu_dur, marker="D", color="#D32F2F", markersize=10,
                    zorder=5, markeredgecolor="white", markeredgewidth=1.5,
                    label="TU reference" if i == 0 else "")

    ax.axhline(TU_AVG_TRIP_DURATION_MIN, color="#D32F2F", linestyle="--",
               alpha=0.5, linewidth=1)
    ax.text(len(present_modes) + 0.3, TU_AVG_TRIP_DURATION_MIN + 1,
            f"TU avg = {TU_AVG_TRIP_DURATION_MIN:.0f} min",
            fontsize=9, color="#D32F2F", va="bottom")

    gps_median = np.median(np.concatenate(mode_data))
    ax.axhline(gps_median, color="#1565C0", linestyle="--", alpha=0.5,
               linewidth=1)
    ax.text(len(present_modes) + 0.3, gps_median + 1,
            f"GPS median = {gps_median:.0f} min",
            fontsize=9, color="#1565C0", va="bottom")

    ax.set_ylabel("Trip duration (minutes)")
    ax.set_ylim(0, 120)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=10, loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "validation_duration_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_mode_maps(df: pd.DataFrame, out_dir: Path):
    """One PNG density map per predicted mode showing all GPS pings."""
    moves = df[df["state"] == "move"].dropna(subset=["predicted_mode"])
    if len(moves) == 0:
        print("  Skipping mode maps (no predictions)")
        return

    modes = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    cmaps = {
        "WALKING": "Oranges", "BIKE": "Blues", "CAR": "Greens",
        "BUS": "Reds", "SUBWAY": "Purples", "TRAIN": "cool",
    }

    lat_min, lat_max = moves["latitude"].quantile(0.001), moves["latitude"].quantile(0.999)
    lon_min, lon_max = moves["longitude"].quantile(0.001), moves["longitude"].quantile(0.999)
    aspect = 1 / np.cos(np.radians((lat_min + lat_max) / 2))

    map_dir = out_dir / "mode_maps"
    map_dir.mkdir(exist_ok=True)

    for mode in modes:
        pts = moves[moves["predicted_mode"] == mode]
        if len(pts) < 10:
            continue

        lats = pts["latitude"].values
        lons = pts["longitude"].values
        mask = ((lats >= lat_min) & (lats <= lat_max) &
                (lons >= lon_min) & (lons <= lon_max))
        lats, lons = lats[mask], lons[mask]

        fig, ax = plt.subplots(figsize=(12, 10))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        h = ax.hist2d(lons, lats, bins=600, cmap=cmaps.get(mode, "hot"),
                       norm=plt.matplotlib.colors.LogNorm(vmin=1),
                       range=[[lon_min, lon_max], [lat_min, lat_max]])

        ax.set_aspect(aspect)
        ax.set_title(f"{mode}  ({len(pts):,} points)",
                     fontsize=16, fontweight="bold", color="white", pad=12)
        ax.tick_params(colors="gray", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("gray")

        cbar = fig.colorbar(h[3], ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label("GPS points (log scale)", color="white", fontsize=10)
        cbar.ax.tick_params(colors="white", labelsize=8)

        plt.tight_layout()
        out_path = map_dir / f"map_{mode.lower()}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved {out_path}")
        plt.close(fig)

    # Also an "all modes" combined map
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    lats = moves["latitude"].values
    lons = moves["longitude"].values
    mask = ((lats >= lat_min) & (lats <= lat_max) &
            (lons >= lon_min) & (lons <= lon_max))
    h = ax.hist2d(lons[mask], lats[mask], bins=800, cmap="inferno",
                   norm=plt.matplotlib.colors.LogNorm(vmin=1),
                   range=[[lon_min, lon_max], [lat_min, lat_max]])
    ax.set_aspect(aspect)
    ax.set_title(f"All modes  ({mask.sum():,} points)",
                 fontsize=16, fontweight="bold", color="white", pad=12)
    ax.tick_params(colors="gray", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("gray")
    cbar = fig.colorbar(h[3], ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("GPS points (log scale)", color="white", fontsize=10)
    cbar.ax.tick_params(colors="white", labelsize=8)

    plt.tight_layout()
    out_path = map_dir / "map_all_modes.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_speed_vs_distance(trip_stats: pd.DataFrame, out_dir: Path):
    """Scatter plot of speed vs distance, colored by mode."""
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle("Speed vs distance by predicted mode", fontsize=14, fontweight="bold")

    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    for mode in ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]:
        d = trip_stats[trip_stats["mode"] == mode]
        if len(d) < 5:
            continue
        ax.scatter(d["dist_km"], d["med_speed_kmh"], alpha=0.3, s=10,
                  color=colors_map.get(mode, "gray"), label=f"{mode} (n={len(d)})")

    ax.set_xlabel("Trip distance (km)")
    ax.set_ylabel("Median speed (km/h)")
    ax.set_xscale("log")
    ax.legend(markerscale=3)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.1, 200)
    ax.set_ylim(0, 120)

    # Add reference zones
    ax.axhspan(3, 7, alpha=0.05, color="#f58231", label="_walk zone")
    ax.axhspan(12, 25, alpha=0.05, color="#4363d8", label="_bike zone")
    ax.axhspan(30, 80, alpha=0.05, color="#3cb44b", label="_car zone")
    ax.text(0.12, 5, "Walk zone", fontsize=8, color="#f58231", alpha=0.7)
    ax.text(0.12, 18, "Bike zone", fontsize=8, color="#4363d8", alpha=0.7)
    ax.text(0.12, 50, "Car zone", fontsize=8, color="#3cb44b", alpha=0.7)

    plt.tight_layout()
    out_path = out_dir / "validation_speed_vs_distance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_transit_endpoints(seg_stats: pd.DataFrame, out_dir: Path,
                           gtfs_dir: Path | None = None):
    """Plot start/end points of SUBWAY/TRAIN/BUS *segments* on a map.

    Uses segment-level data so endpoints reflect where the transit segment
    actually starts/ends (should be near stations), not the full trip.
    """
    try:
        import folium
    except ImportError:
        print("  Skipping transit endpoint map (folium not installed)")
        return

    transit_segs = seg_stats[seg_stats["mode"].isin(["SUBWAY", "TRAIN", "BUS"])]
    if len(transit_segs) < 5:
        print("  Skipping transit endpoint map (too few transit segments)")
        return

    m = folium.Map(
        location=[55.68, 12.57], zoom_start=12,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )

    mode_colors = {"SUBWAY": "#911eb4", "TRAIN": "#42d4f4", "BUS": "#e6194b"}

    for mode in ["SUBWAY", "TRAIN", "BUS"]:
        mode_segs = transit_segs[transit_segs["mode"] == mode]
        if len(mode_segs) == 0:
            continue
        fg = folium.FeatureGroup(name=f"{mode} segments (n={len(mode_segs)})")
        for _, row in mode_segs.iterrows():
            folium.CircleMarker(
                [row["start_lat"], row["start_lon"]], radius=4,
                color=mode_colors[mode], fill=True, fill_opacity=0.6,
                popup=f"{mode} start: {row['dist_km']:.1f}km",
            ).add_to(fg)
            folium.CircleMarker(
                [row["end_lat"], row["end_lon"]], radius=4,
                color=mode_colors[mode], fill=True, fill_opacity=0.3,
                popup=f"{mode} end: {row['dist_km']:.1f}km",
            ).add_to(fg)
        fg.add_to(m)

    # Overlay GTFS stations if available
    if gtfs_dir:
        try:
            from modedetect.features.stops import load_gtfs_stops

            # Historical GTFS: zip files may be in subdirectories
            gtfs_load_dir = gtfs_dir
            if not list(gtfs_dir.glob("*.zip")):
                subdirs = [d for d in sorted(gtfs_dir.iterdir()) if d.is_dir() and list(d.glob("*.zip"))]
                if subdirs:
                    gtfs_load_dir = subdirs[-1]
                    print(f"  GTFS: using {gtfs_load_dir.name} (latest period with zips)")

            stops = load_gtfs_stops(gtfs_load_dir)
            print(f"  GTFS loaded: {len(stops)} stops")

            metro_stops = stops[stops["route_type_set"].apply(lambda s: 1 in s if isinstance(s, (list, set)) else False)]
            rail_stops = stops[stops["route_type_set"].apply(lambda s: 2 in s if isinstance(s, (list, set)) else False)]
            print(f"  Metro stops: {len(metro_stops)}, Rail stops: {len(rail_stops)}")

            if len(metro_stops) > 0:
                fg_metro = folium.FeatureGroup(name=f"Metro stations ({len(metro_stops)})", show=True)
                for _, row in metro_stops.iterrows():
                    folium.CircleMarker(
                        [row["stop_lat"], row["stop_lon"]], radius=8,
                        color="#911eb4", fill=False, weight=2,
                        popup=row.get("stop_name", "Metro"),
                    ).add_to(fg_metro)
                fg_metro.add_to(m)

            if len(rail_stops) > 0:
                fg_rail = folium.FeatureGroup(name=f"Rail stations ({len(rail_stops)})", show=True)
                for _, row in rail_stops.iterrows():
                    folium.CircleMarker(
                        [row["stop_lat"], row["stop_lon"]], radius=8,
                        color="#42d4f4", fill=False, weight=2,
                        popup=row.get("stop_name", "Rail"),
                    ).add_to(fg_rail)
                fg_rail.add_to(m)
        except Exception as e:
            print(f"  Could not load GTFS stations: {e}")
            import traceback; traceback.print_exc()

    folium.LayerControl(collapsed=False).add_to(m)
    out_path = out_dir / "validation_transit_endpoints.html"
    m.save(str(out_path))
    print(f"  Saved {out_path}")


def print_summary_table(trip_stats: pd.DataFrame):
    """Print summary comparison table."""
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY: GPS predictions vs TU Copenhagen Area 2024")
    print("=" * 80)

    # Modal split comparison
    print("\n── Modal split (by trip count) ──")
    print(f"  {'Mode':<12} {'TU ref':>8} {'GPS':>8} {'Diff':>8}  {'GPS trips':>10}")
    total = len(trip_stats)
    for mode in ["WALKING", "BIKE", "CAR", "COLLECTIVE"]:
        tu = TU_MODAL_SPLIT[mode]
        n = len(trip_stats[trip_stats["tu_mode"] == mode])
        gps = n / total if total > 0 else 0
        diff = gps - tu
        print(f"  {mode:<12} {tu:>7.1%} {gps:>7.1%} {diff:>+7.1%}  {n:>10}")

    # Average trip length
    print(f"\n── Average trip length ──")
    avg = trip_stats["dist_km"].median()
    print(f"  TU reference: {TU_AVG_TRIP_LENGTH:.1f} km (mean)")
    print(f"  GPS data:     {avg:.1f} km (median), {trip_stats['dist_km'].mean():.1f} km (mean)")

    # Overall distance distribution
    gps_counts_all, _ = np.histogram(trip_stats["dist_km"], bins=TU_DIST_EDGES)
    gps_overall = gps_counts_all / gps_counts_all.sum()
    weights = np.where(gps_overall > 0, TU_DIST_OVERALL / gps_overall, 0)

    print(f"\n── Overall distance distribution ──")
    print(f"    {'Bin':<12} {'TU':>6} {'GPS':>6} {'Weight':>8}")
    for i, b in enumerate(TU_DIST_BINS):
        print(f"    {b:<12} {TU_DIST_OVERALL[i]:>5.0%} {gps_overall[i]:>5.0%} {weights[i]:>7.2f}x")

    # Distance distribution comparison per mode (reweighted)
    print(f"\n── Distance distribution per mode (reweighted for distance bias) ──")
    for mode in ["WALKING", "BIKE", "CAR", "COLLECTIVE"]:
        mode_trips = trip_stats[trip_stats["tu_mode"] == mode]
        if len(mode_trips) == 0:
            continue
        gps_counts, _ = np.histogram(mode_trips["dist_km"], bins=TU_DIST_EDGES)
        gps_weighted = gps_counts.astype(float) * weights
        gps_pct = gps_weighted / gps_weighted.sum() if gps_weighted.sum() > 0 else gps_weighted
        tu_pct = TU_DIST_BY_MODE[mode]

        print(f"\n  {mode} (n={len(mode_trips)}):")
        print(f"    {'Bin':<12} {'TU':>6} {'GPS':>6} {'Diff':>6}")
        for i, b in enumerate(TU_DIST_BINS):
            print(f"    {b:<12} {tu_pct[i]:>5.0%} {gps_pct[i]:>5.0%} {gps_pct[i]-tu_pct[i]:>+5.0%}")

    # Speed sanity check
    print(f"\n── Median speed per mode (km/h) ──")
    print(f"  {'Mode':<12} {'Median':>8} {'P25':>8} {'P75':>8} {'Trips':>8}")
    for mode in ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]:
        d = trip_stats[trip_stats["mode"] == mode]["med_speed_kmh"]
        if len(d) > 0:
            print(f"  {mode:<12} {d.median():>7.1f} {d.quantile(0.25):>7.1f} "
                  f"{d.quantile(0.75):>7.1f} {len(d):>8}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate mode detection against TU Copenhagen Area 2024")
    parser.add_argument("--input", required=True,
                        help="Parquet file or directory with predictions")
    parser.add_argument("--out-dir", default="validation_tu",
                        help="Output directory for plots (default: validation_tu)")
    parser.add_argument("--gtfs-dir", default=None,
                        help="GTFS directory for transit endpoint station overlay")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = load_predictions(input_path)

    # Compute segment-level stats
    print("\nComputing segment statistics...")
    seg_stats = compute_trip_stats(df)
    print(f"  {len(seg_stats)} segments with predictions")

    # Aggregate to trip-level (longest-leg rule for main mode)
    print("Aggregating to trip level (longest-leg main mode)...")
    trip_stats = aggregate_to_trips(seg_stats)
    print(f"  {len(trip_stats)} trips")

    # Compute bounding box diagonal (max meaningful distance)
    dist_cap_km = compute_distance_cap(trip_stats)

    # Print summary (trip-level)
    print_summary_table(trip_stats)

    # Generate plots
    print("\nGenerating validation plots...")

    # Step 1: overall distance distribution (shows sampling bias), capped
    gps_overall = plot_overall_distance_distribution(trip_stats, out_dir,
                                                     dist_cap_km=dist_cap_km)

    # Step 2: per-mode distance, reweighted for the overall distance bias, capped
    plot_distance_distribution(trip_stats, out_dir, gps_overall=gps_overall,
                               dist_cap_km=dist_cap_km)
    plot_modal_split(trip_stats, out_dir)
    plot_temporal_patterns(trip_stats, out_dir)
    # Speed plots use segment-level data (more meaningful per-mode speeds)
    plot_speed_distributions(seg_stats, out_dir)
    plot_day_of_week(trip_stats, out_dir)
    plot_duration_by_mode(trip_stats, out_dir)
    plot_hourly_by_dow(trip_stats, out_dir)
    plot_duration_comparison(trip_stats, out_dir)
    plot_speed_vs_distance(seg_stats, out_dir)
    # Density maps per mode (uses raw point-level data)
    print("  Generating per-mode density maps...")
    plot_mode_maps(df, out_dir)
    # Transit endpoints use segment-level data (endpoints near actual stations)
    plot_transit_endpoints(seg_stats, out_dir,
                           gtfs_dir=Path(args.gtfs_dir) if args.gtfs_dir else None)

    # Save both levels for further analysis
    seg_stats.to_parquet(out_dir / "segment_stats.parquet", index=False)
    trip_stats.to_parquet(out_dir / "trip_stats.parquet", index=False)
    print(f"\nSegment stats saved to {out_dir}/segment_stats.parquet")
    print(f"Trip stats saved to {out_dir}/trip_stats.parquet")
    print(f"Plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
