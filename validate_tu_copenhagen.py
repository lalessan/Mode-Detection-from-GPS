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
    """Compute per-trip statistics from point-level predictions."""
    from modedetect._geo import haversine_m

    trips = df[df["state"] == "move"].copy()
    if "predicted_mode" not in trips.columns or trips["predicted_mode"].isna().all():
        raise ValueError("No predictions found in data")

    trips = trips.dropna(subset=["predicted_mode", "trip_id"])
    trips["trip_key"] = trips["aid"].astype(str) + "_" + trips["trip_id"].astype(int).astype(str)

    stats = []
    for tk, grp in trips.groupby("trip_key"):
        grp = grp.sort_values("t")
        lats, lons = grp["latitude"].values, grp["longitude"].values
        ts = grp["t"].values

        # Distance
        seg_dists = haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
        total_dist_km = seg_dists.sum() / 1000

        # Duration
        dt_s = np.diff(ts).astype("timedelta64[s]").astype(float)
        duration_min = dt_s.sum() / 60

        # Speed
        speeds = np.where(dt_s > 0, seg_dists / dt_s * 3.6, 0)
        med_speed = np.median(speeds) if len(speeds) > 0 else 0

        # Dominant mode
        mode = grp["predicted_mode"].mode().iloc[0]

        # Hour of departure
        dep_hour = pd.Timestamp(ts[0]).hour

        stats.append({
            "trip_key": tk,
            "aid": grp["aid"].iloc[0],
            "mode": mode,
            "tu_mode": map_to_tu_mode(mode),
            "dist_km": total_dist_km,
            "duration_min": duration_min,
            "med_speed_kmh": med_speed,
            "dep_hour": dep_hour,
            "n_points": len(grp),
        })

    return pd.DataFrame(stats)


# ── Validation plots ─────────────────────────────────────────────────

def plot_distance_distribution(trip_stats: pd.DataFrame, out_dir: Path):
    """Compare trip distance distributions per mode against TU reference."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Trip distance distribution: GPS predictions vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    for ax, (tu_mode, tu_dist) in zip(axes.flat, TU_DIST_BY_MODE.items()):
        mode_trips = trip_stats[trip_stats["tu_mode"] == tu_mode]

        if len(mode_trips) == 0:
            ax.set_title(f"{tu_mode} (n=0)")
            continue

        # Bin GPS predictions
        gps_counts, _ = np.histogram(mode_trips["dist_km"], bins=TU_DIST_EDGES)
        gps_pct = gps_counts / gps_counts.sum() if gps_counts.sum() > 0 else gps_counts

        x = np.arange(len(TU_DIST_BINS))
        w = 0.35

        ax.bar(x - w/2, tu_dist, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
        ax.bar(x + w/2, gps_pct, w, label=f"GPS (n={len(mode_trips)})", color="#FF9800", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(TU_DIST_BINS, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Share of trips")
        ax.set_title(f"{tu_mode}")
        ax.legend(fontsize=8)
        ax.set_ylim(0, max(max(tu_dist), max(gps_pct)) * 1.2 if gps_counts.sum() > 0 else 1)

    plt.tight_layout()
    out_path = out_dir / "validation_distance_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_modal_split(trip_stats: pd.DataFrame, out_dir: Path):
    """Compare modal split (by trips and by distance) against TU."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Modal split: GPS predictions vs TU Copenhagen 2024",
                 fontsize=14, fontweight="bold")

    modes = ["WALKING", "BIKE", "CAR", "COLLECTIVE"]
    tu_vals = [TU_MODAL_SPLIT[m] for m in modes]

    # By trip count
    total = len(trip_stats)
    gps_vals = [len(trip_stats[trip_stats["tu_mode"] == m]) / total for m in modes]

    x = np.arange(len(modes))
    w = 0.35
    ax1.bar(x - w/2, tu_vals, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
    ax1.bar(x + w/2, gps_vals, w, label="GPS predictions", color="#FF9800", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylabel("Share of trips")
    ax1.set_title("Modal split (by trip count)")
    ax1.legend()

    # Add percentages
    for i, (tv, gv) in enumerate(zip(tu_vals, gps_vals)):
        ax1.text(i - w/2, tv + 0.01, f"{tv:.0%}", ha="center", fontsize=8, color="#1565C0")
        ax1.text(i + w/2, gv + 0.01, f"{gv:.0%}", ha="center", fontsize=8, color="#E65100")

    # By distance (PKM)
    total_km = trip_stats["dist_km"].sum()
    gps_km_vals = [trip_stats[trip_stats["tu_mode"] == m]["dist_km"].sum() / total_km for m in modes]

    # TU mileage split (Table 8, 2024): Walk 4.5%, Bike 9.7%, Car 63.7%, Collect.bus 3.5%, Train 17.1%
    tu_km_vals = [0.045, 0.097, 0.637, 0.206]  # collective = bus + train

    ax2.bar(x - w/2, tu_km_vals, w, label="TU Copenhagen 2024", color="#2196F3", alpha=0.8)
    ax2.bar(x + w/2, gps_km_vals, w, label="GPS predictions", color="#FF9800", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylabel("Share of PKM")
    ax2.set_title("Modal split (by distance/PKM)")
    ax2.legend()

    for i, (tv, gv) in enumerate(zip(tu_km_vals, gps_km_vals)):
        ax2.text(i - w/2, tv + 0.01, f"{tv:.0%}", ha="center", fontsize=8, color="#1565C0")
        ax2.text(i + w/2, gv + 0.01, f"{gv:.0%}", ha="center", fontsize=8, color="#E65100")

    plt.tight_layout()
    out_path = out_dir / "validation_modal_split.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_temporal_patterns(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot normalized hourly departure distribution per mode."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Temporal patterns: normalized hourly departure by mode",
                 fontsize=14, fontweight="bold")

    colors = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b", "COLLECTIVE": "#911eb4"}
    hours = np.arange(24)

    for mode in ["WALKING", "BIKE", "CAR", "COLLECTIVE"]:
        mode_trips = trip_stats[trip_stats["tu_mode"] == mode]
        if len(mode_trips) < 10:
            continue
        counts, _ = np.histogram(mode_trips["dep_hour"], bins=np.arange(25))
        # Normalize to fraction of that mode's total
        pct = counts / counts.sum()
        ax.plot(hours, pct, label=f"{mode} (n={len(mode_trips)})",
                color=colors.get(mode, "gray"), linewidth=2)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of trips (within mode)")
    ax.set_xticks(hours)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "validation_temporal_patterns.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {out_path}")
    plt.close(fig)


def plot_speed_distributions(trip_stats: pd.DataFrame, out_dir: Path):
    """Plot speed distributions per mode (box plots)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Median trip speed by predicted mode",
                 fontsize=14, fontweight="bold")

    modes_order = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN"]
    mode_data = []
    mode_labels = []
    for m in modes_order:
        d = trip_stats[trip_stats["mode"] == m]["med_speed_kmh"]
        if len(d) > 5:
            mode_data.append(d.values)
            mode_labels.append(f"{m}\n(n={len(d)})")

    if not mode_data:
        plt.close(fig)
        return

    bp = ax.boxplot(mode_data, labels=mode_labels, patch_artist=True, showfliers=False)

    # Expected speed ranges (approximate)
    expected = {"WALKING": (3, 6), "BIKE": (12, 25), "CAR": (20, 60),
                "BUS": (10, 30), "SUBWAY": (20, 50), "TRAIN": (30, 80)}
    colors_map = {"WALKING": "#f58231", "BIKE": "#4363d8", "CAR": "#3cb44b",
                  "BUS": "#e6194b", "SUBWAY": "#911eb4", "TRAIN": "#42d4f4"}

    for i, m in enumerate([m for m in modes_order if f"{m}\n" in "\n".join(mode_labels)]):
        actual_m = mode_labels[i].split("\n")[0]
        bp["boxes"][i].set_facecolor(colors_map.get(actual_m, "gray"))
        bp["boxes"][i].set_alpha(0.6)
        if actual_m in expected:
            lo, hi = expected[actual_m]
            ax.axhspan(lo, hi, xmin=(i + 0.1) / len(mode_data),
                      xmax=(i + 0.9) / len(mode_data),
                      alpha=0.1, color=colors_map.get(actual_m, "gray"))

    ax.set_ylabel("Median speed (km/h)")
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

    # Distance distribution comparison per mode
    print(f"\n── Distance distribution per mode (share of trips in each bin) ──")
    for mode in ["WALKING", "BIKE", "CAR", "COLLECTIVE"]:
        mode_trips = trip_stats[trip_stats["tu_mode"] == mode]
        if len(mode_trips) == 0:
            continue
        gps_counts, _ = np.histogram(mode_trips["dist_km"], bins=TU_DIST_EDGES)
        gps_pct = gps_counts / gps_counts.sum() if gps_counts.sum() > 0 else gps_counts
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
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = load_predictions(input_path)

    # Compute trip-level stats
    print("\nComputing trip statistics...")
    trip_stats = compute_trip_stats(df)
    print(f"  {len(trip_stats)} trips with predictions")

    # Print summary
    print_summary_table(trip_stats)

    # Generate plots
    print("\nGenerating validation plots...")
    plot_distance_distribution(trip_stats, out_dir)
    plot_modal_split(trip_stats, out_dir)
    plot_temporal_patterns(trip_stats, out_dir)
    plot_speed_distributions(trip_stats, out_dir)
    plot_distance_by_mode_boxplot(trip_stats, out_dir)

    # Save trip stats for further analysis
    stats_path = out_dir / "trip_stats.parquet"
    trip_stats.to_parquet(stats_path, index=False)
    print(f"\nTrip stats saved to {stats_path}")
    print(f"Plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
