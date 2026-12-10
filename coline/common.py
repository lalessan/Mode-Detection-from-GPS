"""Shared settings for the large-scale Copenhagen GPS data (validated against the TU survey).

The model is a NetMob25 model trained by ``netmob/train.py``. It is applied with
the report's prediction settings (``netmob/common.py``: label-free GPS cleaning,
coordinate speed, PELT segmentation). Two settings are changed for this data,
both label-free and both from the old ``predict_copenhagen.py`` (git tag pre-cleanup):

* the zigzag fix (``clean_zigzag_angle_deg = 150``): some devices interleave two
  location streams with offset clocks, so the path jumps back and forth. A point
  is dropped when the bearing reverses by more than 150° and both legs are over
  10 m. NetMob and Google Timeline do not have this.
* ``pelt_min_size = 10`` (NetMob: 30), as in ``predict_copenhagen.py``.

Trips come from infostop on each device's points, with the stop and trip
thresholds of ``predict_copenhagen.py``.

Paths come from environment variables (or a ``.env`` file next to this module);
see ``.env.example``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:  # python-dotenv is optional
    pass

HERE = Path(__file__).parent


def _load_netmob_common():
    """netmob/common.py under another name (both folders call it ``common``)."""
    spec = importlib.util.spec_from_file_location("netmob_common", HERE.parent / "netmob" / "common.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["netmob_common"] = module
    spec.loader.exec_module(module)
    return module


NC = _load_netmob_common()


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


# ── Paths ─────────────────────────────────────────────────────────────
RAW_DIR = _env_path("COLINE_RAW_DIR")                  # {year}/{month}/{day}/location-*.csv.gz
GTFS_DIR = _env_path("COLINE_GTFS_DIR")                # Copenhagen GTFS: zip(s), or feeds by period
                                                   # with manifest.json (picked per trip by date)
OSM_ROUTES_DIR = _env_path("COLINE_OSM_ROUTES_DIR")    # Copenhagen OSM route parquets

WORK_DIR = _env_path("COLINE_WORK_DIR") or HERE
DATA_DIR = WORK_DIR / "data"          # trips per month (infostop)
CACHE_DIR = WORK_DIR / "cache"        # cleaned GPS + segment features, per model, settings and month
OUTPUT_DIR = WORK_DIR / "outputs"     # predictions, TU comparison, figures

N_JOBS = int(os.environ.get("COLINE_N_JOBS", NC.N_JOBS))

LOCAL_TZ = "Europe/Copenhagen"


def month_label(year: int, month: int) -> str:
    return f"{year}_{month:02d}"


def trips_path(year: int, month: int) -> Path:
    return DATA_DIR / f"trips_{month_label(year, month)}.parquet"


def available_months(years=None, months=None) -> list[tuple[int, int]]:
    """(year, month) of every prepared month in data/, optionally filtered."""
    out = []
    for p in sorted(DATA_DIR.glob("trips_*_*.parquet")):
        y, m = (int(x) for x in p.stem.split("_")[1:3])
        if (not years or y in years) and (not months or m in months):
            out.append((y, m))
    return out


# ── Raw data ──────────────────────────────────────────────────────────
RAW_COLUMNS = ["timestamp", "aid", "latitude", "longitude", "horizontal_accuracy"]
MAX_ACCURACY_M = 10.0           # points with a worse horizontal accuracy are dropped

# ── Trip detection (infostop, per device) ─────────────────────────────
INFOSTOP_R1_M = 30.0
INFOSTOP_MIN_STAY_S = 300.0
TRIP_GAP_S = 300.0              # a gap longer than this inside a moving period starts a new trip
# moving periods that fail any of these are not trips ("move_short")
MIN_TRIP_POINTS = 10
MIN_TRIP_DURATION_S = 180.0
MIN_TRIP_RANGE_M = 150.0        # largest distance from the trip's centroid

# ── Model and prediction settings ─────────────────────────────────────
MODES = NC.MODES
MODE_LABELS = NC.MODE_LABELS
VARIANTS = NC.VARIANTS
MAIN_VARIANT = NC.MAIN_VARIANT
CPH_SETTINGS = dict(
    clean_zigzag_angle_deg=150.0,
    clean_zigzag_min_dist_m=10.0,
    clean_zigzag_max_passes=10,
    pelt_min_size=10,
)


def model_path(variant: str) -> Path:
    return NC.model_path(variant)


def apply_settings(model, variant: str, postprocess: bool = False, pelt_min_size: int | None = None,
                   pelt_penalty: int | None = None) -> None:
    """The report's prediction settings, Copenhagen context data, and CPH_SETTINGS.

    pelt_penalty overrides the report's penalty (100, fallbacks 50/20/10); the fallbacks
    become 3/4, 1/2 and 1/4 of it (20 gives modedetect's defaults 20 / 15, 10, 5, which
    predict_copenhagen.py used). Passing the report's penalty keeps the report's fallbacks.
    """
    base = NC.base_variant(variant)
    use_gtfs, use_osm = base in ("full", "gtfs"), base == "full"
    if use_gtfs and GTFS_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs COLINE_GTFS_DIR to be set.")
    if use_osm and OSM_ROUTES_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs COLINE_OSM_ROUTES_DIR to be set.")

    cfg = model.config
    cfg.col_latitude, cfg.col_longitude = "latitude", "longitude"
    cfg.col_timestamp, cfg.col_trip_key = "timestamp", "trip_key"
    cfg.gtfs_dir = GTFS_DIR if use_gtfs else None
    cfg.osm_routes_dir = OSM_ROUTES_DIR if use_osm else None
    cfg.n_jobs = N_JOBS
    for name, value in {**NC.PELT_SETTINGS, **NC.CLEAN_SETTINGS, **CPH_SETTINGS}.items():
        setattr(cfg, name, value)
    if pelt_min_size is not None:
        cfg.pelt_min_size = pelt_min_size
    if pelt_penalty is not None and pelt_penalty != NC.PELT_SETTINGS["pelt_penalty"]:
        cfg.pelt_penalty = pelt_penalty
        cfg.pelt_fallback_penalties = [round(pelt_penalty * f) for f in (0.75, 0.5, 0.25)]
    cfg.postprocess_enabled = postprocess
    cfg.dwell_features = NC.has_dwell(variant)


def run_name(variant: str, postprocess: bool, pelt_min_size: int | None = None,
             pelt_penalty: int | None = None, tag: str | None = None) -> str:
    name = variant + ("_pp" if postprocess else "")
    if pelt_penalty is not None and pelt_penalty != NC.PELT_SETTINGS["pelt_penalty"]:
        name += f"_p{pelt_penalty}"
    if pelt_min_size is not None and pelt_min_size != CPH_SETTINGS["pelt_min_size"]:
        name += f"_m{pelt_min_size}"
    return name + (f"_{tag}" if tag else "")


def aid_of(trip_key):
    """Device ID from a trip key '<aid>_trip_<n>' (works on a str or a Series)."""
    if isinstance(trip_key, str):
        return trip_key.rsplit("_trip_", 1)[0]
    return trip_key.str.replace(r"_trip_\d+$", "", regex=True)
