"""Shared settings for the Google Timeline validation (Copenhagen).

The model is a NetMob25 model trained by ``netmob/train.py``. It is applied with
the report's prediction settings (``netmob/common.py``: label-free GPS cleaning,
coordinate speed, PELT segmentation). Two settings are changed for Google Timeline
data, both label-free and both properties of the data source:

* ``clean_max_jump_m = 2000``: drop trips with a step longer than 2 km. These are
  cell-tower bounces, which Google Timeline has and NetMob does not. (It is off for
  NetMob because there it removes metro/train trips with signal gaps.)
* ``pelt_min_size = 10``: Google Timeline samples about once a minute, so most
  trips have 20-40 points. With the default minimum segment of 30 points such
  trips cannot be split at all.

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
TIMELINE_JSON = _env_path("GT_TIMELINE_JSON")      # "Location History.json" (or Records.json)
GTFS_DIR = _env_path("GT_GTFS_DIR")                # Copenhagen GTFS zip(s), or a folder of feeds
                                                   # by period with manifest.json (modedetect >= 0.3.0)
OSM_ROUTES_DIR = _env_path("GT_OSM_ROUTES_DIR")    # Copenhagen OSM route parquets

WORK_DIR = _env_path("GT_WORK_DIR") or HERE
DATA_DIR = WORK_DIR / "data"          # parsed GPS split into trips
CACHE_DIR = WORK_DIR / "cache"        # cleaned GPS + segment features, per model and settings
OUTPUT_DIR = WORK_DIR / "outputs"     # metrics, tables, figures

GPS_TRIPS = DATA_DIR / "gps_trips.parquet"

N_JOBS = int(os.environ.get("GT_N_JOBS", NC.N_JOBS))

# ── Area and trip detection ───────────────────────────────────────────
# Copenhagen: (lat_min, lat_max, lon_min, lon_max)
BBOX = (55.55, 55.80, 12.30, 12.70)
LOCAL_TZ = "Europe/Copenhagen"

# infostop: trips are the moving points between stops
INFOSTOP_R1_M = 30.0            # wider than infostop's 10 m: Google positions are coarser
INFOSTOP_MIN_STAY_S = 300.0
TRIP_GAP_S = 300.0              # a gap longer than this inside a moving period starts a new trip

# ── Google activity labels ────────────────────────────────────────────
# Google's activity recognition is the only reference. For each Google type,
# which predicted modes count as agreeing with it:
GOOGLE_ACCEPTS = {
    "IN_VEHICLE": {"CAR", "BUS"},               # generic vehicle: car or bus
    "IN_ROAD_VEHICLE": {"CAR", "BUS"},
    "IN_FOUR_WHEELER_VEHICLE": {"CAR", "BUS"},
    "IN_CAR": {"CAR"},
    "IN_BUS": {"BUS"},
    "IN_RAIL_VEHICLE": {"TRAIN", "SUBWAY", "TRAMWAY"},
    "ON_FOOT": {"WALKING"},
    "WALKING": {"WALKING"},
    "ON_BICYCLE": {"BIKE"},
}
# Short names for tables and figures
GOOGLE_LABELS = {"ON_FOOT": "On foot", "WALKING": "Walking", "ON_BICYCLE": "Bicycle",
                 "IN_VEHICLE": "In vehicle", "IN_ROAD_VEHICLE": "Road vehicle",
                 "IN_FOUR_WHEELER_VEHICLE": "Four-wheeler", "IN_CAR": "Car", "IN_BUS": "Bus",
                 "IN_RAIL_VEHICLE": "Rail vehicle"}
# Google rarely reports rail, so a SUBWAY/TRAIN/TRAMWAY prediction cannot be checked
# ("verifiable only" leaves those trips out).
UNVERIFIABLE_MODES = {"SUBWAY", "TRAIN", "TRAMWAY"}

MODES = NC.MODES
MODE_LABELS = NC.MODE_LABELS

# ── Model and prediction settings ─────────────────────────────────────
VARIANTS = NC.VARIANTS
MAIN_VARIANT = NC.MAIN_VARIANT
GOOGLE_SETTINGS = dict(
    clean_max_jump_m=2000.0,
    pelt_min_size=10,
)


def model_path(variant: str) -> Path:
    return NC.model_path(variant)


def apply_settings(model, variant: str, postprocess: bool = False, pelt_min_size: int | None = None,
                   pelt_penalty: int | None = None) -> None:
    """The report's prediction settings, Copenhagen context data, and GOOGLE_SETTINGS.

    pelt_penalty overrides the report's penalty (100, fallbacks 50/20/10); the fallbacks
    become 3/4, 1/2 and 1/4 of it (20 gives modedetect's defaults 20 / 15, 10, 5, as in
    GT-Run 12). Passing the report's penalty keeps the report's fallbacks.
    """
    base = NC.base_variant(variant)
    use_gtfs, use_osm = base in ("full", "gtfs"), base == "full"
    if use_gtfs and GTFS_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs GT_GTFS_DIR to be set.")
    if use_osm and OSM_ROUTES_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs GT_OSM_ROUTES_DIR to be set.")

    cfg = model.config
    cfg.col_latitude, cfg.col_longitude = "latitude", "longitude"
    cfg.col_timestamp, cfg.col_trip_key = "timestamp", "trip_key"
    cfg.gtfs_dir = GTFS_DIR if use_gtfs else None
    cfg.osm_routes_dir = OSM_ROUTES_DIR if use_osm else None
    cfg.n_jobs = N_JOBS
    for name, value in {**NC.PELT_SETTINGS, **NC.CLEAN_SETTINGS, **GOOGLE_SETTINGS}.items():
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
    if pelt_min_size is not None and pelt_min_size != GOOGLE_SETTINGS["pelt_min_size"]:
        name += f"_m{pelt_min_size}"
    return name + (f"_{tag}" if tag else "")
