"""Shared settings and helpers for the NetMob25 training/evaluation scripts.

Everything that decides *what the model is* (config, label handling, GPS
linking, evaluation settings) is copied from the modedetect side of
``Mode-Detection-from-GPS/validate_pipeline.py`` so results are comparable.

Paths come from environment variables (or a ``.env`` file next to this module);
see ``.env.example``.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:  # python-dotenv is optional
    pass

from modedetect import ModeDetectConfig

# Show progress immediately in nohup/redirected logs
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

HERE = Path(__file__).parent


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


# ── Paths ─────────────────────────────────────────────────────────────
GPS_DIR = _env_path("NETMOB_GPS_DIR")          # folder of per-person GPS CSVs
TRIPS_PATH = _env_path("NETMOB_TRIPS_PATH")    # trips_dataset.csv
GTFS_DIR = _env_path("NETMOB_GTFS_DIR")        # Paris GTFS zips (IDFM + SNCF Transilien/RER)
OSM_ROUTES_DIR = _env_path("NETMOB_OSM_ROUTES_DIR")  # pre-extracted OSM route parquets

WORK_DIR = _env_path("NETMOB_WORK_DIR") or HERE
DATA_DIR = WORK_DIR / "data"        # linked GPS, person split
MODELS_DIR = WORK_DIR / "models"    # trained model bundles + fit caches
OUTPUT_DIR = WORK_DIR / "outputs"   # metrics, tables, figures

GPS_LINKED = DATA_DIR / "gps_linked.parquet"
SPLIT_CSV = DATA_DIR / "person_split.csv"

N_JOBS = int(os.environ.get("NETMOB_N_JOBS", "15"))

# ── NetMob25 columns (as in validate_pipeline.py) ─────────────────────
TRIP_KEY = "KEY"
PERSON_ID = "ID"            # in trips_dataset.csv
GPS_PERSON = "FILE_NAME"    # in the linked GPS (CSV file stem = person ID)
MAIN_MODE = "Main_Mode"
GT_MODE_COLS = ["Main_Mode", "Mode_1", "Mode_2", "Mode_3", "Mode_4", "Mode_5"]
MULTI_MODAL_COLS = ["Multi_Modal", "MULTI_MODAL", "multi_modal"]

# Label handling, identical to validate_pipeline.py
MODE_REMAP = {
    "PRIV_CAR_DRIVER": "CAR",
    "PRIV_CAR_PASSENGER": "CAR",
    "LIGHT_COMM_VEHICLE": "CAR",
    "TAXI": "CAR",
    "TRAIN_EXPRESS": "TRAIN",
}
MODE_DROP = ["OTHER", "PLANE", "ON_DEMAND", "ELECT_BIKE", "ELECT_SCOOTER", "TWO_WHEELER"]
OOS_MODES = {"PLANE", "OTHER"}   # trips with these modes are excluded from Level 4

# ── Model variants (context data used) ────────────────────────────────
VARIANTS = {
    "full": "GPS + GTFS stops + OSM routes",
    "gtfs": "GPS + GTFS stops",
    "motion": "GPS only",
}
# "<variant>_clean": same context data, but trained and applied on GPS cleaned by
# modedetect's label-free clean_gps() (the Copenhagen / Google Timeline steps),
# with speed computed from coordinates everywhere and without fit()'s
# label-based trip filters, so training and prediction see the same data.
CLEAN_SUFFIX = "_clean"
VARIANTS.update({v + CLEAN_SUFFIX: d + ", cleaned GPS, coordinate speed"
                 for v, d in list(VARIANTS.items())})
# "<variant>_dwell": adds the DWELL_* features (stop events at bus stops vs
# elsewhere, per km) to separate buses from cars on the same streets.
DWELL_SUFFIX = "_dwell"
VARIANTS["full_clean_dwell"] = VARIANTS["full_clean"] + " + bus-stop dwell features"


def base_variant(variant: str) -> str:
    """Context data of a variant: full, gtfs or motion."""
    return variant.removesuffix(DWELL_SUFFIX).removesuffix(CLEAN_SUFFIX)


def is_clean(variant: str) -> bool:
    return variant.removesuffix(DWELL_SUFFIX).endswith(CLEAN_SUFFIX)


def has_dwell(variant: str) -> bool:
    return variant.endswith(DWELL_SUFFIX)

MODES = ["WALKING", "BIKE", "CAR", "BUS", "SUBWAY", "TRAIN", "TRAMWAY"]
MODE_LABELS = {"WALKING": "Walking", "BIKE": "Bike", "CAR": "Car", "BUS": "Bus",
               "SUBWAY": "Metro", "TRAIN": "Train", "TRAMWAY": "Tram"}


def make_config(variant: str, hierarchical: bool = False) -> ModeDetectConfig:
    """The training config from validate_pipeline.run_modedetect_pipeline().

    Only GTFS/OSM are switched off for the ablation variants.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {list(VARIANTS)}")
    base = base_variant(variant)
    use_gtfs = base in ("full", "gtfs")
    use_osm = base == "full"
    if use_gtfs and GTFS_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs NETMOB_GTFS_DIR to be set.")
    if use_osm and OSM_ROUTES_DIR is None:
        raise SystemExit(f"Variant {variant!r} needs NETMOB_OSM_ROUTES_DIR to be set.")

    settings = dict(
        col_latitude="LATITUDE",
        col_longitude="LONGITUDE",
        col_timestamp="timestamp",
        col_trip_key="KEY",
        col_speed_kmh="SPEED",
        col_main_mode="Main_Mode",
        gtfs_dir=GTFS_DIR if use_gtfs else None,
        osm_routes_dir=OSM_ROUTES_DIR if use_osm else None,
        gap_offset_s=13.0,
        gap_threshold_s=300.0,
        min_trip_duration_s=180,
        min_gps_points=10,
        stop_search_radius_m=50,
        route_search_radius_m=20,
        route_densify_spacing_m=10,
        n_folds=5,
        n_jobs=N_JOBS,
        random_state=0,
        hierarchical=hierarchical,
    )
    settings.update(CLEAN_SETTINGS if is_clean(variant) else LEGACY_SETTINGS)
    if has_dwell(variant):
        settings["dwell_features"] = True
    return ModeDetectConfig(**settings)


# validate_pipeline.py's behaviour, pinned explicitly: modedetect >= 0.2.0
# cleans by default, so the plain variants must switch it off to stay a
# reproduction.
LEGACY_SETTINGS = dict(
    clean_gps=False,
    fit_label_filters=True,
    predict_split_gaps=True,
    predict_speed_ceiling=True,
)

# Only these settings differ for the *_clean variants
CLEAN_SETTINGS = dict(
    col_speed_kmh=None,         # speed from coordinates, as for Copenhagen / Google Timeline
    clean_gps=True,             # modedetect.cleaning.clean_gps in fit() and predict()
    fit_label_filters=False,    # no per-mode p99 speed / non-walking stationary trip filters
    # The 2 km jump check (Google Timeline cell-tower bounces) drops ~45% of
    # NetMob metro/train trips, whose jumps are signal gaps at plausible speed
    # (cleaning_report.py). Impossible jumps are still caught by the 500 km/h check.
    clean_max_jump_m=None,
    # predict() normally also splits trips at gaps > 300 s and drops points above
    # the learned max speed; fit() does neither, so skip both to keep training
    # and prediction identical. Only affects prediction (no retraining needed).
    predict_split_gaps=False,
    predict_speed_ceiling=False,
)


def apply_eval_settings(model, variant: str, postprocess: bool = False) -> None:
    """Settings validate_pipeline.level4_multimodal() applies before segmenting.

    Also restores the local GTFS/OSM paths, which are stripped when saving.
    """
    cfg = make_config(variant)
    model.config.gtfs_dir = cfg.gtfs_dir
    model.config.osm_routes_dir = cfg.osm_routes_dir
    model.config.n_jobs = N_JOBS   # validate_pipeline used min(15, cpus); only speed differs
    model.config.pelt_model = "l2"
    model.config.pelt_jump = 20
    model.config.pelt_penalty = 100
    model.config.pelt_fallback_penalties = [50, 20, 10]
    if postprocess:
        model.config.postprocess_enabled = True
    # Models trained before a setting existed load its default: set it explicitly
    for name, value in (CLEAN_SETTINGS if is_clean(variant) else LEGACY_SETTINGS).items():
        setattr(model.config, name, value)
    model.config.dwell_features = has_dwell(variant)


def model_path(variant: str, split: str) -> Path:
    tag = "" if split == "heldout" else "_alltrain"
    return MODELS_DIR / f"netmob25_{variant}{tag}.zip"


def fit_cache_dir(variant: str, split: str) -> Path:
    return MODELS_DIR / f"fit_cache_{variant}_{split}"


def output_dir(variant: str, split: str, postprocess: bool) -> Path:
    name = variant + ("" if split == "heldout" else "_alltrain") + ("_pp" if postprocess else "")
    return OUTPUT_DIR / name


# ── Data access ───────────────────────────────────────────────────────

def read_trips() -> pd.DataFrame:
    """trips_dataset.csv, read exactly as validate_pipeline.py does."""
    return pd.read_csv(TRIPS_PATH)


def load_people(split: str) -> set[str] | None:
    """Person IDs in a split; None means everyone."""
    if split == "all":
        return None
    people = pd.read_csv(SPLIT_CSV, dtype={PERSON_ID: str})
    want = "test" if split == "test" else "train"
    return set(people.loc[people["split"] == want, PERSON_ID])


def load_data(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linked GPS and trips for 'train', 'test' or 'all' people."""
    gps = pd.read_parquet(GPS_LINKED)
    trips = read_trips()
    people = load_people(split)
    if people is not None:
        gps = gps[gps[GPS_PERSON].astype(str).isin(people)].reset_index(drop=True)
        trips = trips[trips[PERSON_ID].astype(str).isin(people)].reset_index(drop=True)
    return gps, trips


# ── Ground truth (validate_pipeline._build_gt_sets + multi-modal flag) ─

def build_gt_sets(trips_df: pd.DataFrame) -> pd.DataFrame:
    available = [c for c in GT_MODE_COLS if c in trips_df.columns]
    df = trips_df.copy()
    for c in available:
        df[c] = df[c].replace(MODE_REMAP)

    df["GT_SET"] = [
        {m for m in row if pd.notna(m) and m not in MODE_DROP}
        for row in df[available].itertuples(index=False)
    ]
    df["OOS"] = [
        bool({m for m in row if pd.notna(m)} & OOS_MODES)
        for row in trips_df[available].itertuples(index=False)
    ]

    mm_col = next((c for c in MULTI_MODAL_COLS if c in trips_df.columns), None)
    if mm_col:
        mm_keys = set(trips_df.loc[trips_df[mm_col] == True, TRIP_KEY])  # noqa: E712
        df["IS_MULTIMODAL"] = df[TRIP_KEY].isin(mm_keys)
    else:
        df["IS_MULTIMODAL"] = df["GT_SET"].apply(len) > 1

    return df[[TRIP_KEY, "GT_SET", "OOS", "IS_MULTIMODAL"]].rename(columns={TRIP_KEY: "TRIP_KEY"})


def jaccard(pred_set: set, gt_set: set) -> float:
    union = pred_set | gt_set
    return 1.0 if not union else len(pred_set & gt_set) / len(union)


def jaccard_excl_walking(pred_set: set, gt_set: set) -> float:
    return jaccard(pred_set - {"WALKING"}, gt_set - {"WALKING"})


_PART_SUFFIX = re.compile(r"__\d+$")


def base_trip_key(keys: pd.Series) -> pd.Series:
    """predict() splits trips at long GPS gaps into '<key>__<i>'; undo that."""
    return keys.astype(str).str.replace(_PART_SUFFIX, "", regex=True)


# ── Geometry ──────────────────────────────────────────────────────────

def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def trip_length_m(gps: pd.DataFrame) -> pd.Series:
    """Path length per trip (sum of point-to-point distances), indexed by KEY as str."""
    g = gps.sort_values([TRIP_KEY, "timestamp"])
    key = g[TRIP_KEY].astype(str).to_numpy()
    lat, lon = g["LATITUDE"].to_numpy(), g["LONGITUDE"].to_numpy()
    step = np.zeros(len(g))
    step[1:] = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    step[np.r_[True, key[1:] != key[:-1]]] = 0.0
    return pd.Series(step).groupby(key).sum()
