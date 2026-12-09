# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Transport Mode Detection from GPS Traces** — classifies transport modes (walk, bike, car, bus, metro, train, tram) from raw GPS traces. Handles both single-modal and multi-modal (mode-switching) trips. Trained on the NetMob25 Paris GPS challenge dataset, applied to Copenhagen GPS tracking data.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate gps
pip install -e .
```

Python 3.12. Key libraries: pandas, xgboost, scikit-learn, ruptures, geopandas, pyproj, pyarrow, pyrosm, shapely.

## Repository Structure

```
modedetect/                     # Core Python package (pip install -e .)
├── config.py                   # ModeDetectConfig — all parameters
├── detector.py                 # ModeDetector (fit/predict/save/load)
├── postprocessing.py           # Endpoint constraints, BUS reclassification
├── preprocessing.py            # GPS cleaning, mode remap, gap handling
├── artifacts.py                # Save/load model bundle as .zip
├── validation.py               # Input validators
├── _geo.py                     # Haversine, bearing helpers
├── _types.py                   # Column name constants
└── features/
    ├── motion.py               # Speed, acceleration, jerk, bearing
    ├── statistics.py           # Trip/segment-level aggregation
    ├── percentiles.py          # Percentile maps + JS divergence
    ├── stops.py                # GTFS BallTree stop proximity
    ├── routes.py               # OSM BallTree route matching
    └── segmentation.py         # PELT change-point detection

predict_copenhagen.py           # Large-scale Copenhagen prediction pipeline
predict_google_timeline.py      # Google Timeline prediction pipeline
validate_tu_copenhagen.py       # Validation against TU Copenhagen Area 2024 survey
download_transitland_gtfs.py    # Download GTFS feeds from Transitland
experiments.md                  # Experiment log with all training runs
```

## `modedetect` Package API

```python
from modedetect import ModeDetector, ModeDetectConfig

# Train
model = ModeDetector(ModeDetectConfig(gtfs_dir=Path("gtfs/"), osm_routes_dir=Path("osm/")))
model.fit(gps_df, trips_df)
model.save("model.zip")

# Predict
model = ModeDetector.load("model.zip")
model.predict(gps_df, segment=True)   # per-segment predictions
model.predict_proba(gps_df, segment=True)  # class probabilities
```

Key design decisions:
- **GTFS and OSM are optional** — if not configured, those features are skipped.
- **fit() needs labels; predict() does not** — label-dependent steps (JS divergence, per-mode speed thresholds) run only during training and are stored in the model artifact.
- **Multi-modal**: enabled via `segment=True` in predict. PELT change-point detection segments trips, XGBoost classifies each segment.
- **Post-processing**: endpoint constraints (SUBWAY/TRAIN/TRAM must start/end near stations), BUS reclassification from CAR based on OSM/GTFS evidence.

## Running the Copenhagen Pipeline

```bash
# Predict (with checkpointing)
python predict_copenhagen.py \
    --data-dir /data/COLINE_data/copenhague/ \
    --model models/netmob25_modedetect.zip \
    --output-dir output_copenhagen/ \
    --gtfs-dir data_copenhagen/gtfs_historical \
    --osm-dir data_copenhagen/osm_routes \
    --year 2023 --month 3

# Validate against TU survey
python validate_tu_copenhagen.py \
    --input output_copenhagen/copenhagen_2023_03.parquet \
    --out-dir validation_tu \
    --gtfs-dir data_copenhagen/gtfs_historical
```

## Important Patterns

- **Data format**: Parquet throughout.
- **Spatial indexing**: `sklearn.neighbors.BallTree` with haversine metric for stop proximity and route matching.
- **Checkpointing**: `predict_copenhagen.py` saves ckpt1 (after infostop) and ckpt2 (after cleaning). Auto-resumes from the latest available checkpoint.
- **Extended GTFS route types**: Automatically normalizes extended types (e.g. 401→metro, 100-199→rail) to basic GTFS types (0-3).
