# Transport Mode Detection from GPS Traces

Classifies transport modes (walk, bike, car, bus, metro, train, tram) from raw GPS traces. Handles both single-modal and multi-modal (mode-switching) trips using PELT change-point segmentation and XGBoost classification.

Built on the [NetMob25 data challenge dataset](https://arxiv.org/abs/2506.05903). For route matching we use [OpenStreetMap](https://openstreetmap.org/copyright) data, and for stop proximity features we use GTFS transit feeds.

## Installation

```bash
conda env create -f environment.yml
conda activate gps
pip install -e .
```

## Quick Start

```python
from modedetect import ModeDetector, ModeDetectConfig

# Train on labelled GPS data
model = ModeDetector(ModeDetectConfig(
    gtfs_dir=Path("gtfs/"),
    osm_routes_dir=Path("osm_routes/"),
))
model.fit(gps_df, trips_df)
model.save("model.zip")

# Predict on new GPS data
model = ModeDetector.load("model.zip")
predictions = model.predict(gps_df, segment=True)
```

## Pipeline Scripts

| Script | Purpose |
|--------|---------|
| `predict_copenhagen.py` | Large-scale prediction on Copenhagen GPS tracking data |
| `google_timeline/` | Validation of the NetMob25 models against Google Timeline activity labels (Copenhagen) |
| `predict_google_timeline.py` | Older Google Timeline pipeline (superseded by `google_timeline/`) |
| `validate_tu_copenhagen.py` | Validation against TU Copenhagen Area 2024 travel survey |
| `download_transitland_gtfs.py` | Download GTFS feeds from Transitland API |

## Features

The model uses four feature groups:

1. **Motion features** — speed, acceleration, jerk, bearing change (percentile distributions)
2. **Stop proximity** — distance/duration near GTFS transit stops (bus, metro, rail, tram)
3. **Route matching** — % of GPS points near OSM transit/cycling/walking routes
4. **Endpoint distance** — distance from trip start/end to nearest metro/rail/tram station

## Data Requirements

- **GPS data**: DataFrame with columns `latitude`, `longitude`, `timestamp`, `trip_key`
- **GTFS** (optional): Directory with GTFS `.zip` files for stop proximity features
- **OSM routes** (optional): Directory with pre-extracted route `.parquet` files for route matching

## References

- NetMob25 dataset: [arXiv:2506.05903](https://arxiv.org/abs/2506.05903)
- TU Copenhagen Area 2024: Christiansen & Anderson (2025), DTU. DOI: [10.11581/dtu:00000034](https://doi.org/10.11581/dtu:00000034)
