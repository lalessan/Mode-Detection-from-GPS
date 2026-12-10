"""TU Copenhagen Area 2024 reference values (from the old validate_tu_copenhagen.py, git tag pre-cleanup).

Reference: Christiansen & Anderson (2025), "The Danish National Travel Survey
Annual Statistical Report: Copenhagen Area 2024", DTU. DOI: 10.11581/dtu:00000034

Values marked *approximate* or *derived* are not printed in the report as such:
the day-of-week and hourly shares were read off its figures, and the per-mode
durations and speeds were derived from its tables and typical Copenhagen speeds.
Use them as a visual guide, not as a test.
"""

from __future__ import annotations

import numpy as np

# TU modes. COLLECTIVE is train + bus + metro + combinations ("kollektiv").
TU_MODES = ["WALKING", "BIKE", "CAR", "COLLECTIVE"]
TU_MODE_LABELS = {"WALKING": "Walking", "BIKE": "Bike", "CAR": "Car", "COLLECTIVE": "Public transport"}

# Predicted mode -> TU mode
TO_TU_MODE = {
    "WALKING": "WALKING",
    "BIKE": "BIKE",
    "CAR": "CAR",
    "BUS": "COLLECTIVE", "SUBWAY": "COLLECTIVE", "TRAIN": "COLLECTIVE", "TRAMWAY": "COLLECTIVE",
}

# Table 4: modal split, journeys by main mode
MODAL_SPLIT = {"WALKING": 0.247, "BIKE": 0.249, "CAR": 0.359, "COLLECTIVE": 0.145}

# Table 11a: journey length by mode (share of each mode's journeys per bin)
DIST_BINS = ["<2 km", "2–3.9 km", "4–9.9 km", "10–19 km", "20–49 km", "≥50 km"]
DIST_EDGES = np.array([0, 2, 4, 10, 20, 50, np.inf])   # km
DIST_BY_MODE = {
    "WALKING":    [0.52, 0.26, 0.20, 0.02, 0.00, 0.00],
    "BIKE":       [0.10, 0.19, 0.41, 0.25, 0.06, 0.00],
    "CAR":        [0.03, 0.07, 0.18, 0.24, 0.27, 0.21],
    "COLLECTIVE": [0.00, 0.02, 0.13, 0.28, 0.42, 0.15],
}
# All journeys: Table 11a weighted by the modal split (renormalised: the rows are rounded)
DIST_OVERALL = sum(MODAL_SPLIT[m] * np.array(DIST_BY_MODE[m]) for m in TU_MODES)
DIST_OVERALL = DIST_OVERALL / DIST_OVERALL.sum()

# Table 2: average journey (excl. commercial transport)
AVG_TRIP_LENGTH_KM = 9.6
AVG_TRIP_DURATION_MIN = 23.0

# Table 3: average distance per person per day by mode (km, excl. commercial transport)
AVG_KM_PER_DAY = {"WALKING": 1.3, "BIKE": 2.7, "CAR": 17.5, "TRAIN": 4.7, "BUS": 1.0}

# Approximate: share of the week's journeys by day (0 = Monday)
DOW_SHARE = np.array([0.155, 0.160, 0.160, 0.155, 0.150, 0.120, 0.100])

# Approximate: departures by hour of day (local time); peaks 7-9 and 15-17
HOURLY_SHARE = np.array([
    0.005, 0.003, 0.002, 0.002, 0.003, 0.010,   # 0-5
    0.035, 0.070, 0.075, 0.055, 0.045, 0.050,   # 6-11
    0.055, 0.055, 0.060, 0.080, 0.075, 0.055,   # 12-17
    0.045, 0.040, 0.035, 0.030, 0.020, 0.010,   # 18-23
])
HOURLY_SHARE = HOURLY_SHARE / HOURLY_SHARE.sum()

# Derived: typical journey duration by mode (min), from Table 3, the modal split
# (about 2.9 journeys per person per day) and typical Copenhagen speeds
DURATION_BY_MODE = {"WALKING": 18, "BIKE": 15, "CAR": 22, "BUS": 30, "SUBWAY": 25, "TRAIN": 40}

# Derived: expected median speed by mode (km/h), from TU and the literature
SPEED_BY_MODE = {"WALKING": 5, "BIKE": 16, "BUS": 25, "CAR": 40, "SUBWAY": 35, "TRAIN": 55}
