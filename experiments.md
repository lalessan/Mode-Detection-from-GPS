# Experiment Log

## Baseline (original student pipeline, 250m uniform stop radius)

| Metric | Value |
|--------|-------|
| ALL excl walk Jaccard | 0.7683 |
| ALL excl walk exact match | 70.7% |
| OOF macro F1 | 0.7775 |
| CAR→CAR (Level 4) | 69.9% |
| BUS→BUS (Level 4) | 71.2% |
| SUBWAY→SUBWAY (Level 4) | — |
| SUBWAY OOF F1 | 0.66 |

Source: validate_pipeline.py Level 3 + Level 4 output from original code.

---

## Experiment 1: Reduce stop radius 1000m → 50m (uniform)

**Change**: `stop_search_radius_m` from 1000 → 50 in validate_pipeline.py config.

**Result**: Ran, but SUBWAY features collapsed. DURATION_BUS BUS/CAR ratio improved (1.5x → 4.7x at 30m), but METRO features degraded because underground GPS noise means metro stops need wider radius.

**Verdict**: Partial improvement. Need per-mode radii.

---

## Experiment 5: Post-processing (CAR→BUS reclassification)

**Change**: postprocessing.py with 3 rules: CAR→BUS based on bus evidence, sandwich repair, segment merging.

**Result**: Rule 1 reclassified 28,683 segments CAR→BUS — far too aggressive. CAR→CAR dropped to 21.5%.

**Verdict**: FAILED. Disabled (`postprocess_enabled=False`).

---

## Run 2026-11-21a: Segment-level training + per-mode radii + bus seq (all combined)

**Changes**: Segment-level training with walking relabeling, per-mode stop radii, bus seq features.

**Result**: Everything worse. Macro F1 0.78→0.62. SUBWAY F1 0.66→0.23. 97.5% of single-modal trips falsely segmented.

**Verdict**: FAILED. Segment-level training is too noisy. Reverted.

---

## Run 2026-11-21b: Trip-level training + per-mode radii + bus seq

**Changes** (kept from previous):
- Per-mode stop radii (50m bus/tram/rail, 250m metro)
- Bus route sequence features (`BUS_SEQ_STOPS`, `BUS_SEQ_ROUTES`) at 30m
- Post-processing disabled

**Training**: Trip-level (original approach), 50,378 trips, 61 features, 5-fold CV.

**Level 3 (OOF):**

| Mode | Baseline F1 | This run F1 | Delta |
|------|-------------|-------------|-------|
| BIKE | 0.8199 | 0.8005 | -0.0193 |
| BUS | 0.6636 | **0.6841** | **+0.0205** |
| CAR | 0.9363 | 0.9320 | -0.0043 |
| SUBWAY | 0.6574 | 0.3670 | **-0.2904** |
| TRAIN | 0.8111 | **0.8252** | **+0.0141** |
| TRAMWAY | 0.6740 | **0.7464** | **+0.0724** |
| WALKING | 0.8799 | 0.8698 | -0.0101 |
| **MACRO** | **0.7775** | **0.7464** | **-0.0310** |

**Level 4 (multi-modal, the key metric):**

| Metric | Baseline | This run | Delta |
|--------|----------|----------|-------|
| ALL excl walk Jaccard | 0.7683 | **0.7740** | **+0.0057** |
| ALL excl walk exact | 70.7% | **71.2%** | **+0.5%** |
| SM excl walk exact | — | 74.3% | — |
| CAR→CAR | 69.9% | **83.2%** | **+13.3%** |
| BUS→BUS | 71.2% | 23.1% | -48.1% |
| TRAIN→TRAIN | — | 33.9% | — |
| SUBWAY→SUBWAY | — | 39.3% | — |
| TRAMWAY→TRAMWAY | — | 37.4% | — |

**Feature importance (top 5):** MIN_DIST_RAIL (113), tram_match_pct (67), DURATION_TRAM (57), SPEED_STD (40), SPEED_AVG (33). BUS_SEQ_STOPS ranked #16 (8.2).

**Key observations:**
- **Above baseline on ALL excl walk** (Jaccard 0.7740 > 0.7683). First time.
- CAR→CAR massively improved (83.2% vs 69.9%).
- BUS, TRAIN, TRAMWAY OOF F1 improved.
- **SUBWAY OOF F1 collapsed** (0.66→0.37). SUBWAY→WALKING confusion 38.1%. Per-mode 250m not enough.
- BUS→BUS Level 4 exact dropped (71.2%→23.1%) — BUS trips predicted as BUS+CAR (22.7%).

**Verdict**: Net positive on the main metric. SUBWAY is the main problem remaining.

---

## Radius test 2026-11-21: Optimal per-mode stop radii (test_stop_radii.py)

Tested radii 50, 100, 250, 500, 750, 1000m on 10% sample. Measured discriminability ratio (how well each feature separates its target mode from others).

| Stop type | Best radius | Avg ratio | Key insight |
|-----------|-------------|-----------|-------------|
| BUS (bus) | **250m** | 2.25 | MIN_DIST best at 250m (3.17), DURATION best at 50m (2.07) |
| SUBWAY (metro) | **750m** | 1.91 | MIN_DIST best at 750m (1.26), DURATION best at 100m (2.65). Flat 500-1000m. |
| TRAIN (rail) | **50m** | 24.96 | DURATION dominates (46.26 at 50m), MIN_DIST best at 1000m (7.36) |
| TRAMWAY (tram) | **50m** | 15.43 | DURATION dominates (26.71 at 50m), MIN_DIST best at 1000m (10.27) |

**Previous config**: bus=50m, metro=250m, rail=50m, tram=50m
**New config**: bus=250m, metro=750m, rail=50m, tram=50m

SUBWAY's poor discrimination (best ratio only 1.91) explains why it's hard to classify — metro stops just aren't very discriminative even at optimal radius.

---

## Run 2026-11-21c: Empirically optimized radii (bus=250m, metro=750m)

**Changes vs 21b**: bus 50m→250m, metro 250m→750m. Rail and tram stay at 50m.

**Level 3 OOF:**

| Mode | Baseline | Run 21b | This run (21c) | Delta vs 21b |
|------|----------|---------|----------------|--------------|
| BIKE | 0.8199 | 0.8005 | 0.8051 | +0.0046 |
| BUS | 0.6636 | 0.6841 | 0.6865 | +0.0024 |
| CAR | 0.9363 | 0.9320 | 0.9326 | +0.0006 |
| SUBWAY | 0.6574 | 0.3670 | 0.3756 | +0.0086 |
| TRAIN | 0.8111 | 0.8252 | 0.8262 | +0.0010 |
| TRAMWAY | 0.6740 | 0.7464 | 0.7437 | -0.0027 |
| WALKING | 0.8799 | 0.8698 | 0.8706 | +0.0008 |
| **MACRO** | **0.7775** | **0.7464** | **0.7486** | **+0.0022** |

**Level 4:**

| Metric | Baseline | Run 21b | This run (21c) | Delta vs 21b |
|--------|----------|---------|----------------|--------------|
| ALL excl walk Jaccard | 0.7683 | **0.7740** | 0.7716 | -0.0024 |
| ALL excl walk exact | 70.7% | **71.2%** | 70.9% | -0.3% |
| SUBWAY→SUBWAY | — | 39.3% | **46.0%** | +6.7% |
| CAR→CAR | 69.9% | 83.2% | **83.8%** | +0.6% |

**Feature importance:** STOPS_CLOSEST_METRO_P95 ranked #9 (18.9) — up from METRO_P70 at #10 (16.6). BUS_SEQ_STOPS up to #12 (11.2) from #16 (8.2).

**Verdict:** Marginal. OOF macro F1 slightly better (+0.002), SUBWAY improved (+6.7% Level 4), but overall Jaccard slightly worse (-0.002). Wider bus radius may add noise. The two runs are essentially equivalent — SUBWAY is fundamentally hard (best discriminability ratio only 1.91).

**Current best remains Run 21b** (Jaccard 0.7740, exact 71.2%).

---

## Run 2026-11-22a: Max-range filter + metro endpoint features

**Changes vs 21c (current best = 21b):**
1. **Stationary trip filter**: Replace displacement+distance filter with MAX_RANGE_M < 150m (non-walking only). Max range = furthest GPS point from trip centroid. From error analysis: catches 75.6% of CAR→WALKING errors, loses only 1.9% correct CAR. GPS drift inflates total distance but not max range.
2. **Metro endpoint features**: `METRO_DIST_START_M`, `METRO_DIST_END_M` — distance from first/last GPS point to nearest metro station. From error analysis: correct SUBWAY median 195m/139m, true WALKING median 1151m/1160m. SUBWAY→WALKING errors also near metro (205m/157m) — the model just doesn't have this signal yet.

**Hypothesis:**
- CAR→WALKING errors (n=1188, 5.2% of CAR) should drop substantially — these are mostly parked cars with GPS drift.
- SUBWAY→WALKING errors (n=750, 38.3% of SUBWAY) should improve — metro endpoint distance is highly discriminative (6x difference in medians).
- OOF macro F1 should improve from 0.7486 baseline.

**Result:**

Filter dropped 2,128 stationary trips (52,366 → 50,238 GPS trips, 48,388 after mode drop).

Level 3 OOF (48,388 trips, 63 features):

| Mode | Baseline | Run 21b | This run | Delta vs 21b |
|------|----------|---------|----------|--------------|
| BIKE | 0.8199 | 0.8005 | **0.8432** | +0.0427 |
| BUS | 0.6636 | 0.6841 | **0.7026** | +0.0185 |
| CAR | 0.9363 | 0.9320 | **0.9565** | +0.0245 |
| SUBWAY | 0.6574 | 0.3670 | 0.3990 | +0.0320 |
| TRAIN | 0.8111 | 0.8252 | **0.8522** | +0.0270 |
| TRAMWAY | 0.6740 | 0.7464 | 0.7562 | +0.0098 |
| WALKING | 0.8799 | 0.8698 | **0.9232** | +0.0534 |
| **MACRO** | **0.7775** | **0.7464** | **0.7761** | **+0.0297** |

Level 4 (multi-modal):

| Metric | Baseline | Run 21b | This run | Delta vs 21b |
|--------|----------|---------|----------|--------------|
| ALL excl walk Jaccard | 0.7683 | 0.7740 | **0.8227** | **+0.0487** |
| ALL excl walk exact | 70.7% | 71.2% | **76.7%** | **+5.5%** |
| SM excl walk exact | — | 74.3% | **80.1%** | **+5.8%** |
| CAR→CAR | 69.9% | 83.2% | **87.9%** | **+4.7%** |
| BUS→BUS | 71.2% | 23.1% | 27.1% | +4.0% |
| SUBWAY→SUBWAY | — | 39.3% | 35.6% | -3.7% |
| TRAIN→TRAIN | — | 33.9% | 29.7% | -4.2% |
| TRAMWAY→TRAMWAY | — | 37.4% | 31.7% | -5.7% |

Feature importance: METRO_DIST_END_M #13 (10.9), METRO_DIST_START_M #17 (6.4).

**Key observations:**
- **Massive Level 4 improvement**: ALL excl walk Jaccard 0.7740 → 0.8227 (+0.049), exact 71.2% → 76.7% (+5.5%). Best result by far.
- **CAR→CAR at 87.9%** — up from 83.2%. Max-range filter removed noisy stationary trips from training.
- **Every mode improved at OOF level** vs Run 21b. Macro F1 recovered to near-baseline (0.7761 vs 0.7775).
- **SUBWAY still weak**: OOF F1 only 0.40, Level 4 exact 35.6% (down from 39.3%). Metro endpoint features ranked #13/#17 — model uses them but SUBWAY→WALKING confusion persists (37% at Level 4).
- **Caveat**: Part of the OOF improvement is from removing 2,128 hard-to-classify trips from evaluation, not purely from better classification.

**Verdict**: New best on the main metric.

---

## Run 2026-12-03a: Add SNCF Transilien/RER GTFS feed

**Change**: Downloaded the `sncf_transilien_rer.zip` GTFS feed ([f-u0-sncf~transilien~rer](https://www.transit.land/feeds/f-u0-sncf~transilien~rer)) and added it to `GTFS_DIR` alongside the existing `gtfs_idfm.zip` (metro/bus/tram). This is the suburban rail feed (RER + Transilien) that the student used as a second GTFS source (`str`) but was entirely missing from our setup.

**Motivation**: SUBWAY F1 collapsed from 0.66 (baseline) to 0.37–0.40 after switching to per-mode radii. Root cause identified: the student used two GTFS feeds (pmbt + str), but we only had pmbt. The `str` feed contains RER and Transilien station stops — critical for rail/subway discrimination. Stop feature correlations with student's pre-computed features were worst for RAIL (0.76–0.77), consistent with missing rail stops.

**No code changes** — just added one GTFS zip to the existing directory. Deleted stop/route feature caches and retrained.

**Level 3 OOF (49,124 trips, 70 features):**

| Mode | Run 22a (no str) | This run (with str) | Delta | Student |
|------|-----------------|--------------------:|------:|--------:|
| BIKE | 0.8432 | 0.8469 | +0.0037 | — |
| BUS | 0.7026 | **0.7323** | **+0.0297** | — |
| CAR | 0.9565 | **0.9616** | **+0.0051** | — |
| SUBWAY | 0.3990 | **0.7057** | **+0.3067** | 0.581 |
| TRAIN | 0.8522 | **0.8746** | **+0.0224** | — |
| TRAMWAY | 0.7562 | **0.8045** | **+0.0483** | — |
| WALKING | 0.9232 | **0.9277** | **+0.0045** | — |
| **MACRO** | **0.7761** | **0.8362** | **+0.0601** | — |

**Confusion matrix highlights:**
- SUBWAY→WALKING: 37% → **21.7%** (halved)
- SUBWAY recall: 40% → **69.5%**
- SUBWAY confidence gap: -0.002 → **+0.191** (model now confident when correct)

**Level 4 (multi-modal, 50,888 trips):**

| Metric | Run 22a | This run | Delta |
|--------|---------|----------|-------|
| ALL excl walk Jaccard | 0.8227 | **0.8358** | **+0.0131** |
| ALL excl walk exact | 76.7% | **79.1%** | **+2.4%** |
| SM excl walk exact | 80.1% | — | — |
| CAR→CAR | 87.9% | **86.7%** | -1.2% |
| BUS→BUS | 27.1% | **27.6%** | +0.5% |
| SUBWAY→SUBWAY | 35.6% | **63.0%** | **+27.4%** |
| TRAIN→TRAIN | 29.7% | **32.2%** | +2.5% |
| TRAMWAY→TRAMWAY | 31.7% | **48.9%** | **+17.2%** |

**Key observations:**
- **SUBWAY F1 jumped 0.40 → 0.71** — now beats the student's 0.58. The missing RER/Transilien stops were the root cause.
- **Every single mode improved** at OOF level. Macro F1 0.78 → 0.84.
- **SUBWAY Level 4 exact nearly doubled** (35.6% → 63.0%).
- **TRAMWAY also improved substantially** (+17.2% Level 4 exact) — the str feed likely added tram-rail interchange stations.
- **CAR→CAR slightly down** (-1.2%) — more stops in the BallTree means slightly more false proximity hits, but net effect is overwhelmingly positive.
- Stop count changed from 54,848 to 53,208 (deduplication after adding str feed).

**Verdict**: Adding the missing GTFS feed was the single most impactful change. SUBWAY is no longer the weak point.

---

## Run 2026-12-05a: OSM cycling/walking route matching features

**Changes vs 2026-12-03a:**
1. **Added cycling/walking OSM route matching** — same BallTree approach as transit routes. Uses `pyrosm.get_network("cycling"/"walking")` then filters to dedicated infrastructure only:
   - Cycling: `highway=cycleway` OR `bicycle=designated` (568K → 27K ways)
   - Walking: `highway in (footway, pedestrian, steps, path)` (860K → 415K ways)
2. **New features**: `cycling_match_pct`, `walking_match_pct` (% of GPS points within 20m of infrastructure)
3. **Route signals for PELT**: cycling/walking added as segmentation input channels (8 channels total, up from 6)

**Diagnostic (diagnose_routes.py, 100 trips per mode):**

| True mode | cycling_match_pct (median) | walking_match_pct (median) |
|-----------|---------------------------|----------------------------|
| BIKE | 0.054 | 0.086 |
| WALKING | 0.000 | 0.141 |
| BUS | 0.069 | 0.101 |
| SUBWAY | 0.082 | 0.172 |
| TRAMWAY | 0.072 | 0.123 |

cycling_match_pct does not discriminate BIKE from other modes — cyclists use all roads, not just cycleways. walking_match_pct is slightly higher for WALKING but SUBWAY scores nearly as high (walking to/from stations). OSM networks are fragmented (many short disconnected segments), further reducing match rates.

**Level 3 OOF (49,124 trips, 72 features):**

| Mode | Run 03a (no cycling/walking) | This run | Delta |
|------|------------------------------|----------|-------|
| BIKE | 0.8469 | 0.8475 | +0.0006 |
| BUS | 0.7323 | 0.7436 | +0.0113 |
| CAR | 0.9616 | 0.9624 | +0.0008 |
| SUBWAY | 0.7057 | 0.7083 | +0.0026 |
| TRAIN | 0.8746 | 0.8733 | −0.0013 |
| TRAMWAY | 0.8045 | 0.8055 | +0.0010 |
| WALKING | 0.9277 | 0.9277 | +0.0000 |
| **MACRO** | **0.8362** | **0.8383** | **+0.0021** |

**Feature importance:** cycling_match_pct #41 (3.1), walking_match_pct #67 (2.0) — near bottom.

**Level 4 (multi-modal):** Identical to Run 03a (ALL excl walk exact 77.9%, Jaccard 0.8256).

**Verdict**: **CURRENT BEST** (marginal). Features add negligible signal in Paris due to dense/fragmented OSM infrastructure. Kept in model for potential benefit in other cities with sparser, better-mapped cycling networks.

---

## Confidence analysis (Run 22a)

Added prediction confidence (max predicted probability) to both trip-level OOF and segment-level multi-modal predictions.

**Trip-level OOF (Level 3, 48,388 trips):**

| Threshold | Kept | Coverage | Accuracy | Macro F1 |
|-----------|------|----------|----------|----------|
| 0.00 | 48,388 | 100% | 89.8% | 0.7761 |
| 0.50 | 47,402 | 98.0% | 90.7% | 0.7893 |
| 0.70 | 43,400 | 89.7% | 93.3% | 0.8217 |
| 0.80 | 40,578 | 83.9% | 94.7% | 0.8443 |
| 0.90 | 35,784 | 74.0% | 96.2% | 0.8695 |
| 0.95 | 30,837 | 63.7% | 97.3% | 0.8871 |

Per-mode confidence gap (median correct - median incorrect): WALKING +0.333, BIKE +0.253, CAR +0.195, TRAMWAY +0.182, BUS +0.145, TRAIN +0.136, **SUBWAY -0.002** (model equally confident whether right or wrong).

**Segment-level multi-modal (Level 4, 50,095 trips, min-confidence = lowest segment confidence):**

| Threshold | Kept | Coverage | Jaccard nw | Exact nw |
|-----------|------|----------|------------|----------|
| 0.00 | 50,095 | 100% | 0.8197 | 76.7% |
| 0.50 | 46,553 | 92.9% | 0.8435 | 80.2% |
| 0.70 | 37,297 | 74.5% | 0.9032 | 88.5% |
| 0.80 | 32,906 | 65.7% | 0.9254 | 91.5% |
| 0.90 | 26,739 | 53.4% | 0.9510 | 94.6% |
| 0.95 | 21,164 | 42.2% | 0.9668 | 96.5% |

**Key finding**: Confidence filtering is highly effective. At 0.70 min-confidence, 74.5% of trips are kept with Jaccard excl walking 0.90 (vs 0.82 unfiltered) and exact match 88.5% (vs 76.7%). SUBWAY is the only mode where confidence does not discriminate correct from incorrect predictions.

---

---
---

# Google Timeline Validation (Copenhagen)

Validation of the Paris-trained model (Run 22a) on personal Google Timeline data (~1.2M records, 2014–2020, Copenhagen). Tests real-world transferability: different city, different data source, no ground truth labels — only Google's activity recognition for comparison.

---

## Setup

### Pipeline

1. Parse raw GPS from Google Timeline JSON (320K records in Copenhagen bbox)
2. **infostop** stop detection (r1=30m, min_staying_time=300s) → 677 stops, 1500 trips
3. Filters aligned with training: min_points=10, min_duration=180s, gap=300s, max_range=150m (dropped 152 stationary trips)
4. **Trip quality filter**: max_jump=2km, max_speed=500km/h, jump-back detection, sparse sampling (median interval >120s). Removed 287/1500 trips (kept 1213)
5. `model.predict_proba(gps, segment=True)` → segments with iterative speed filter
6. Per-segment Google label assignment via `segmented_gps()` (direct GPS→segment mapping)

### Evaluation methodology

- **Flexible matching**: IN_VEHICLE accepts CAR or BUS; IN_RAIL_VEHICLE accepts TRAIN, SUBWAY, TRAMWAY
- **Excluded from eval**: IN_TWO_WHEELER_VEHICLE, RUNNING
- **Verifiable only**: excludes trips where we predict SUBWAY/TRAIN/TRAMWAY (Google has no rail labels)

### Infostop vs Google STILL validation

| Metric | Value |
|--------|-------|
| Precision | 67.2% (of infostop stops, 67% are Google STILL) |
| Recall | 91.3% (of Google STILL, 91% are infostop stops) |
| F1 | 0.774 |

False positives mostly TILTING(13.5K) and UNKNOWN(6.1K) — ambiguous activities, not real movement. High recall means infostop catches nearly all stationary periods.

### Google label limitations

Google only provides 3 transport modes: WALKING (72%), BIKE (17%), CAR (11%). No public transport labels (SUBWAY, TRAIN, BUS). Google confidence is high: median 95, 69% above 90.

---

## GT-Run 1–3: Initial experiments (old model, before quality filter)

These runs used the original model (47 features, no endpoint constraints) and no trip quality filter.

| Run | Features | Overall | Verifiable | SUBWAY pred. | Notes |
|-----|----------|---------|------------|-------------|-------|
| GT-1 | Motion only | 36.3% | 64.2% | 409 | Baseline |
| GT-2 | OSM routes only | 31.8% | 60.5% | 450 | OSM hurt — dense transit in Copenhagen |
| GT-3 | Full (GTFS+OSM) | 36.0% | 52.9% | 160 | GTFS fixed SUBWAY, OSM added noise |

---

## GT-Run 4: Quality filter + old model (full features)

Added trip quality filter (max_jump=2km, max_speed=500km/h, jump-back, sparse). 1500 → 1213 trips.

| Metric | Value |
|--------|-------|
| Overall agreement | 42.6% |
| Verifiable only | 56.7% |
| Verifiable + conf ≥ 0.7 | 62.1% |
| SUBWAY predictions | 145 |
| TRAIN predictions | 154 |

Quality filter removed the worst GPS noise but didn't improve verifiable agreement much — the main bottleneck is SUBWAY/TRAIN over-prediction.

---

## GT-Run 5: Retrained model with endpoint features (full features)

Retrained on Paris with new features:
- `{METRO,TRAIN,TRAM}_DIST_START_M`, `_DIST_END_M`, `_DIST_EP_MAX_M`
- EP_MAX = max(start, end) distance — both endpoints must be near a station
- 70 features total (up from 63)

Training impact: `METRO_DIST_EP_MAX_M` → rank #11 importance (gain 15.7). SUBWAY OOF F1 dropped 0.66→0.41 (model more conservative). All other modes improved.

| Metric | GT-Run 4 (old) | GT-Run 5 (new) |
|--------|----------------|----------------|
| Overall agreement | 42.6% | **44.9%** |
| Verifiable only | 56.7% | **59.2%** |
| Verifiable + conf ≥ 0.7 | 62.1% | **64.8%** |
| Verifiable + conf ≥ 0.8 | 60.9% | **69.5%** |
| SUBWAY predictions | 145 | **82** (−43%) |
| TRAIN predictions | 154 | 206 (+34%) |
| IN_VEHICLE match (verif.) | 56.9% | **60.6%** |
| ON_FOOT match (verif.) | 59.3% | **61.8%** |
| ON_BICYCLE match (verif.) | 46.4% | **47.7%** |

---

## GT-Run 6: Station endpoint constraint (post-processing Rule 0)

Added hard post-processing constraint: SUBWAY/TRAIN/TRAMWAY predictions are rejected when endpoints are too far from stations. Applied at the probability level — zeroes out the constrained class and renormalizes, so `idxmax()` picks the next-best mode.

Thresholds: SUBWAY 500m, TRAIN 1000m, TRAMWAY 300m (from nearest station to both start and end points via `{MODE}_DIST_EP_MAX_M`).

Affected 2903 segment×mode combinations (many segments constrained for multiple modes).

| Metric | GT-Run 5 | GT-Run 6 | Delta |
|--------|----------|----------|-------|
| Overall agreement | 44.9% | **47.5%** | **+2.6pp** |
| Verifiable only | 59.2% | 54.8% | −4.4pp |
| Verifiable coverage | 893 (76%) | **1021 (87%)** | **+11pp** |
| Verifiable + conf ≥ 0.7 | 64.8% | 57.0% | −7.8pp |
| Verifiable + conf ≥ 0.8 | 69.5% | 56.5% | −13.0pp |
| SUBWAY predictions | 82 | **53** (−35%) |  |
| TRAIN predictions | 206 | **110** (−47%) |  |
| BUS predictions | 20 | **38** (+90%) |  |
| CAR predictions | 261 | **356** (+36%) |  |
| IN_VEHICLE match | 42.1% | **64.2%** | **+22pp** |
| ON_FOOT match | 47.7% | 48.6% | +0.9pp |
| ON_BICYCLE match | 34.9% | 35.4% | +0.5pp |

**Key observations:**
- **IN_VEHICLE matching jumped 42→64%**: Many false TRAIN predictions correctly reassigned to CAR.
- **SUBWAY cut by 35%, TRAIN by 47%**: Endpoint constraint is effective at removing physically impossible predictions.
- **BUS doubled (20→38)**: Ex-SUBWAY/TRAIN segments now assigned to BUS where bus features support it.
- **Verifiable agreement dropped (59.2→54.8%)**: More trips are now verifiable (1021 vs 893), but the new CAR predictions include many wrong ones (ON_BICYCLE→CAR, ON_FOOT→CAR).
- **High-confidence verifiable dropped sharply (69.5→56.5%)**: Renormalized confidences after zeroing rail modes are inflated — a segment may show 0.95 for CAR just because TRAIN was zeroed, not because it's truly confident.

**Verdict:** Overall agreement improved (+2.6pp), and the constraint makes physically sensible predictions. But confidence scores are no longer well-calibrated after renormalization — high-confidence filtering is less effective. The ON_BICYCLE→CAR confusion (72/212 trips) is now the biggest problem for verifiable trips.

---

## GT-Run 7: New model with SNCF Transilien/RER feed + metro 750m radius

**Model change**: Retrained on Paris with str GTFS feed (RER/Transilien) added + metro stop radius 250m→750m. This is the model from Run 2026-12-03a (macro F1 0.84, SUBWAY F1 0.71). No post-processing Rule 0.

| Metric | GT-Run 5 (old, no Rule 0) | GT-Run 6 (old + Rule 0) | GT-Run 7 (new model) |
|--------|--------------------------|------------------------|---------------------|
| Overall agreement | 44.9% | 47.5% | **47.2%** |
| Verifiable only | **59.2%** | 54.8% | 52.3% |
| Verifiable coverage | 893 (76%) | 1021 (87%) | **1061 (90%)** |
| SUBWAY predictions | 82 | 53 | 77 |
| TRAIN predictions | 206 | 110 | **45** (−78%) |
| BUS predictions | 20 | 38 | 13 |
| IN_VEHICLE match | 60.6% | 64.2% | **69.5%** |
| ON_FOOT match | 61.8% | 48.6% | 51.1% |
| ON_BICYCLE match | 47.7% | 35.4% | 20.8% |

**Key observations:**
- **TRAIN predictions collapsed 206→45** (−78%): The str feed taught the model what real rail looks like, drastically reducing false TRAIN in Copenhagen. Biggest single improvement.
- **IN_VEHICLE match at 69.5%**: Best across all runs. More car trips correctly identified.
- **Verifiable coverage highest at 90%**: Fewer unverifiable TRAIN/SUBWAY predictions.
- **ON_BICYCLE match degraded to 20.8%**: 93/212 bike trips predicted as CAR (44%). The model's improved CAR detection (trained on Paris) over-classifies Copenhagen cycling. This is the dominant error source.
- **ON_FOOT→CAR**: 288/870 (33%) walking trips predicted as CAR. Same Paris→Copenhagen transfer issue.
- **No post-processing Rule 0** in this run — the model itself is more conservative about rail predictions without needing hard constraints.

**Verdict:** Mixed. TRAIN over-prediction solved, IN_VEHICLE match best ever. But ON_BICYCLE matching much worse — the Paris→Copenhagen cycling gap is now the main bottleneck, not rail classification.

---

## GT-Run 8: GPS spike fix (detour-based coordinate interpolation)

**Change**: Added `fix_gps_spikes()` pre-processing step after infostop, before quality filter. Detects spikes using detour metric: point B is a spike if `dist(A,B) + dist(B,C) > 3 × dist(A,C)` and detour > 50m. Instead of removing points (which creates time gaps that break the quality filter), replaces spike coordinates with time-weighted interpolation of neighbors.

**Motivation**: ON_FOOT→CAR and ON_BICYCLE→CAR misclassifications driven by GPS spikes inflating SPEED_MAX. Example: trip_3500 is a 20min walk (avg 3.8 km/h) but SPEED_MAX=34.6 km/h from one displaced point → model predicts CAR (0.96). Previous attempts to remove spike points all failed (destroyed trips or created new speed artifacts).

**Previous spike detection (speed-ratio method)**: Required both speed_in AND speed_out > 5× local median. Only caught extreme spikes (20,000+ km/h from sub-second timestamps) — these were all in trips removed by quality filter anyway. Missed moderate walking spikes (30–40 km/h) where displacement is asymmetric.

**Result** (same model as GT-Run 7):

- 2058 points interpolated in 791/1500 trips (4.5%)
- Quality filter: 159 removed (vs 156 before — similar)
- Model speed filter: 72 points removed (vs 155 before — spike fix handles most)

| Metric | GT-Run 7 (no spike fix) | GT-Run 8 (spike fix) | Delta |
|--------|------------------------|---------------------|-------|
| Overall agreement | 45.8% | **48.4%** | **+2.6pp** |
| Verifiable only | 51.4% | **54.7%** | **+3.3pp** |
| Both confident (≥0.7/≥70) | 50.5% | **54.6%** | **+4.1pp** |
| ON_FOOT match | 46.3% | **48.7%** | **+2.4pp** |
| ON_BICYCLE match | 36.2% | **40.7%** | **+4.5pp** |
| IN_VEHICLE match | 63.5% | **63.8%** | +0.3pp |
| ON_FOOT→CAR | 279 | **231** | **−48 trips** |
| ON_BICYCLE→CAR | 98 | **83** | **−15 trips** |
| CAR predictions | 446 | **381** | −65 (less over-prediction) |
| WALKING predictions | 443 | **464** | +21 |
| BIKE predictions | 88 | **99** | +11 |

**Key observations:**
- **CAR over-prediction dropped by 65 trips** — directly attributable to spike fix reducing inflated speed features.
- **ON_BICYCLE improved most** (+4.5pp): bike trips had the same GPS displacement problem as walking.
- **Model speed filter halved** (155→72 removals): spike fix pre-handles what the model's iterative filter used to catch.
- **No trips lost**: Interpolation preserves point count and timestamps, unlike removal approaches.

**Verdict:** Clear improvement across all metrics. Detour-based spike detection is effective where speed-ratio detection failed. Combined with GT-Run 7 model, overall agreement now 48.4% (up from 45.8% baseline).

---

## GT-Run 9: Spike fix (bounce handling) + lower PELT min_size

**Changes** (vs GT-Run 8):
1. **Spike fix: handle bounce patterns** — fixed bug where `d_ac = 0` (perfect bounce: point jumps away and GPS snaps back to exact same position) caused ratio = 0 instead of infinity, so obvious spikes were missed. Also lowered detour ratio threshold 3.0→2.5.
2. **Lower PELT min_size 30→10** — Google Timeline has ~60s sampling, giving 20–40 points per trip. With `pelt_min_size=30`, PELT couldn't split trips with <60 points into segments, so multi-modal trips (e.g. car+walking) were classified as single mode.

**Motivation**: Trip diagnosis showed (a) bounce patterns in trip_923 with 4 undetected spikes at d_ac=0, and (b) trip_4198 (known car+foot) couldn't be segmented with only 32 points.

**Result**:

| Metric | GT-Run 8 | GT-Run 9 | Delta |
|--------|----------|----------|-------|
| Overall agreement | 48.4% | **57.0%** | **+8.6pp** |
| Verifiable only | 54.7% | **62.8%** | **+8.1pp** |
| Both confident (≥0.7/≥70) | 54.6% | **64.2%** | **+9.6pp** |
| ON_FOOT match | 48.7% | **61.1%** | **+12.4pp** |
| ON_BICYCLE match | 40.7% | **44.0%** | **+3.3pp** (verif) |
| IN_VEHICLE match | 63.8% | 57.3% | −6.5pp |
| ON_FOOT→CAR | 231 | **181** | **−50 trips** |
| ON_BICYCLE→CAR | 83 | **83** | 0 |
| CAR predictions | 381 | **324** | −57 |
| WALKING predictions | 464 | **586** | +122 |
| Multi-modal trips | 197 | **524** | **+327** |
| Segments | 1505 | **1935** | +430 |

**Key observations:**
- **Multi-modal trips tripled** (197→524): lowering pelt_min_size allowed PELT to segment sparse trips.
- **ON_FOOT match jumped +12.4pp** (48.7→61.1%): many car+walking trips now correctly split, with walking portions classified correctly.
- **WALKING predictions +122**: model now identifies walking segments within mixed trips.
- **IN_VEHICLE match dropped −6.5pp** (63.8→57.3%): some short car segments after PELT splitting have too few points for reliable features.
- **ON_FOOT→CAR down by 50**: combined effect of better spike fix and segmentation.
- **Post-processing Rule 0 already active**: zeroed constrained modes for 3218 segments. Remaining 72 ON_FOOT→SUBWAY trips are genuinely near metro stations (<500m).

**Verdict:** Largest single improvement (+8.6pp overall). The pelt_min_size change had the biggest effect — enabling multi-modal segmentation for sparse GPS data.

---

## GT-Run 10: Endpoint spike fix + post-spike stationary recheck

**Changes** (vs GT-Run 9):
1. **Endpoint spike detection** — the detour-based spike fix skipped first/last points (no two neighbors). Now checks if first or last point jumps > `detour_ratio × median_distance` from its neighbor and snaps it. Example: trip_2757's last point jumped 1.5km back to the start position, destroying STRAIGHTNESS (0.005 instead of ~0.5).
2. **Post-spike stationary recheck** — the stationary filter (max_range < 150m) runs before spike fix inside `segment_trips_by_infostop`. A spike could push a stationary trip past 150m, then get interpolated back. Now re-checks after spike fix and drops newly-stationary trips.

**Result**:

| Metric | GT-Run 9 | GT-Run 10 | Delta |
|--------|----------|-----------|-------|
| Overall agreement | 57.0% | **58.2%** | **+1.2pp** |
| Verifiable only | 62.8% | **63.9%** | **+1.1pp** |
| Both confident (≥0.7/≥70) | 64.2% | **65.3%** | **+1.1pp** |
| ON_FOOT match | 61.1% | **62.4%** | **+1.3pp** |
| ON_BICYCLE match | 40.2% | **42.3%** | **+2.1pp** |
| IN_VEHICLE match | 57.3% | **57.9%** | +0.6pp |
| ON_FOOT→CAR | 181 | **165** | **−16 trips** |
| ON_BICYCLE→CAR | 83 | **80** | −3 |
| CAR predictions | 324 | **303** | −21 |
| TRAIN predictions | 27 | **20** | −7 |
| Trips | 1341 | **1296** | −45 (30 newly-stationary removed) |

**Key observations:**
- **30 additional stationary trips removed** after spike fix revealed them (spikes had inflated max_range past 150m).
- **ON_FOOT→CAR down by 16**: endpoint spikes were inflating STRAIGHTNESS and speed features.
- **TRAIN predictions halved** (27→20): endpoint jumps near train stations were creating false rail predictions.
- **ON_BICYCLE improved +2.1pp**: endpoint spikes also affected bike trips.

**Verdict:** **CURRENT BEST.** Incremental but consistent improvement. Cumulative progress from GT-Run 7 baseline: overall 45.8% → 58.2% (+12.4pp), verifiable 51.4% → 63.9% (+12.5pp).

---

## GT-Run 11: Temporal thinning (<5s interval)

**Changes** (vs GT-Run 10):
1. **Temporal thinning** — when two consecutive GPS points are <5 seconds apart, drop the one with worse accuracy. Sub-second intervals create extreme instantaneous speeds from normal GPS uncertainty (~17m), inflating SPEED_MAX and ACC_STD features. Example: trip_732 had a 1.6s gap with acc=58m creating 129 km/h apparent speed.
2. **Kalman filter attempted and reverted** — tried accuracy-weighted Kalman smoothing (constant-velocity model + RTS backward pass) but it over-smoothed: reduced spatial extent below 150m threshold (lost 215 trips), flattened speed/acceleration patterns, dropped accuracy from 58.2% to 51.9%. Even with higher process noise (20 m/s), still lost 169 trips and dropped to 54.6%.

**Result**:

| Metric | GT-Run 10 | GT-Run 11 | Delta |
|--------|-----------|-----------|-------|
| Overall agreement | 58.2% | **58.5%** | +0.3pp |
| Verifiable only | 63.9% | **64.7%** | **+0.8pp** |
| Both confident (≥0.7/≥70) | 65.3% | **65.6%** | +0.3pp |
| ON_FOOT match | 62.4% | **63.0%** | +0.6pp |
| ON_BICYCLE match | 42.3% | 41.4% | −0.9pp |
| IN_VEHICLE match | 57.9% | 57.3% | −0.6pp |
| Trips | 1296 | 1273 | −23 (thinning reduced some below min_points) |

**Key observations:**
- **Verifiable accuracy improved +0.8pp** — the main gain. Removing sub-second points reduces inflated speed/acceleration features.
- **ON_FOOT→CAR down from 165→158**: fewer walking trips misclassified as driving due to GPS jitter speeds.
- **ON_BICYCLE slightly worse** (−0.9pp): some bike trips had legitimately dense GPS that the 5s threshold thinned too aggressively.
- **Kalman filter lesson**: GPS coordinate smoothing is fundamentally incompatible with speed-based features. The model needs raw speed variance to distinguish modes.

**Verdict:** Small but consistent improvement. Cumulative progress from GT-Run 7: overall 45.8% → 58.5% (+12.7pp), verifiable 51.4% → 64.7% (+13.3pp).

---

## GT-Run 12: Model with cycling/walking OSM features (Run 2026-12-05a)

**Changes** (vs GT-Run 11):
1. **New model** — retrained on Paris with cycling/walking OSM route matching features (`cycling_match_pct`, `walking_match_pct`) and cycling/walking route signals in PELT segmentation (8 channels, up from 6). Model has 72 features (up from 70).
2. **Full rebuild** (`--clean`) — all checkpoints regenerated from scratch with new model. Copenhagen OSM cycling network filtered: 1.2M → 66K ways; walking: 1.4M → 406K ways.

**Result**:

| Metric | GT-Run 11 | GT-Run 12 | Delta |
|--------|-----------|-----------|-------|
| Overall agreement | 58.5% | **61.6%** | **+3.1pp** |
| Verifiable only | 64.7% | **67.3%** | **+2.6pp** |
| Both confident (≥0.7/≥70) | 65.6% | **69.0%** | **+3.4pp** |
| ON_FOOT match | 63.0% | **68.6%** | **+5.6pp** |
| ON_BICYCLE match | 41.4% | 34.5% | −6.9pp |
| IN_VEHICLE match | 57.3% | **61.5%** | **+4.2pp** |
| ON_FOOT→CAR | 158 | **155** | −3 |
| ON_BICYCLE→CAR | ~77 | **84** | +7 |
| SUBWAY predictions | — | 89 | — |
| TRAIN predictions | — | 17 | — |
| Trips | 1273 | 1248 | −25 |
| Segments | — | 1908 | — |
| Multi-modal trips | — | 563 (44%) | — |

**Key observations:**
- **ON_FOOT match jumped +5.6pp** (63.0→68.6%): largest per-mode gain. Likely from cycling/walking route signals in PELT changing segment boundaries — better separation of walking from car segments.
- **IN_VEHICLE match +4.2pp** (57.3→61.5%): also benefits from improved segmentation.
- **ON_BICYCLE degraded −6.9pp** (41.4→34.5%): 84/232 bike trips predicted as CAR (36%). The extra PELT channels may over-segment bike trips, and short bike segments lack discriminative features.
- **ON_FOOT→SUBWAY**: 70 trips (7.7%) — slightly down from previous ~76. Post-processing Rule 0 zeroed 3997 segment×mode combos.
- **Verifiable confidence at 0.80**: 70.3% agreement (764 trips) — best high-confidence accuracy across all runs.

**Verdict:** **CURRENT BEST.** Substantial improvement on ON_FOOT (+5.6pp) and IN_VEHICLE (+4.2pp) at cost of ON_BICYCLE (−6.9pp). Net positive: overall +3.1pp, verifiable +2.6pp. Cumulative from GT-Run 7: overall 45.8% → 61.6% (+15.8pp), verifiable 51.4% → 67.3% (+15.9pp).

---

## GT-Run 13: report pipeline (`google_timeline/`, modedetect 0.2.1, held-out `full_clean` model) — 2026-12-10

**Changes** (vs GT-Run 12): new scripts in `google_timeline/`. The trip definition (infostop) is unchanged. Cleaning now comes from `modedetect.cleaning.clean_gps`, with the same steps as the old hand-written code but without the jump-back check, which the 2 km jump check covers. The model is the report's `full_clean`, trained on 80% of NetMob people. Prediction uses the report's PELT settings (penalty 100, fallbacks 50/20/10) plus `pelt_min_size=10` and `clean_max_jump_m=2000`. No post-processing by default.

4,271 infostop trips → 1,260 after cleaning (2,471 stationary; 540 unreliable: 362 too few points, 177 jumps > 2 km, 84 sparse, 34 too fast). 1,520 segments; 18% of trips have more than one segment (44% in GT-Run 12, which used PELT penalty 20).

| run | trips: all | trips: verifiable | points: verifiable | legacy trips: all / verifiable | ON_FOOT | ON_BICYCLE | IN_VEHICLE |
|---|---|---|---|---|---|---|---|
| GT-Run 12 (old pipeline) | — | — | — | 61.6% / 67.3% | 68.6% | 34.5% | 61.5% |
| full_clean | 56.3% [53.4, 59.2] | 62.0% | 63.3% | 59.2% / 64.7% | 54.8% | **73.0%** | 31.7% |
| full_clean + postprocess | 58.6% | 60.3% | 61.1% | 61.2% / 62.8% | 57.2% | 73.4% | 36.5% |
| gtfs_clean | 58.4% | 65.3% | 68.3% | 61.3% / 68.1% | 60.0% | 64.1% | 31.7% |
| motion_clean | 57.7% | 73.5% (79% coverage) | 78.7% | 61.2% / 77.0% | 63.7% | 54.0% | 14.4% |
| full_clean, pelt_min_size 30 | 54.6% | 60.8% | 60.7% | 55.2% / 61.5% | 51.1% | 77.6% | 31.7% |

Per-type columns are trip-level agreement over all trips. In the trip columns, the trip's mode is the one with the most time (`trips`), or the old definitions (`legacy`). The 95% intervals come from resampling days and are about ±3 pp. GT-Run 12 used another model, other cleaning code and 1,248 trips, so the comparison is only approximate.

**Key observations:**
- **Overall agreement did not change** (legacy 59–61% vs 61.6%), **but the errors did.** The old CAR over-prediction is gone (ON_FOOT→CAR: 155 → 33 trips). Bicycle agreement doubled (34.5% → 73%).
- **New main error: ON_FOOT → BIKE** (275 of 898 trips). These trips have a median speed of 5.5 km/h (IQR 4.4–7.4), against 4.5 km/h for ON_FOOT→WALKING and 9.7 km/h for ON_BICYCLE→BIKE. They are walks, so this is a model error. The motion-only model makes it far less often (82 trips), so the stop and route features push brisk Copenhagen walks towards BIKE.
- **IN_VEHICLE → BIKE** (46 of 104 trips): median speed 12 km/h, 3.5 km. These look like cycling, so Google's label is more likely wrong.
- **The context data does not pay off here**, unlike on NetMob: all variants are within ±2 pp on all trips. GPS-only has the best verifiable agreement but predicts metro for 172 walking trips (verifiable coverage 79%).
- Data covers 2018–2019, but the GTFS feed is from 2025 (M3/M4 stations).

---

## GT-Run 14: PELT penalty and period-correct GTFS — 2026-12-10

Same as GT-Run 13 (`full_clean`, no post-processing, `pelt_min_size=10`), varying the PELT penalty and the GTFS feed.

**Historical GTFS**: Transitland's archive of the Rejseplanen feed starts in October 2022 (115 versions, the oldest serving from 2022-09-26), so `modedetect.data.download_gtfs` finds nothing for 2018-2020. `google_timeline/make_gtfs_2019.py` approximates it from the 2023-Q1 feed. Trips before 2019-09-29 use a version without M3 or M4 (17 stations removed); later trips use one without M4 (Nordhavn and Orientkaj removed). Kongens Nytorv and Frederiksberg stay because M1/M2 serve them. `evaluate.py` picks the version by each trip's start month, from the `manifest.json`.

| GTFS | PELT penalty | segments | trips: all | trips: verifiable | legacy: all / verifiable | both confident | ON_FOOT→BIKE | ON_FOOT→SUBWAY |
|---|---|---|---|---|---|---|---|---|
| 2025 (`gtfs.zip`, as GT-Run 12) | 100 (report) | 1,520 | 56.3% | 62.0% | 59.2% / 64.7% | 67.2% | 275 | 79 |
| 2023-Q1 as is | 100 | 1,520 | 51.3% | 56.0% | 54.3% / 58.7% | 59.7% | 352 | 66 |
| 2019 approximation | 100 | 1,520 | 52.2% | 55.7% | 55.5% / 58.7% | 62.2% | 347 | 47 |
| 2025 | 20 (fallbacks 15/10/5, as GT-Run 12) | 1,921 | **59.2%** | **64.1%** | **64.0% / 68.5%** | **70.1%** | 257 | 66 |
| 2019 approximation | 20 | 1,921 | 54.7% | 58.1% | 60.7% / 63.8% | 63.4% | 326 | 44 |
| *GT-Run 12 (old pipeline, 2025 GTFS)* | *20* | *1,908* | — | — | *61.6% / 67.3%* | *69.0%* | — | *70* |

**Key observations:**
- **Penalty 20 gives the best agreement so far.** With the same GTFS as GT-Run 12, it is above GT-Run 12 on every trip measure (legacy 64.0% / 68.5% vs 61.6% / 67.3%). The gap is within the ±3 pp day-bootstrap intervals. 45% of trips get split (18% at penalty 100).
- **The period-correct feed lowers agreement by 3–5 pp.** Removing the stations that did not exist yet works as intended: ON_FOOT→SUBWAY falls from 66 to 47, a gain of +1 pp against the unmodified 2023-Q1 feed. But the 2023 → 2025 feed difference costs 5 pp, almost all of it as ON_FOOT→BIKE (275 → 352).
- Within the area, the 2025 feed adds 29 tram stops (Ring 3 light rail, opened October 2025), 5 metro stops (M4 Sydhavn), and about 140 fewer bus stops. Which of these flips walks to bikes is not yet known. Either way, **the model's walk/bike decision depends on the GTFS version**, so the stop features carry Paris-specific patterns that transfer poorly.
- Choosing the feed by agreement would be tuning on the reference. The period-correct feed is the principled choice.
- **Cause found: the tram endpoint features.** Experiment: the 2019 stand-in plus the 2025 feed's tram lines (`data_copenhagen/gtfs_2019_approx_tram`), penalty 100. Trips: 57.2% all, 61.4% verifiable (52.2% / 55.7% without the trams, 56.3% / 62.0% with the 2025 feed). ON_FOOT→BIKE drops from 347 to 280. The 2023 feed has no tram in Copenhagen, so `TRAM_DIST_START_M` / `_END_M` / `_EP_MAX_M` measure the distance to the Odense/Aarhus light rail: a median of about 131 km, against 7.8 km to Ring 3 in the 2025 feed. In NetMob these distances mostly say where in Île-de-France a trip is (inner ring vs outer suburbs), a proxy that does not transfer to another city. The fix belongs in modedetect: cap the endpoint distance features (tram/metro/train) at a "not near" value of a few km, retrain, and re-evaluate NetMob and Google.

---

## GT-Run 15: endpoint cap (modedetect 0.3.0) and tram-free model (0.3.1) — 2026-12-10

All NetMob models were retrained with 0.3.0, which caps the metro/train/tram endpoint distances at 2 km. `full_clean_notram` (0.3.1, `exclude_features`) also leaves out `TRAM_DIST_START_M`, `_END_M` and `_EP_MAX_M`. The Google runs use the OSM networks clipped to Copenhagen (`google_timeline/clip_osm.py`; results identical). Old models and results are backed up in `netmob/models_modedetect021/` and `netmob/outputs_modedetect021/`.

**NetMob (held-out people):**

| model | L3 accuracy | L3 macro F1 | L4 exact excl. walk | TRAMWAY F1 |
|---|---|---|---|---|
| full_clean, 0.2.1 | 0.866 | 0.785 | 0.712 | 0.725 |
| full_clean, 0.3.0 (capped) | 0.868 | 0.787 | 0.708 | 0.730 |
| full_clean_notram | **0.871** | **0.791** | **0.721** | 0.722 |

**Google (trip agreement all / verifiable; ON_FOOT→BIKE):**

| model | GTFS | penalty 100 | penalty 20 |
|---|---|---|---|
| full_clean 0.2.1 | 2025 | 56.3% / 62.0%; 275 | 59.2% / 64.1%; 257 |
| full_clean 0.2.1 | 2019 stand-in | 52.2% / 55.7%; 347 | 54.7% / 58.1%; 326 |
| full_clean 0.3.0 (capped) | 2025 | 50.9% / 56.5%; 340 | 52.5% / 57.6%; 325 |
| full_clean 0.3.0 (capped) | 2019 stand-in | 50.6% / 54.2%; 370 | 52.2% / 55.3%; 354 |
| full_clean_notram | 2019 stand-in | **52.5% / 57.2%; 307** | **54.6% / 59.5%; 271** |

**Key observations:**
- **The cap removes the dependence on the feed version** (2025 vs 2019 within 2 pp), but at the low level. With a 2 km cap, every central Copenhagen trip is "≥ 2 km from a tram", which the model still reads as a Paris location signal.
- **Dropping the tram endpoint features costs nothing on NetMob** (tram F1 0.722 vs 0.730; macro F1 +0.004, L4 +0.013). On Google it gains 2–4 pp over the capped model and 1.5 pp (verifiable) over the 0.2.1 model with the same feed.
- **ON_FOOT→BIKE remains about 30% of on-foot trips** (271–307). The tram features were one cause, not the main one; some walks now go to CAR instead (66–75 vs 39–51). The rest comes from the other context features, not the motion features: in GT-Run 13 (0.2.1, 2025 feed), ON_FOOT→BIKE was 82 for `motion_clean`, 212 for `gtfs_clean` and 275 for `full_clean`. `motion_clean` has the best trip agreement over all trips with any period-correct setting (57.7%, no GTFS), but it predicts metro for 172 walking trips.
- The 56–59% of the 0.2.1 model with the 2025 feed came from the tram distance falling in a lucky range. It is not a valid result.

---

## Key findings

1. **GPS quality filter is essential**: Google Timeline has cell tower bouncing (jumps of 6–13km), sparse sampling (~60s), and teleportation artefacts. Removed 287/1500 trips (19%).
2. **Iterative speed filter**: Single-pass speed filtering misses cascading jumps. Iterating (remove outliers → recompute speed → repeat) catches more.
3. **Endpoint distance features work**: `METRO_DIST_EP_MAX_M` became rank #11 feature, reduced SUBWAY predictions by 43% (GT-Run 5).
4. **Hard endpoint constraint highly effective**: Post-processing Rule 0 (GT-Run 6) cut SUBWAY by 35% and TRAIN by 47% further. IN_VEHICLE match jumped 42→64%.
5. **Google labels are coarse**: Only 3 types (ON_FOOT 74%, ON_BICYCLE 18%, IN_VEHICLE 8%). No rail or bus labels. This limits what we can validate.
6. **Google confidence is high** (median 96) — disagreements aren't from Google uncertainty.
7. **ON_BICYCLE weakest** (35.4% match): 72/212 bike trips predicted as CAR. Likely a Paris→Copenhagen transferability gap. Worsened after endpoint constraint pushed ex-TRAIN segments to CAR.
8. **Confidence calibration breaks after proba renormalization**: After zeroing constrained modes, renormalized confidences are inflated. High-confidence filtering lost effectiveness (69.5→56.5% at ≥0.8).
9. **GPS spike interpolation works**: Detour-based detection (dist(A,B)+dist(B,C) >> dist(A,C)) catches moderate spikes that speed-ratio methods miss. Interpolating coordinates instead of removing points avoids creating new artifacts. ON_FOOT→CAR dropped by 48 trips, ON_BICYCLE→CAR by 15.

---

## Open issues

1. **ON_FOOT → CAR misclassification**: 155/907 ON_FOOT trips predicted as CAR (17%). Still the largest absolute error count. GPS noise inflates acceleration features (ACC_STD) making walking look like stop-and-go driving.
2. **ON_BICYCLE → CAR confusion**: 84/232 bike trips predicted CAR (36%). Worsened in GT-Run 12 (was 33%). Paris→Copenhagen transferability gap (cycling infrastructure, speeds). OSM cycling/walking features tried (Run 2026-12-05a) but not discriminative — cyclists don't follow cycleways closely, and OSM networks are fragmented.
3. **ON_FOOT → SUBWAY: 70 trips (7.7%)** — walking near metro stations. Rule 0 is active but can't help when endpoints are genuinely within 500m of a station.
4. ~~**IN_VEHICLE match dropped to 57.3%**~~: **IMPROVED** to 61.5% in GT-Run 12.
5. **BUS Level 4 (Paris training)**: Trip-level exact dropped from 71.2% to 27.6%. Short segments lose the discriminative stopping pattern.
6. ~~**SUBWAY OOF F1 dropped to 0.41**~~: **RESOLVED** (Run 2026-12-03a). Adding the SNCF Transilien/RER GTFS feed fixed SUBWAY F1 to 0.71, beating the student's 0.58. Root cause was missing rail station data.
7. **Note on Level 3 comparison**: Original uses 80/20 split (10,637 test trips), modedetect uses OOF on 49,124 trips. OOF is a harder evaluation.
