# Google Timeline validation (Copenhagen)

These scripts apply the NetMob25 models from [`../netmob`](../netmob) to one person's Google Timeline location history in Copenhagen and compare the predictions with Google's own activity recognition. There is no ground truth: Google's labels are coarse (on foot, bicycle, in vehicle) and also make mistakes, so the result is **agreement with Google**, not accuracy.

This replaces the old `predict_google_timeline.py` (removed; it is in the git tag `pre-cleanup`). The spike fix, thinning, stationary filter and trip-quality filter that script did by hand now come from `modedetect.cleaning.clean_gps`, which is the cleaning the NetMob models were trained with.

## Set-up

- **Trips.** Records inside the Copenhagen box are split by infostop: stops are places where the person stays at least 5 min within 30 m, and a trip is the movement between two stops. A gap longer than 5 min inside a trip starts a new one.
- **Model and prediction settings.** These are the report's: a model from `netmob/train.py` (default `full_clean_notram`, `MAIN_VARIANT` in `netmob/common.py`) with `netmob/common.py`'s cleaning and PELT settings. Context data is the Rejseplanen GTFS feed and the Copenhagen OSM routes.
- **Two Google-specific settings**, both label-free (`common.GOOGLE_SETTINGS`):
  - `clean_max_jump_m = 2000`: drops trips with a step over 2 km (cell-tower bounces). This filter is off for NetMob.
  - `pelt_min_size = 10`: Google samples about once a minute, so most trips have 20–40 points. With the default minimum segment of 30 points, almost no trip can be split.
- **Agreement.** A prediction agrees when it is one of the modes Google's type allows: in vehicle accepts car or bus, and rail accepts metro, train or tram (`common.GOOGLE_ACCEPTS`). Google almost never reports rail, so *verifiable* results leave out metro, train and tram predictions. Agreement is computed at three levels:
  - **points**: each GPS point that has a Google transport activity, weighted by time;
  - **segments**: the majority Google activity of a segment's points;
  - **trips**: the majority activity of the trip, compared with the mode that takes the most time in the trip.

  `trips_legacy` uses the old script's definitions (the most frequent segment mode, and the majority of segment labels) so that results can be compared with the old runs in `experiments.md`. The 95% intervals come from resampling days.

## Running

On the machine that has the data (planck):

```bash
cp .env.example .env              # fill in the paths
python prepare_data.py            # parse the JSON, infostop trips -> data/gps_trips.parquet (~1 min)

python evaluate.py                                     # main model, full_clean_notram (~3 min)
python evaluate.py --postprocess   # post-processing rules on (reuses the features)
python evaluate.py --variant gtfs_clean                 # GPS + GTFS only
python evaluate.py --variant motion_clean               # GPS only
python evaluate.py --pelt-min-size 30   # NetMob's minimum segment length
python evaluate.py --pelt-penalty 20     # GT-Run 12's segmentation (more splits)
```

**GTFS by date.** If `GT_GTFS_DIR` holds a `manifest.json` (the layout of `modedetect.data.download_gtfs`), modedetect (0.3.0 or later) uses the feed of each trip's start month (`modedetect.gtfs_periods`). Transitland's Rejseplanen archive starts in October 2022, so for this data `make_gtfs_2019.py` builds a stand-in from the 2023-Q1 feed, with the metro stations that did not exist yet removed:

```bash
python make_gtfs_2019.py --feed ../data_copenhagen/gtfs_historical/2023-Q1/<feed>.zip --out ../data_copenhagen/gtfs_2019_approx
GT_GTFS_DIR=../data_copenhagen/gtfs_2019_approx python evaluate.py --tag gtfs2019
```

The features for each model and setting are cached in `cache/`. A rerun with `--postprocess`, or after a change to the evaluation code, takes seconds. Pass `--no-cache` to recompute them.

## Outputs

```
data/      gps_trips.parquet
outputs/<variant>[_pp][_m<min size>]/
           metrics.json                    cleaning counts, agreement (points/segments/trips, all/verifiable, 95% CI)
           agreement_by_google_type.csv    per Google type: agreement and what was predicted
           confusion_{trips,segments}.csv, confusion_points_minutes.csv
           confidence.csv                  agreement when trips below a confidence threshold are left out
           modal_split.csv, google_split.csv
           trip_predictions.csv, segment_predictions.parquet
           fig_confusion, fig_confidence, fig_modal_split   (.png + .pdf)
```

`python figures.py` redraws the figures from the CSVs.

## Caveats

- Almost all of the data is from 2018–2019 (1,224 of 1,260 trips). The 2025 feed includes stations and lines that did not exist then (M3, M4, the Ring 3 light rail). The 2019 stand-in removes the metro stations, but bus changes are not undone. Results depend on the feed version: see GT-Run 14 in `../experiments.md`.
- Google's labels are noisy too. Trips that Google calls "in vehicle" but the model calls bike have a median speed of 12 km/h, which looks like cycling. Treat agreement as a lower bound on accuracy for some confusions and an upper bound for others.
