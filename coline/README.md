# COLINE: large-scale GPS data (Copenhagen) vs the TU travel survey

These scripts apply the NetMob25 models from [`../netmob`](../netmob) to the large-scale Copenhagen GPS data and compare the result with the Danish National Travel Survey (TU), Copenhagen Area 2024. There is no ground truth for this data. The check is whether the predicted trips look like the travel that a representative survey reports: modal split, trip length per mode, timing and speed.

This replaces the old `predict_copenhagen.py` and `validate_tu_copenhagen.py` (removed; they are in the git tag `pre-cleanup`). Their trip detection, Copenhagen-specific cleaning and TU comparison are kept. The cleaning they did by hand (zigzag fix, spike fix, thinning, stationary filter) now comes from `modedetect.cleaning.clean_gps`, which is the cleaning the NetMob models were trained with.

## Set-up

- **Trips.** Each month is read from `<year>/<month>/<day>/location-*.csv.gz`. Points with a horizontal accuracy worse than 10 m are dropped. infostop runs on each device (`aid`) separately: stops are places where the device stays at least 5 min within 30 m, and a trip is the movement between two stops. A gap longer than 5 min starts a new trip. Moving periods with fewer than 10 points, shorter than 3 min, or that never get 150 m from their centroid are not trips. These are `predict_copenhagen.py`'s settings (`common.py`).
- **Model and prediction settings.** These are the report's settings: a model from `netmob/train.py` (default `full_clean_notram`, `MAIN_VARIANT` in `netmob/common.py`) with `netmob/common.py`'s cleaning and PELT settings. Context data is the Rejseplanen GTFS feed and the Copenhagen OSM routes. If `COLINE_GTFS_DIR` holds a `manifest.json`, each trip gets the feed of its start month.
- **Two Copenhagen-specific settings** come from `predict_copenhagen.py`. Both are label-free (`common.CPH_SETTINGS`):
  - **Zigzag fix:** `clean_zigzag_angle_deg = 150`. Some devices interleave two location streams with offset clocks, so the path jumps back and forth. A point is dropped when the bearing reverses by more than 150° and both legs are longer than 10 m.
  - **Shorter segments:** `pelt_min_size = 10` (NetMob uses 30).
- **Car-only roads.** Danish motorways and *motortrafikvej* (OSM `highway=motorway`/`motorway_link` or `motorroad=yes`) are closed to bicycles and pedestrians. `validate_tu.py` measures, for each trip, the distance between consecutive points that both lie within 25 m of such a road. A trip with at least 1 km on them is certainly in a motor vehicle (car or bus); 1 km is enough to ignore a crossing on a bridge. The share of all trips that pass this test is a lower bound on motor-vehicle trips, independent of the classifier (`car_roads.csv`, `fig_car_roads`).
- **TU comparison.** A trip's main mode is the mode of its longest segment, as in TU. Bus, metro, train and tram are grouped into TU's *public transport*. The GPS panel over-represents long trips. The per-mode distance distributions are therefore also shown *reweighted*: each distance bin is weighted by TU share / GPS share of all trips, so that the overall distances match TU's. Distance bins that start beyond the area's diagonal are not shown. Departure hour and weekday are in local time.

### Changes from the old scripts

- **Cleaning.** Cleaning is `clean_gps`. It also drops trips with fewer than 10 points after cleaning, a step faster than 500 km/h, or a median sampling interval over 2 min. Thinning keeps the first point and then the next one at least 5 s later; the old thinning kept the more accurate of two close points.
- **Settings.**
  - PELT penalty: 100, the report's setting (fallbacks 50/20/10).
  - Post-processing: off.
  - The old run used penalty 20 and post-processing on. Use `--pelt-penalty 20 --postprocess` to reproduce it.
- **Departure hour and weekday.** These are now in Copenhagen time. The old script used UTC, which shifted the hourly profile by 1–2 h.
- **What is written.** Only trip points are written (the trip detection counts the stop points). Predicted points carry the cleaned coordinates.

## Running

On the machine that has the data:

```bash
cp .env.example .env               # fill in the paths
python prepare_data.py             # raw csv.gz -> infostop trips, data/trips_<YYYY>_<MM>.parquet, one month at a time
python predict.py                  # main model, full_clean_notram, every prepared month
python validate_tu.py              # TU comparison: tables, figures, maps in outputs/<run>/tu/

python prepare_data.py --years 2023 --months 3     # one month (same flags for predict.py / validate_tu.py)
python predict.py --postprocess --pelt-penalty 20  # predict_copenhagen.py's settings -> outputs/full_clean_notram_pp_p20/
python validate_tu.py --run full_clean_notram_pp_p20
```

`prepare_data.py` and `predict.py --resume` skip months that are already done. The features for each model, setting and month are cached in `cache/`, so a rerun with `--postprocess` takes much less time. Pass `--no-cache` to recompute them.

## Outputs

```
data/      trips_<YYYY>_<MM>.parquet         trip points: trip_key (<aid>_trip_<n>), aid, timestamp (UTC), lat/lon, accuracy
           trips_<YYYY>_<MM>.json            points read / kept, devices, stop / trip / short-move points, trips
outputs/<variant>[_pp][_p<penalty>][_m<min size>]/
           run.json                          model and settings
           segments/<YYYY_MM>.parquet        per segment: mode, confidence, start/end, n_points, dist_km, duration_min, median_speed_kmh
           points/<YYYY_MM>.parquet          every predicted point with its segment and mode (the tagged data set)
           months/<YYYY_MM>.json             cleaning counts, trips per GTFS feed, segments by mode
           tu/  summary.json, modal_split.csv, distance_overall.csv, distance_by_mode.csv,
                hourly.csv, dow.csv, hourly_by_dow.csv, by_mode.csv, speed_vs_distance.csv,
                density.npz, segment_stats.parquet, trip_stats.parquet, transit_endpoints.html,
                fig_modal_split, fig_distance, fig_timing, fig_hourly_by_dow, fig_speed_by_mode,
                fig_duration_by_mode, fig_distance_by_mode, fig_speed_vs_distance, fig_density
```

`python figures.py` redraws the figures from the tables. `validate_tu.py --gtfs-dir <feed folder>` adds the metro and rail stations to `transit_endpoints.html`.

## Caveats

- **TU reference values.** The modal split (Table 4), the distance distributions (Table 11a) and the averages (Table 2) are TU's published numbers. Some are not:
  - The hourly and weekday profiles were read off TU's figures (*approximate*).
  - The per-mode typical durations and speeds were derived from TU's tables and typical speeds (*derived*).
  - Treat these as a visual guide. See `tu_reference.py`.
- **Trip definitions differ.** TU counts journeys that people report. Here a trip is a movement between two infostop stops, so a short stop, such as dropping someone off, splits a journey in two. The GPS panel is not a representative sample of the population.
