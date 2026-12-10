# NetMob25 training and evaluation (report Section 3)

These scripts train the [`modedetect`](https://github.com/lalessan/modedetect) model on the NetMob25 Paris dataset and produce the numbers and figures for Section 3 of the report.

## Set-up

- **People, not trips, are split.** 80% of people are used for training and 20% are held out for testing. People repeat the same journeys, so a split by trip would overestimate performance.
- **Cleaning.** Training and test GPS are prepared identically: `modedetect.cleaning.clean_gps()` (spike fix, thinning to one point per 5 s, stationary and unreliable-trip filters) runs in both `fit()` and `predict()`, and speed is computed from coordinates. The 2 km jump filter is off, because it removed about 45% of NetMob metro and train trips; trips are not split at gaps in prediction; and no speed ceiling is applied. The settings are in `common.CLEAN_SETTINGS`.
- **Endpoint distances.** The distances from a trip's start and end to the nearest metro, train and tram station are capped at 2 km (modedetect 0.3.0). Beyond that, they mostly encode where in Île-de-France a trip is, which does not transfer to other cities. `report_figure_data.py` plots the uncapped cached values.
- **Label handling and segmentation.** The mode mapping, excluded modes and Level 4 PELT settings are those of the original `validate_pipeline.py` (removed; git tag `pre-cleanup`).

## Running

On the machine that has the NetMob25 data:

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in the paths

python prepare_data.py --from-checkpoint /path/to/checkpoints/gps_linked.parquet   # or without, to relink

# Main model (report Section 3)
python train.py --variant full_clean && python evaluate.py --variant full_clean

# Comparisons (minutes each: they reuse the full_clean caches)
python train.py --variant gtfs_clean       && python evaluate.py --variant gtfs_clean
python train.py --variant motion_clean     && python evaluate.py --variant motion_clean
python train.py --variant full_clean_dwell && python evaluate.py --variant full_clean_dwell
python train.py --variant full_clean_notram && python evaluate.py --variant full_clean_notram
python evaluate.py --variant full_clean --postprocess          # post-processing rules on
python postprocess_ablation.py --variant full_clean            # which rule does what, ~1 min

python summarize.py              # outputs/summary.md: all runs side by side
python cleaning_report.py        # Table 2: what the cleaning removes, per mode (all people)
python report_figure_data.py     # aggregates for the report figures (outputs/report_figures/)
```

| variant | inputs |
|---|---|
| `full_clean` | GPS + GTFS stops + OSM routes (the main model) |
| `gtfs_clean` | GPS + GTFS stops |
| `motion_clean` | GPS only |
| `full_clean_dwell` | `full_clean` + bus-stop dwell features (no significant gain) |
| `full_clean_notram` | `full_clean` without the tram endpoint distances (`TRAM_DIST_*`), which encode where in Paris a trip is and do not transfer to Copenhagen |

The GTFS directory must contain both the IDFM feed and the SNCF Transilien/RER feed; without the RER feed, metro and train are confused.

### What gets computed once

The expensive part is looking up every GPS point against the GTFS stops and the OSM networks. It is cached so it doesn't run again:

| Cache | Filled by | Reused by |
|---|---|---|
| `models/fit_cache_<variant>_heldout/` | the first `train.py` of that variant | later `train.py` runs (only the classifier is retrained) |
| `models/fit_cache_full_clean_heldout/` | `train.py --variant full_clean` | `gtfs_clean` (movement + stop features), `motion_clean` (movement features), `full_clean_dwell` (everything but the stop features) and `full_clean_notram` (everything; only the classifier is trained). Train `full_clean` first. |
| `models/eval_cache/<variant>_heldout_<model hash>/` | the first `evaluate.py` of a model | Level 3 and Level 4 share one GPS preprocessing; reruns (`--postprocess`, `postprocess_ablation.py`) skip feature extraction |

Retraining a model changes its hash, so evaluation never uses features from an older model. `train.py --fresh` and `evaluate.py --no-cache` recompute everything.

## Outputs

Written under `$NETMOB_WORK_DIR` (defaults to this folder). All three folders are git-ignored.

```
data/      gps_linked.parquet, person_split.csv
models/    netmob25_<variant>.zip / .json
outputs/<variant>[_pp]/
           metrics.json
           level3_predictions.parquet, level3_per_mode.csv, level3_confusion_counts.csv, level3_confidence*.csv
           feature_importance.csv, modal_split.csv
           level4_summary.csv, level4_mode_set_confusion.csv, level4_confidence.csv
           fig_confusion_matrix, fig_modal_split, fig_confidence   (.png + .pdf)
outputs/full_clean_pp_ablation/                                    (postprocess_ablation.py)
outputs/report_figures/                                            (report_figure_data.py)
outputs/summary.md, fig_per_mode_f1                                (summarize.py)
```

The figures are drawn from the CSVs by `figures.py`. Run `python figures.py` to restyle them without re-running any model.
