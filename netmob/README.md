# NetMob25 training and evaluation (report Section 3)

These scripts train the [`modedetect`](https://github.com/lalessan/modedetect) model on the NetMob25 Paris dataset and produce the numbers and figures for Section 3 of the report.

## Relation to `validate_pipeline.py`

The modedetect side of `Mode-Detection-from-GPS/validate_pipeline.py` is reproduced step for step. The comparison with the student's pipeline (Levels 1, 2, 3B and the original-model half of Level 3) is left out.

| validate_pipeline.py | here |
|---|---|
| `load_raw_gps` + `link_gps_to_trips` | `prepare_data.py`: the same code. `--from-checkpoint` reuses your existing `gps_linked.parquet`. |
| `run_modedetect_pipeline` config | `common.make_config()`: same values, including `stop_search_radius_m=50` and `hierarchical`. |
| `MODE_REMAP`, `MODE_DROP`, OOS = PLANE/OTHER, `_build_gt_sets`, `Multi_Modal` column | `common.py`: the same. |
| Level 3: OOF per-mode F1, confusion matrix, feature importance, `_confidence_analysis` | `evaluate.py` Level 3 |
| Level 4: PELT `l2`, jump 20, penalty 100, fallbacks [50, 20, 10], n_jobs ≤ 15; Jaccard, Jaccard without walking, exact match, false segmentation, mode-set confusion, segment confidence (min and mean) | `evaluate.py` Level 4 |
| postprocessing off | off by default; `--postprocess` switches it on |

There are two ways to run it:

- **`--split all`** reproduces `validate_pipeline.py`. It trains on everyone, Level 3 comes from the out-of-fold predictions, and Level 4 runs `_predict_segmented` on the fit checkpoint GPS.
- **`--split heldout`** (the default) trains on 80% of people and runs the same Level 3 and Level 4 on the other 20%, who are never seen in training. People repeat the same journeys, and the package's cross-validation splits by trip, so the OOF score can be optimistic. Level 4 here uses `predict(segment=True)`, which is the path used on the Copenhagen data.

On top of the original metrics, it also reports:

- the aggregate modal split (labelled vs predicted, by trips and by distance)
- 95% intervals on macro F1 and accuracy, from resampling people.

## Running

On the machine that has the NetMob25 data:

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in the paths

python prepare_data.py --from-checkpoint /path/to/checkpoints/gps_linked.parquet   # or without, to relink
python train.py    --variant full --split all        # reproduce validate_pipeline
python evaluate.py --variant full --split all
python train.py    --variant full                    # held-out people
python evaluate.py --variant full
# optional ablation (minutes each, reuses the full caches):
python train.py --variant gtfs   && python evaluate.py --variant gtfs
python train.py --variant motion && python evaluate.py --variant motion
python summarize.py
```

### Cleaned-GPS variants (`*_clean`)

`validate_pipeline.py` trains on reported speed and filters training trips with
the labels (per-mode p99 speed, non-walking stationary trips), while the
Copenhagen and Google Timeline scripts clean the GPS without labels and compute
speed from coordinates. The `*_clean` variants make training and prediction see
the same data: `modedetect.cleaning.clean_gps()` (spike fix,
thinning to one point per 5 s, stationary and unreliable-trip filters) runs in
both `fit()` and `predict()`, speed is computed from coordinates, and the
label-based filters are off. Everything else is as in `validate_pipeline.py`.

```bash
python cleaning_report.py                                   # minutes: what the cleaning removes, per mode
python train.py --variant full_clean && python evaluate.py --variant full_clean
python train.py --variant full_clean --split all && python evaluate.py --variant full_clean --split all
```

To see which post-processing rule changes Level 4 (endpoint constraint,
CAR→BUS, BUS-CAR-BUS sandwich, merge), after `evaluate.py --variant full_clean`:

```bash
python postprocess_ablation.py --variant full_clean          # ~1 min, uses the cached segment features
```

| variant | inputs |
|---|---|
| `full` | GPS + GTFS stops + OSM routes (the model applied in Copenhagen) |
| `gtfs` | GPS + GTFS stops |
| `motion` | GPS only |
| `<variant>_clean` | same inputs; GPS cleaned by `clean_gps()`, speed from coordinates, no label-based trip filters |

The GTFS directory must contain both the IDFM feed and the SNCF Transilien/RER feed (`experiments.md`, Run 2026-12-03a).

### What gets computed once

The expensive part is looking up every GPS point against the GTFS stops and the OSM networks. It is cached so it doesn't run again:

| Cache | Filled by | Reused by |
|---|---|---|
| `models/fit_cache_<variant>_<split>/` | the first `train.py` of that variant and split | later `train.py` runs (only the classifier is retrained); `evaluate.py --split all` Level 4 |
| `fit_cache_full_<split>/` | `train.py --variant full` | `--variant gtfs` (movement + stop features) and `--variant motion` (movement features). Train `full` first and the other variants take minutes. |
| `models/eval_cache/<variant>_<split>_<model hash>/` | the first `evaluate.py` of a model | Level 3 and Level 4 share one GPS preprocessing; reruns (e.g. `--postprocess`) skip feature extraction |

Retraining a model changes its hash, so evaluation never uses features from an older model. The speed thresholds from the first fit are stored in `speed_thresholds.json` and restored when caches are reused; without this the package would recompute them from already-filtered GPS. `train.py --fresh` and `evaluate.py --no-cache` recompute everything.

## Outputs

Written under `$NETMOB_WORK_DIR` (defaults to this folder). All three folders are git-ignored.

```
data/      gps_linked.parquet, person_split.csv
models/    netmob25_<variant>[_alltrain].zip / .json
outputs/<variant>[_alltrain][_pp]/
           metrics.json
           level3_per_mode.csv, level3_confusion_counts.csv, level3_confidence*.csv
           feature_importance.csv, modal_split.csv
           level4_summary.csv, level4_mode_set_confusion.csv, level4_confidence.csv
           fig_confusion_matrix, fig_modal_split, fig_confidence   (.png + .pdf)
outputs/summary.md, fig_per_mode_f1                                (summarize.py)
```

The figures are drawn from the CSVs by `figures.py`. Run `python figures.py` to restyle them without re-running any model.
