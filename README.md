# Transport Mode Detection from GPS Traces

Code for the report on transport mode detection from GPS traces. It covers walking, bike, car, bus, metro, train and tram, and handles trips that switch mode. The model is the [`modedetect`](https://github.com/lalessan/modedetect) package: PELT change-point segmentation, then XGBoost classification of each segment. Its features use the GPS track, GTFS transit stops and OpenStreetMap routes.

The model is trained on the [NetMob25](https://arxiv.org/abs/2506.05903) Paris dataset and applied to two Copenhagen datasets.

| Folder | Data | What it shows | Report |
|---|---|---|---|
| [`netmob/`](netmob) | NetMob25, Paris (labelled) | Training, and accuracy on people held out of training | Section 3 |
| [`google_timeline/`](google_timeline) | One person's Google Timeline, Copenhagen | Agreement with Google's activity labels | Section 4 |
| [`coline/`](coline) | Large-scale app GPS data, Copenhagen | Comparison with the TU 2024 travel survey: modal split, distances, timing, trips on car-only roads | Section 5 |

`google_timeline/` and `coline/` use the models trained in `netmob/`, so run `netmob/` first. Each folder has a README with the set-up, its commands in order, and its outputs.

## Installation

```bash
pip install -r requirements.txt      # modedetect (pinned) and the scripts' dependencies
```

Each folder reads its data paths from its own `.env`: copy `.env.example` to `.env` in that folder. Data, caches and outputs are written inside the folder (or to a work directory set in `.env`) and are not committed.

## Other files

- `experiments.md`: log of the earlier experiments (Run and GT-Run numbers cited in the folders and the report).
- The old top-level scripts (`validate_pipeline.py`, `predict_copenhagen.py`, `predict_google_timeline.py`, `validate_tu_copenhagen.py`, ...) and an old copy of `modedetect` (0.1.0) were removed. They are in the git tag `pre-cleanup` (`git checkout pre-cleanup`).

## References

- NetMob25 dataset: [arXiv:2506.05903](https://arxiv.org/abs/2506.05903)
- TU Copenhagen Area 2024: Christiansen & Anderson (2025), DTU. DOI: [10.11581/dtu:00000034](https://doi.org/10.11581/dtu:00000034)
- Map data © [OpenStreetMap](https://openstreetmap.org/copyright) contributors
