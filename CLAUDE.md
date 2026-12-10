# CLAUDE.md

Guidance for Claude Code in this repository.

## What this is

The scripts behind a report on transport mode detection from GPS. The model is the separate [`modedetect`](https://github.com/lalessan/modedetect) package, pinned to a commit in `netmob/requirements.txt`. This repo has no package of its own: do not add or edit a `modedetect/` copy here. Package changes go in the modedetect repo, followed by a new pin.

## Layout

- `netmob/`: trains the models on NetMob25 (Paris) and evaluates them on held-out people (report Section 3). `common.py` defines the model variants (`MAIN_VARIANT = "full_clean_notram"`), the cleaning settings and the PELT settings that the other folders reuse.
- `google_timeline/`: applies the NetMob models to one Google Timeline history in Copenhagen and measures agreement with Google's labels (Section 4).
- `coline/`: applies the NetMob models to the large-scale Copenhagen GPS data and compares the result with the TU 2024 survey (Section 5).
- `experiments.md`: log of the earlier runs, cited by Run/GT-Run number.

Each folder:
- has its own `common.py`, which reads paths from that folder's `.env` (prefixes `NETMOB_`, `GT_`, `COLINE_`);
- loads `netmob/common.py` under the name `netmob_common`;
- numbers its scripts as steps (`prepare_data.py`, then `train.py` / `evaluate.py` / `predict.py` / `validate_tu.py`);
- draws its figures in `figures.py` from the CSVs that the scripts write.

Data, `cache/`, `outputs/`, `models/` and `.env` are gitignored.

## Conventions

- **Runs happen on the server `planck`.** The user runs long jobs in `screen` as plain foreground commands, never `nohup`.
- **Keep experiments few, and say why each one exists.**
- **Settings come from `common.py`.** Command-line flags only override them, and every non-default setting changes the output folder name (`run_name`), so runs do not overwrite each other.
- **Features are cached,** keyed by a hash of the model and its settings, so reruns that only change post-processing or evaluation are fast.
- **The old top-level scripts are in the git tag `pre-cleanup`.**
