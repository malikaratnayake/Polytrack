# Development

## Code layout

```
src/polytrack/           the installed package
  cli.py                   the `polytrack` command and its sub-commands
  main.py                  the engine: runs a batch of videos
  tables.py                visits.csv and summary.csv
  resources.py             finds config/, tools/ and models/, in a clone or installed
  videos.py                which files are videos, and their output folder names
  run_control.py           progress events, pause/stop, exit codes, video statuses
  worker_pool.py           several videos at once
  results_folder.py        replacing earlier results safely
  run_process.py           how the app starts, follows and stops a run
  insect_tracker.py        insect detection (DL and FGBG) and association
  insect_recorder.py       track storage, output files, annotated video
  flower_tracker.py        flower detection and tracking
  flower_recorder.py       flower positions and visits
  detection_backends.py    YOLO and RF-DETR behind one interface
  track_stitching.py       offline reconnection of fragmented tracks
  track_verification.py    the rule that decides whether a track is verified
  config/                  schema (every config key), validation, lint, presets
  validation/              track review, labelling and evaluation (the app's
                           Tools window and the evaluation tools)
  app/                     the `polytrack-ui` desktop app, one module per page; window.py
                           is the main window, scene.py draws the sample video
  polytrack_ui.py          the app's Settings screen; uikit.py holds colours and widgets
tools/                   standalone command-line scripts (see docs/tools.md)
config/                  default.yaml (template), example.yaml, presets/;
                         config/sites/ is a git-ignored folder for your own configs
examples/                example SLURM job script
models/                  bundled model files
tests/                   pytest suite
docs/                    user documentation; configuration.md is generated
```

Modules under `validation/` are layered so a headless install never imports
Qt: `configpath`, `discovery`, `scoring`, `evaluate` and `feedback` use only
the standard library (`discovery` loads `tracks` only when it matches labels
to tracks); `tracks` and `dataset` add pandas and OpenCV; only
`video` and `screen` import PySide6. In `app/`, `answers` has no widgets.

## Set-up, lint and tests

```bash
pip install -e ".[ui,dev]"
ruff check .
pytest -q                          # QT_QPA_PLATFORM=offscreen on a machine without a display
```

CI (`.github/workflows/ci.yml`) runs the same two commands on every push to
`main` and every pull request. `pyproject.toml` explains which ruff rules are
enabled.

## Following a run from another program

`polytrack --events` prints one JSON message per line instead of text meant for
people, and `--control-file PATH` lets you pause or stop the run by writing
`pause`, `run` or `stop` to that file. The desktop app uses exactly these.
`run_control.py` lists every message.

## Adding a config key

1. Declare one `Field(...)` in `src/polytrack/config/schema.py`: path, type,
   default, range or choices, Settings section and group, label, help text
   and tier.
2. Add it to `config/default.yaml` (commented out if it is optional).
3. Add its control in `polytrack_ui.py`.
4. Regenerate the reference:
   `python -m polytrack.config.generate --emit-docs > docs/configuration.md`.

The tests fail if a key the code reads has no `Field`, if a `Field` has no
control in Settings, or if `docs/configuration.md` is out of date.

## Releases

Each release bumps `version` in `pyproject.toml`, `__version__` in
`src/polytrack/__init__.py` and `version` / `date-released` in
`CITATION.cff`, adds a section to `CHANGELOG.md`, and is tagged
`v<major>.<minor>.<patch>` on `main` with a GitHub release.
