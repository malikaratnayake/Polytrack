# Changelog

All notable changes to Polytrack are listed here. Versions follow
[semantic versioning](https://semver.org/):

- **major** (6.0.0): an existing install, command line or config may need changes;
- **minor** (6.2.0): new features, existing configs keep working;
- **patch** (6.2.1): fixes only.

Each version is a git tag (`v6.2.0`) and a GitHub release. The dates are when
the version was finished. Versions 5.0.0 to 6.2.0 were developed privately and
tagged in December 2026.

### Development names

Commit messages and some notes in `docs/` use the names the work had while it
was being developed. They map to releases as follows:

| Development name | Release |
|---|---|
| v5.0 | 5.0.0 |
| AGRICAM analysis (September 2026) | 5.1.0 |
| v5.1 | 5.2.0 |
| v5.2 | 6.0.0 |
| v6.0 | 6.1.0 |
| v6.1 | 6.2.0 |

## [Unreleased] (7.0.0)

A new desktop app that needs no programming. Runs are safer and say truthfully
what happened, every run ends with spreadsheets, and simple commands cover the
whole workflow. Tracking results are
unchanged.

### Added
- Desktop app, redesigned: Home, Setup with three questions, Check on a short
  clip, Run, Review and Results. A sample project gives a first result without
  any files of your own. Larger text, keyboard use and names for screen readers.
- Answers given in Review count in the tables; `summary.csv` has a new last column,
  `removed_in_review`.
- `--max-frames N` tracks only the first N frames, to try settings.
- Commands: `polytrack init`, `check`, `run`, `status`, `stitch`, `export` and
  `tool`. `polytrack --config ...` keeps working.
- `visits.csv` and `summary.csv` for all videos after every run, with a guide to
  the columns. Visit counts are provisional until the visit fixes that follow.
- Project files that hold only the settings you changed. Complete configs are
  read as before.
- A normal `pip install` includes the presets, tools, templates and trait model.
- `.mov`, `.mkv`, `.m4v` and other video types, and extensions in any case
  (`.MP4`). Before, such files were silently ignored.
- A summary of every video (done, incomplete, skipped, failed, stopped, not
  started) with the reason, and exit codes that scripts can rely on.
- `--events` and `--control-file`, for programs that start Polytrack.
- `--skip-existing` warns when finished results were made with different settings.
- A logo, and a README that starts with what you need for a first result. The command
  reference is now in `docs/command-line.md`.

### Changed
- `stitching.enabled` now also applies on the command line, not only in the app.
- Stitched tracks go to a `stitched` folder in each video's folder. Folders are
  searched without them, so an insect is never counted twice.
- Dependencies are version ranges, so newer Pythons work; `requirements.txt` has
  the exact versions used in development. `opencv-python-headless` is no longer
  installed next to `opencv-python`, whose files it overwrote.
- **Exit codes:** a batch with a failed video now exits with 1 (it was 0), a
  mistake in the settings or a folder without videos with 2, a stopped run with
  130 or 143.
- Ctrl-C and Stop end the whole batch, not just the current video, and save the
  tracks found so far. Ctrl-C now also works when Polytrack is started from a
  shell script.
- Earlier results are kept in `_previous` until their replacement is complete.
  The results of a different recording with the same name are never replaced.
- Videos in one folder that differ only in extension get separate output
  folders (`clip_avi`, `clip_mp4`); before, one replaced the other.
- A second run cannot use an output folder that another run is writing to.
- A worker process that crashes costs only the video it was on.
- Labels follow the insect when a video is tracked again, instead of the file
  name, which could belong to another insect.

### Fixed
- **Windows, names with accents:** files are written and read in the same encoding on
  every system, so videos and species with names such as `forêt` are matched to
  their tracks. Results of such videos made on Windows by an earlier version should
  be made again.
- On Windows, `verification_Info.csv` names files with `/`, as on a Mac and Linux.
- **Stitching joined tracks of different videos** when given a folder with
  several, which the app did after every run with stitching on. Run
  `polytrack stitch` on such results again. The faulty tracks are in
  `<output>/stitched`, which can be deleted.
- Stitching a folder again read its own output as new tracks. Stitched tracks
  are now confirmed by the limits in your config, not by fixed ones.
- `export_run.py` stopped on runs with flowers and mixed confirmed and unconfirmed
  tracks; flower ids written as `1.0` did not match `register_flowers.py`.
- The app showed crashed and damaged videos as done, started the next video
  after Stop, froze while stopping, and let two runs start at once. Pause now
  also works on Windows.
- Validation could play the annotated copy, another video with a similar name,
  or the previous track's clip.
- Plain messages instead of tracebacks for a missing or incomplete config, a
  start frame past the end, and existing results with no terminal to ask in.
- A run without a display no longer fails at the end with headless OpenCV.

## [6.3.0] - 2026-12-18

Documentation and repository clean-up. Tracking results are unchanged.

### Added
- `docs/gui.md`: a guide to the desktop app (Setup, Processing and Validation
  screens, buttons and keyboard shortcuts).
- `docs/tools.md`: what each post-processing tool reads and writes, with a
  typical workflow; `docs/development.md`: code layout, tests and adding a
  config key.
- README sections on releases and tags (how to check out or install a given
  version), badges and topics; `keywords` in `pyproject.toml`.

### Changed
- Every module and tool docstring now describes what the code does.
- `run_tracking.slurm` moved to `examples/run_tracking.slurm` and no longer
  names a specific cluster's partition or environment.
- The `run_summary.json` counter `cand_suppressed_<source>_by_v61_rule` is
  renamed `cand_suppressed_<source>_by_suppress_scale`.

### Removed
- Development and site-specific scripts: `run_tracking_array.slurm`,
  `tools/make_video_list.py`, `tools/stitch_eval.py`,
  `tools/compare_run_summaries.py`, `tools/transfer_labels.py`,
  `tools/promote_overlay_verified.py`, `tools/fgbg_keyimage.py`,
  `utils/organize_agc_media.sh`, and the library modules only they used
  (`polytrack.validation.summary_compare`, `polytrack.validation.transfer`).
  They remain available in the `v6.2.0` tag.
- Internal design notes in `docs/` (`refactor-plan.md`, `config-ux-plan.md`,
  `low-res-fgbg-plan.md`, `tuning-plan.md`, `v6-changes.md`). They remain in
  the `v6.2.0` tag.

## [6.2.0] - 2026-12-17

New tracking options in this release are **off by default**, so a 6.1.0 config
gives the same tracks unless you turn them on. The one exception is nested
output folders (see Changed).

### Added
- `new_track_suppress_scale`: drops a new track that starts within a few body
  lengths of an insect already being tracked, including tracks that missed the
  last few frames. This removes most duplicate tracks on one insect.
- `new_track_activity_applies_to_dl`, `local_activity`, `wind_local`: measure
  scene activity per grid cell so that busy or windy parts of the frame no
  longer delay new tracks elsewhere.
- `lowconf_fill`: fills gaps in a coasting track with a weaker detector box
  close to the prediction, recorded as `dl_low`.
- `trim_trailing_missing`: drops the empty rows after a track's last detection
  when it is saved.
- `dl_unverified_interval`: run the detector for unverified tracks only every
  Nth frame (default 1 = every frame, as before).
- `stationary_verified_min_spread` and `stationary_verified_spread_window`: a
  track that never moves more than N pixels (over the whole track, or in every
  window of detections) is not verified. This removes static detector hot spots.
  The spread is written to `verification_Info.csv`.
- `slow_frame_warn_seconds`: logs a warning with a timing breakdown for any
  frame slower than this.
- Video preflight check when a video is opened, and `tools/check_videos.py` to
  check a folder before a batch.
- `tools/transfer_labels.py`: scores a run against labels made on another run
  of the same videos. It matches tracks by trajectory, not by file name.
- `tools/make_video_list.py` and `run_tracking_array.slurm` for SLURM array
  batches.
- `--skip-existing` resumes safely: it skips only finished videos. A stopped
  job (SIGTERM) marks the video folder `INTERRUPTED`.
- Provenance in `run_summary.json`: Polytrack version, git commit, branch and
  dirty state, a hash of the source and a hash of the settings. Each video
  folder gets its own `config_copy.yaml` and `config_scaled.yaml`.
- More run-health counters in `run_summary.json`: timing, slowest frame, peak
  memory and a video check.
- `tools/promote_overlay_verified.py`: promotes tracks shown as verified in the
  output video that were saved as unverified.
- `utils/organize_agc_media.sh`: collects videos and data files from camera
  folders.

### Changed
- About 2x faster per video, with identical tracks. OpenCV threads are restored
  after Ultralytics switches them off, and native-resolution crops go through
  the detector in one batched call.
- When the input folder has sub-folders of videos, the output folder now keeps
  the same structure.
- `min_track_length` and the DL ratio no longer count `dl_low` rows.
- `lowconf_fill_max_frames` and `online_relink_frames` scale with
  `reference_fps`.
- Config lint warns about a detector NMS IoU of 0, `lowconf_fill` without a
  detector, and missing model files.

### Fixed
- The desktop setup screen no longer keeps a previous config's on/off values
  when you load a config that leaves those keys out.
- The end-of-video log no longer reports a too-short track as saved.

## [6.1.0] - 2026-11-16

A full code review of 6.0.0 produced the bug fixes and features below. Every
new option is **off by default**. The bug fixes can change results on an
unchanged 6.0.0 config.

### Fixed
- Bug fixes B1 to B15 from the code review, across tracking, recording and
  verification.
- B17: the `KalmanFilter` spelling of the motion model now actually turns the
  Kalman filter on. Configs using it will produce different tracks.

### Added
- **Measurement:** a short reference clip with expected outputs,
  `run_summary.json`, detector counters, evaluators and a detection cache.
- **Resolution-aware settings:** pixel settings scale with video resolution,
  and detector crops are taken at native resolution.
- **Harder conditions:** camera-shake and exposure compensation, a wind hold
  with a wind baseline and size check, detector gating, overlap cleanup and
  frame-gap prediction.
- **Verification:** an optional learned verifier (its columns are added to the
  verification info), verification intervals, config lint (warnings about risky settings
  when a run starts), and presets (`windy_site`, `shaky_camera`, `small_distant_insects`, applied with
  `--preset`).
- **Analysis-ready outputs:** camera-health reporting, hard-negative export,
  patch flow, and a review queue.
- Colour appearance for the offline stitcher.
- A switching motion model; motion-aware input; mask geometry; flower
  phenology; a cross-video flower registry; and a run comparison tool.
- `new_track_reversal_max`: rejects new tracks whose steps keep reversing, as
  swaying foliage does.
- `online_relink_frames`: continues a track that restarts beside one that
  ended recently.
- Species-preserving dataset export and a dataset command line.
- Detector `image_size` accepts one number (the long side) or a width and a
  height.

See [docs/v6-changes.md](https://github.com/malikaratnayake/Polytrack/blob/v6.2.0/docs/v6-changes.md) (in the v6.2.0 tag) for each option in detail.

## [6.0.0] - 2026-09-09

### Breaking changes
- Polytrack is now an installable package under `src/polytrack/`. Install it
  with `pip install -e .`, or `pip install -e ".[ui]"` for the desktop UI. Run
  it with `polytrack --config my_config.yaml` and `polytrack-ui`, or
  `python -m polytrack.main`, instead of `python src/main.py`.
- `config/config.yaml` is replaced by `config/default.yaml` (a template with
  placeholders) and `config/example.yaml` (a complete example).
- Configs are validated at start-up against a schema
  (`src/polytrack/config/schema.py`). Unknown or misspelled keys, wrong types
  and out-of-range values stop the run with a list of every problem.
- Dependencies are pinned for numpy 2.x.

### Added
- Every config key is available in the desktop setup screen.
  `docs/configuration.md` is generated from the schema.
- `--num-workers` and `--gpu-ids` for parallel processing, and an optional
  stitching step after the run.
- Adaptive low-resolution foreground-background (FGBG) processing.
- `ruff` linting and GitHub Actions CI.

### Fixed
- Optional config fields not being saved from the setup screen.

### Upgrading from 5.x
Start from `config/example.yaml`, copy in your 5.x settings, and run
`polytrack --config your_config.yaml`. It lists every key it does not
recognise.

## [5.2.0] - 2026-09-08

### Added
- `start_frame`: start processing part-way into a video.
- New-track persistence gate: a new candidate has to persist before it becomes
  a track.
- Stationary-track rule: a stationary track with only detector evidence is
  saved as unverified.
- Species-specific detector rescue scales.
- Normalised YAML saving from the setup screen.

### Known issues
- Three `tests/test_start_frame.py` tests fail in this version. They pass from
  6.0.0.

## [5.1.0] - 2026-09-04

### Added
- Detection backends: each model can be Ultralytics YOLO (v8 to YOLO26) or
  RF-DETR. Set `architecture: auto|yolo|rfdetr` per model.
- Offline track stitching (`tools/stitch_tracks.py`) and stitching evaluation
  (`tools/stitch_eval.py`), with an optional `stitching` config section.
- Validation tools (`src/validation/`) for scoring runs against annotations,
  and `tools/evaluate_annotations.py`.
- TRAIT scoring scripts (`tools/run_trait_scoring.py`,
  `tools/move_trait_verified.py`).
- Unit tests for the validation modules.

### Changed
- Revised insect-track verification logic and parameters.

## [5.0.0] - 2026-07-16

### Added
- TRAIT trajectory scoring: a bundled XGBoost model scores how much each
  saved track's shape looks like a real insect. The score is written to
  `verification_Info.csv` for information only and never decides whether a
  track is kept. Includes an analysis script for Polytrack output.
- Desktop UI (`src/polytrack_ui.py`).
- Unverified track IDs, with trajectory rebuilding and redrawing.
- Include and exclude zones for spatial filtering.
- Low-confidence detection handling.
- Insect snapshots, a minimum track length, and warm-up frames for the
  background model.
- Device selection (CUDA, Apple MPS or CPU) and FP16 inference.
- Flower coverage statistics and flower ID lookup at a position.
- Flower annotation sources.
- Shadow detection settings.
- Options to overwrite or skip existing output folders.

### Changed
- Configuration consolidated into `config/config.yaml`.
- Faster frame processing (majority filter).

## [4.0.0] - 2025-02-27

Previous public release.

[6.2.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v6.2.0
[6.1.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v6.1.0
[6.0.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v6.0.0
[5.2.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v5.2.0
[5.1.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v5.1.0
[5.0.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v5.0.0
[4.0.0]: https://github.com/malikaratnayake/Polytrack/releases/tag/v4.0.0
