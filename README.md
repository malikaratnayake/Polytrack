# Polytrack

[![Latest release](https://img.shields.io/github/v/release/malikaratnayake/Polytrack)](https://github.com/malikaratnayake/Polytrack/releases)
[![CI](https://github.com/malikaratnayake/Polytrack/actions/workflows/ci.yml/badge.svg)](https://github.com/malikaratnayake/Polytrack/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Polytrack tracks multiple species of insect pollinators in outdoor video, in
natural habitats and agricultural settings, and records their visits to
flowers. It combines foreground-background segmentation (motion detection)
with deep-learning object detection (Ultralytics YOLO or RF-DETR) for accurate
tracking of small, fast-moving insects.

**Topics:** insect tracking · pollination monitoring · computer vision ·
multi-object tracking · object detection · YOLO · RF-DETR · ecology ·
precision agriculture

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Desktop app](#desktop-app)
- [Command line](#command-line)
- [Configuration](#configuration)
- [Output](#output)
- [Post-processing tools](#post-processing-tools)
- [Documentation](#documentation)
- [Releases and tags](#releases-and-tags)
- [Citing Polytrack](#citing-polytrack)
- [Contact](#contact)
- [References](#references)

## Features

- **Two detectors working together.** Motion detection finds moving insects
  cheaply on every frame; a deep-learning detector confirms them and finds
  insects that are not moving. A second, larger model can double-check new
  detections to reduce false tracks.
- **YOLO or RF-DETR.** Insect and flower detection can each use Ultralytics
  YOLO (YOLOv8 to YOLO26) or [RF-DETR](https://github.com/roboflow/rf-detr).
  The architecture is detected from the weights file or set in the config.
- **Separate insect and flower models**, so existing annotated datasets can be
  reused, with any number of insect and flower classes.
- **Flower visits.** Flowers are tracked and every insect visit is recorded,
  with dwell-time rules so boundary jitter does not split one visit into many.
- **Desktop app** for setting up runs, watching progress, and reviewing and
  labelling the resulting tracks. Labels can tune the config and become a
  training dataset for your detector.
- **Handles difficult footage**: wind, camera shake, sudden exposure changes,
  and small distant insects (native-resolution crops). Settings can scale
  automatically with video resolution and frame rate.
- **Offline track stitching** reconnects tracks split by an occlusion.
- **Batch processing** of folders of videos, with parallel workers on one or
  more GPUs, safe resume, and a `run_summary.json` per video recording the
  code version, settings and run health.
- **Motion-compressed video**: reconstructs tracks from videos compressed with
  [EcoMotionZip](https://github.com/malikaratnayake/EcoMotionZip).

## Installation

Polytrack needs Python 3.10 or later.

```bash
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
git checkout v6.3.0                 # optional: a specific release (see Releases and tags)
python3 -m venv .venv && source .venv/bin/activate

pip install -e .                    # command line only (for example on a cluster node)
pip install -e ".[ui]"              # + the desktop app
pip install -e ".[ui,dev]"          # + pytest and ruff, for development
```

This installs the `polytrack` and `polytrack-ui` commands. If you cannot
install packages (for example on a shared cluster module), install the
dependencies with `pip install -r requirements.txt` (plus
`requirements-ui.txt` for the app) and run `python -m polytrack.main` with
`PYTHONPATH=src`.

### Detection models

Polytrack needs an object detection model trained to detect your insects, and
optionally one for your flowers. To train your own:

- [Model training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/)
- [How to train YOLOv8 object detection on a custom dataset](https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/)
- [Training RF-DETR on a custom dataset](https://github.com/roboflow/rf-detr#training)

The desktop app can also export a training dataset from tracks you have
labelled (see [Desktop app](#desktop-app)).

A pre-trained YOLOv8 model for four insect types (honeybees, syrphids,
Lepidoptera and vespids) and strawberry flowers is available
[here](https://drive.google.com/drive/folders/1yklR4kOtzVzgwknWcgWC7yKiby1JMjBt?usp=sharing).
It accompanies the article
[Spatial monitoring and insect behavioural analysis using computer vision for precision pollination](https://link.springer.com/article/10.1007/s11263-022-01715-4)
and the [Spatial monitoring and insect behavioural analysis dataset](https://doi.org/10.26180/21533760).

## Quick start

**With the desktop app**

```bash
polytrack-ui
```

Click **New from preset**, choose *Example*, and save the new config. Set the
source and output folders and your model file, then click **Continue to
Processing**. See the [desktop app guide](docs/gui.md) for a full walkthrough.

**On the command line**

```bash
cp config/example.yaml my_config.yaml
# edit my_config.yaml: directories.source, directories.output and the model paths
polytrack --config my_config.yaml
```

Before processing anything, Polytrack checks the config and lists every
problem it finds (a missing model file, a mistyped key, a value out of range).

## Desktop app

`polytrack-ui` opens a three-step workflow:

1. **Setup**: build, load and save a run config in five sections (Input &
   Output, Insect Tracking, Detection Models, Flower Tracking, Stitching).
   Every setting has a description; rarely changed ones are hidden until you
   ask for them.
2. **Processing**: run Polytrack with a per-video queue, progress and
   throughput, a live preview and a console. Pause, resume or stop at any
   time. Tracks are stitched automatically afterwards if stitching is enabled.
3. **Validation**: play back each saved track as a cropped clip, label it as
   insect or not insect with one key press, measure how well Polytrack's
   verification agrees with your labels, apply suggested thresholds to the
   config, and export a YOLO training dataset.

The full guide, with every screen, button and keyboard shortcut, is in
[docs/gui.md](docs/gui.md).

## Command line

```
polytrack --config PATH [--input-dir PATH] [--output-dir PATH]
          [--override-output | --skip-existing] [--start-frame N]
          [--num-workers N] [--gpu-ids 0,1,2] [--preset NAME ...]
          [--record-detections DIR | --replay-detections DIR]
```

- `--config` takes a config whose `directories.source` is a video file or a
  folder of videos (`.mp4`, `.mov`, `.avi`, `.mkv`, `.mts` and similar, in
  upper or lower case). If the folder itself has no videos, its sub-folders are
  searched, and the output keeps the same sub-folders.
- `--input-dir` / `--output-dir` override the folders in the config.
- `--skip-existing` skips videos that already have a finished output and
  redoes interrupted ones, so a stopped batch can simply be restarted.
  `--override-output` reprocesses everything. Earlier results are deleted only
  once the new ones are complete; until then they are kept in a `_previous`
  folder next to the video's output folder.
- `--num-workers N` processes N videos at once, each in its own process. The
  GPU is idle for much of a single video, so this scales batch throughput
  almost linearly on one GPU. `--gpu-ids 0,1` spreads workers over several
  GPUs.
- `--preset NAME` layers a partial config from `config/presets/` on top
  (`windy_site`, `shaky_camera`, `small_distant_insects`), or a path to your
  own YAML overlay. It can be given more than once.
- `--record-detections` / `--replay-detections` save detector output once and
  re-run tracking from it, for fast experiments with tracking settings.

### Stopping, and how a run ended

Ctrl-C (or a cluster time limit) ends the whole batch after saving the tracks
found so far. Run the same command with `--skip-existing` to continue.

At the end, Polytrack says how many videos were *done*, *skipped*, *incomplete*
(the file could not be read to its end) or *failed*, and why. Scripts can use the
exit code:

| Code | Meaning |
|---|---|
| 0 | Every video was processed or skipped (check the summary for incomplete ones) |
| 1 | At least one video failed; the others were processed |
| 2 | Nothing was run: a mistake in the settings, or no videos found |
| 130 | Stopped by the user |
| 143 | Stopped by the system, such as a cluster time limit |

Run `polytrack --help` for details. For a SLURM cluster, see
[`examples/run_tracking.slurm`](examples/run_tracking.slurm).

## Configuration

A run is described by one YAML file. Start from `config/example.yaml` (a
complete real-world config) or `config/default.yaml` (the annotated template
used when no `--config` is given).

- Every key, its type, default, valid range and Setup-screen location is
  listed in the [configuration reference](docs/configuration.md).
- `python -m polytrack.config.lint my_config.yaml` warns about settings that
  are valid but probably not what you meant.
- `python tools/calibrate.py --config my_config.yaml` proposes blob-area
  limits, jump distance and `reference_width` from what your detector sees in
  a video.
- With `insect_tracking.reference_width` (and optionally `reference_fps`)
  set, pixel and frame settings are rescaled to each video, so one config
  works across cameras and resolutions.

## Output

For each video, Polytrack writes a folder `<output>/Polytrack/<video name>/`
containing:

- **`<video>_<insect_id>.csv`**: one file per saved insect track, with
  `nframe, x, y, flower, insect_area, detection_method, confidence` for every
  frame (plus normalised YOLO box columns if
  `insect_tracking.record_yolo_bbox` is set). Tracks that do not meet the
  verification rules are written to an `unverified/` sub-folder.
- **`<video>_verification_Info.csv`**: one row per saved track with its
  verification result, confidence statistics, length, distance and
  DL-confirmed ratio. The Validation screen and the evaluation tools read
  this file.
- **`<video>_flower_tracks.csv`** and **`<video>_flower_positions.csv`**:
  flower species, ids and positions, when flower tracking is on.
- **`run_summary.json`**: Polytrack version, git commit, the settings used,
  run statistics and health warnings. **`config_copy.yaml`** is the config the
  video ran with.
- A trajectory plot of all saved tracks, the annotated output video (if
  `output.save`) and per-insect snapshots (if `output.save_insect_snapshots`).

## Post-processing tools

The `tools/` folder holds standalone scripts. Run any of them with `--help`
for its options, for example `python tools/stitch_tracks.py --help`.

| Script | Purpose |
|---|---|
| `check_videos.py` | Check that videos open and read to the end before a batch run |
| `calibrate.py` | Propose scale-dependent settings from detector output on a video |
| `stitch_tracks.py` | Reconnect tracks split by an occlusion (also run by the desktop app) |
| `clean_tracks.py` | Report duplicate tracks and write smoothed paths |
| `analyze_run.py` | Diagnostics for an output folder when no labels are available |
| `compare_runs.py` | Compare two runs of the same video, for example two configs |
| `evaluate_annotations.py` | Precision and recall of the verification against your Validation labels |
| `train_verifier.py` | Train a track verifier on your labels; sort tracks into accept, review and reject |
| `evaluate_tracking.py` | Score a run against frame-level ground truth (MOTA, IDF1 and more) |
| `evaluate_visits.py` | Score flower visits against event-level ground truth |
| `export_run.py` | Export visits, behaviour segments, real-unit tracks and MOTChallenge files |
| `export_dataset.py` | Export a YOLO training dataset from your labels |
| `export_motion_dataset.py` | Convert a YOLO dataset to motion-aware training images |
| `register_flowers.py` | Give flowers stable ids across the videos of one camera position |
| `flower_phenology.py` | Flower count and size per video, in time order |

See [docs/tools.md](docs/tools.md) for what each tool reads and writes.

## Documentation

| Document | Contents |
|---|---|
| [docs/gui.md](docs/gui.md) | Desktop app guide: setup, processing, validation, shortcuts |
| [docs/tools.md](docs/tools.md) | Post-processing tools and a typical analysis workflow |
| [docs/configuration.md](docs/configuration.md) | Every config key (generated from the schema) |
| [docs/development.md](docs/development.md) | Code layout, tests, adding a config key |
| [CHANGELOG.md](CHANGELOG.md) | Changes in each release |

## Releases and tags

Releases follow [semantic versioning](https://semver.org/): a new major
version means an existing install, command line or config may need changes;
a new minor version adds features and keeps existing configs working. The
`main` branch holds the latest release, and every release is a git tag
(`v<major>.<minor>.<patch>`) with notes on the
[Releases](https://github.com/malikaratnayake/Polytrack/releases) page.

| Tag | Highlights |
|---|---|
| `v6.3.0` | Desktop app guide and tool documentation, repository clean-up (development scripts removed) |
| `v6.2.0` | Duplicate-track suppression, weak-detection gap filling, static-track rules, batch and resume tooling, about 2x faster |
| `v6.1.0` | Run summaries and provenance, wind and camera-shake handling, learned verifier, config lint and presets |
| `v6.0.0` | Installable `polytrack` package and commands, config schema and validation |
| `v5.2.0` | Start frame, new-track persistence gate, stationary-track rules |
| `v5.1.0` | RF-DETR and YOLO detection backends, offline track stitching, validation tools |
| `v5.0.0` | Desktop app, unverified tracks, include and exclude zones |
| `v4.0.0` | Previous public release |

To use a specific release:

```bash
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
git tag --list                      # show all releases
git checkout v6.3.0                 # check out one of them
pip install -e ".[ui]"
```

or install a tag directly with
`pip install "polytrack[ui] @ git+https://github.com/malikaratnayake/Polytrack@v6.3.0"`
(the `polytrack` command only: `tools/`, `config/` and the desktop app's
automatic stitching need a clone). To reproduce published results, use the
release named in the publication. Earlier versions associated with
publications are in [Polytrack2.0](https://github.com/malikaratnayake/Polytrack2.0)
and [Polytrack v1](https://github.com/malikaratnayake/Polytrack_v1).

## Citing Polytrack

If you use Polytrack in your research, please cite the version of the
software you used (GitHub's "Cite this repository" button uses
[CITATION.cff](CITATION.cff)) and the relevant paper from the
[references](#references).

## Contact

For questions, please contact Malika DOT Ratnayake AT monash DOT edu.

## References

[1] The YOLOv8 component of this repository was adopted from [Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/).

[2] Ratnayake, M. N., Amarathunga, D. C., Zaman, A., Dyer, A. G., & Dorin, A. (2023). [Spatial monitoring and insect behavioural analysis using computer vision for precision pollination.](https://rdcu.be/c0BsR) International Journal of Computer Vision, 131(3), 591-606.

[3] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Towards computer vision and deep learning facilitated pollination monitoring for agriculture.](https://openaccess.thecvf.com/content/CVPR2021W/AgriVision/html/Ratnayake_Towards_Computer_Vision_and_Deep_Learning_Facilitated_Pollination_Monitoring_for_CVPRW_2021_paper.html) In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (pp. 2921-2930).

[4] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Tracking individual honeybees among wildflower clusters with computer vision-facilitated pollinator monitoring.](https://doi.org/10.1371/journal.pone.0239504) Plos one, 16(2), e0239504.
