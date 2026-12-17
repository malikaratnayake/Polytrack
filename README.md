# Polytrack

## Introduction

Polytrack is designed to track multiple species of insect pollinators in diverse natural habitats or outdoor agricultural settings, monitoring their pollination behaviour in real-time. To achieve this, Polytrack uses a combination of foreground-background segmentation and deep learning-based object detection for accurate tracking.

### About this version

This is Polytrack **6.2.0**. The `main` branch always holds the latest release; every release is tagged (`v<major>.<minor>.<patch>`) and listed in [CHANGELOG.md](CHANGELOG.md) and on the [Releases](https://github.com/malikaratnayake/Polytrack/releases) page. To reproduce published results, use the release named in the publication (see [Versions and citing](#versions-and-citing)). For earlier versions of this software associated with publications, see the repositories [Polytrack2.0](https://github.com/malikaratnayake/Polytrack2.0) and [Polytrack v1](https://github.com/malikaratnayake/Polytrack_v1).

### What's New

- **Pluggable detection backends:** Insect and flower detection can each run on Ultralytics YOLO (v8 through YOLO26) or [RF-DETR](https://github.com/roboflow/rf-detr) - set `architecture: auto|yolo|rfdetr` per model (auto infers it from the weights file extension: `.pt`/`.onnx`/`.engine` for YOLO, `.pth` for RF-DETR). See `src/polytrack/detection_backends.py` for the full contract between backends and the tracker.
- **A declarative config schema:** Every config key - what it does, its type, valid range, and where it lives in the desktop UI - is declared once in `src/polytrack/config/schema.py`. The template, the UI, and startup validation are all checked against it (see [Configuration](#configuration) below), so a key can no longer reach the code without reaching the UI too.
- **Enhanced object detection and streamlined integration:** Powered by Ultralytics YOLO for improved tracking and easier implementation.
- **Specialized models for targeted tracking:** Offers separate models for insect tracking and flower tracking, tailored to specific use cases.
- **Simplified workflow:** A more intuitive and efficient user experience.
- **Additional insect verification:** A larger model with higher recall and precision can be used to verify new insect detections, minimising false positive track generation.
- **Motion compression video track reconstruction:** Explore the ability to reconstruct tracks from motion compression-based videos generated using [EcoMotionZip](https://github.com/malikaratnayake/EcoMotionZip).
- **Offline tracklet stitching:** Reconnects tracks the online tracker fragmented across an occlusion, either as a one-click step in the desktop UI or via `tools/stitch_tracks.py` on the command line.

## Installation

Polytrack utilizes OpenCV for image processing, and either Ultralytics YOLO or RF-DETR for deep learning-based object detection.

```bash
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
# optional: a specific release, e.g. git checkout v6.2.0
python3 -m venv .venv && source .venv/bin/activate   # or your environment manager of choice
pip install -e .              # headless: main.py + tools/*.py (a cluster node running batch jobs)
pip install -e ".[ui]"        # + the desktop UI
pip install -e ".[ui,dev]"    # + pytest/ruff, for development
```

This installs `polytrack` and `polytrack-ui` as console scripts, and makes `python -m polytrack.main` work from any directory. `requirements.txt` / `requirements-ui.txt` / `requirements-dev.txt` document the same three dependency tiers for environments that prefer `pip install -r` over an editable install (e.g. a shared cluster module that doesn't permit package installs) - see `pyproject.toml` for the canonical pinned versions.

### Training an object detection model

Polytrack uses an Ultralytics YOLO or RF-DETR object detection model to accurately detect insects and flowers in videos. It offers the option to use separate models for insect and flower detection, enabling the use of existing annotated datasets. For more information on training a model, refer to the tutorials below.

- [How to Train YOLOv8 Object Detection on a Custom Dataset](https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/)
- [Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/)
- [Training RF-DETR on a Custom Dataset](https://github.com/roboflow/rf-detr#training)

Alternatively, you can download a pre-trained YOLOv8 model for detecting four insect types (Honeybee, Syrphids, Lepidoptera, and Vespids) and strawberry flowers [here.](https://drive.google.com/drive/folders/1yklR4kOtzVzgwknWcgWC7yKiby1JMjBt?usp=sharing). This model is associated with the research article [Spatial monitoring and insect behavioural analysis using computer vision for precision pollination](https://link.springer.com/article/10.1007/s11263-022-01715-4) and the [Spatial monitoring and insect behavioural analysis dataset](https://doi.org/10.26180/21533760).

## Quickstart

```bash
cp config/example.yaml my_config.yaml   # a complete, real-world config - easier to start from
                                         # than config/default.yaml's REPLACE_WITH_... placeholders
# edit my_config.yaml: directories.source/output and the two detection model paths
polytrack --config my_config.yaml
```

`polytrack --config <path>` validates the config and fails fast with every problem it finds (a missing model file, an unresolvable detection architecture, an unknown/mistyped key) before opening a single video - see [Configuration](#configuration).

## Usage

### Desktop UI

Polytrack ships a PySide6 desktop UI covering the full workflow in three stages - Setup, Processing, and Validation:

```bash
polytrack-ui
```

- **Setup** builds or edits a run config across five sections (Input & Output, Insect Tracking, Detection Models, Flower Tracking, Stitching) - every key documented in [Configuration](#configuration) is reachable here.
- **Processing** launches the run with a live console, per-video queue, and preview; "Parallel workers"/"GPU IDs" expose `--num-workers`/`--gpu-ids` for batch throughput, and a run automatically stitches its output afterward if `stitching.enabled` is set.
- **Validation** reviews the tracked output the run just produced (or any prior run's output), ranked highest-confidence-first, letting you label tracks as insect/not_insect and, once a few are labelled, evaluate Polytrack's own track-level signals (the DL-verified flag, TRAIT's score) against those labels and apply a tuned threshold back into the config with one click.

### CLI

```
polytrack --config PATH [--input-dir PATH] [--output-dir PATH]
          [--override-output] [--skip-existing] [--start-frame N]
          [--num-workers N] [--gpu-ids 0,1,2]
```

`--config` accepts a single video's config or one whose `directories.source` points at a directory of videos. `--num-workers N` (N > 1) distributes those videos across N worker processes, each with its own CUDA context - the GPU sits mostly idle during any single video (FGBG only triggers a DL call on a fraction of frames), so this gets close to linear batch-throughput scaling even on one GPU; `--gpu-ids 0,1,2,3` round-robins workers across multiple GPUs. Run `polytrack --help` for the full flag reference.

On a SLURM cluster, see `run_tracking.slurm` for a working job script (headless install via `PYTHONPATH`, no editable install required on a shared module).

## Configuration

Every config key - its type, default, valid range, and which Setup screen section/group it lives in - is declared once in `src/polytrack/config/schema.py`. Three things are generated from or checked against it, so they can't drift out of sync the way they used to (see `schema.py`'s own module docstring for the concrete incident this fixes):

- **`config/default.yaml`** - the annotated template `polytrack` loads when no `--config` is given. Copy it (or `config/example.yaml`, a complete real-world configuration) and point it at your own videos and models.
- **Startup validation** - every key present in a loaded config is checked against its declared type/range/choices, and any key with no match is flagged as unknown (almost always a typo), before the domain-specific checks (does a model file exist, does an `architecture` setting resolve, is at least one detector enabled).
- **The Setup screen** - every field is bound to its schema entry; `tests/test_config_schema.py` and `tests/test_ui_config_save.py` fail the build if a field is added to the code without reaching both the template and the UI.

Full field-by-field reference: [`docs/configuration.md`](docs/configuration.md) (regenerate with `python -m polytrack.config.generate --emit-docs > docs/configuration.md` after editing `schema.py`).

## Output

For each processed video, Polytrack writes to the configured output directory:

- **`<video>_<insect_id>.csv`** - one file per saved insect track: `nframe, x, y, flower, insect_area, detection_method, confidence` per detected frame (plus normalized YOLO bbox columns if `insect_tracking.record_yolo_bbox` is set). Tracks that didn't clear the DL-verification bar (see `insect_tracking.verified_confidence_ratio_threshold`) are written to an `unverified/` subdirectory instead.
- **`<video>_verification_Info.csv`** - one row per saved track: verification flag, confidence stats, track length/distance/displacement, DL-confirmed ratio, and (if `insect_tracking.trait.enabled`) TRAIT's trajectory-shape score. This is what the Validation screen and `tools/evaluate_annotations.py` rank and score against.
- **`<video>_flower_tracks.csv`** / **`<video>_flower_positions.csv`** - per-flower species/ID and smoothed position, if `flower_tracking.track` is enabled.
- An annotated output video (if `output.save`) and per-insect snapshot images (if `output.save_insect_snapshots`), for manual verification.
- A trajectory plot summarising every saved track for the video.

## Post-processing tools

Each of `tools/*.py` is a standalone script (`python tools/<name>.py --help`) - not installed as a console script, since they live outside the `polytrack` package (see `pyproject.toml`'s `[project.scripts]` for why).

| Script | Purpose |
|---|---|
| `stitch_tracks.py` | Reconnects tracklets an occlusion fragmented into separate IDs, using the `stitching:` config block. Also runs automatically from the desktop UI - see Desktop UI above. |
| `stitch_eval.py` | Ground-truth tuning/evaluation harness for the stitcher, against a labelled dataset (`--data`, or `POLYTRACK_MOTION_CLASSIFICATION_DATA`). |
| `evaluate_annotations.py` | Turns human labels from the Validation screen into real precision/recall numbers for Polytrack's track-level signals; prints the same confidence-ranked review queue the UI uses. |
| `analyze_run.py` | No-ground-truth diagnostics for an output directory (track fragmentation, suspected false positives) - proxy signals only, see its docstring. |
| `run_trait_scoring.py` | Scores every track under a tracks directory with TRAIT, independent of whether the original run had `trait.enabled` set. |
| `move_trait_verified.py` | Promotes tracks TRAIT scored as "insect" but Polytrack's own DL-confirmation left in `unverified/`, from a `run_trait_scoring.py` output CSV. |
| `fgbg_keyimage.py` | Condenses a video into representative "key images" from FGBG-detected motion, for edge deployment / manual review without shipping the full video. |

## Development

```
src/polytrack/          the installed package (main.py, tracker/recorder/detector
                         modules, config/ schema+validation, validation/ for the
                         Validation screen, polytrack_ui.py for the desktop app)
tools/                   standalone post-processing scripts (see above)
tests/                   pytest suite - `pytest -q` (add QT_QPA_PLATFORM=offscreen
                         for the GUI-adjacent tests on a headless machine)
config/                  default.yaml (template) + example.yaml (real config);
                         config/sites/ is a gitignored scratch space for your own
                         run configs
docs/                    configuration.md (generated - see Configuration above)
                         and refactor-plan.md (design record for the 6.0.0
                         restructure)
```

`pip install -e ".[ui,dev]"` then `ruff check .` and `pytest -q` (see `.github/workflows/ci.yml` for what CI runs on every push/PR - `pyproject.toml`'s `[tool.ruff.lint]` explains what's deliberately excluded and why, not just left unconfigured).

**Adding a config key**: declare one `Field(...)` in `src/polytrack/config/schema.py`, add it to `config/default.yaml` (commented out if optional, matching the existing convention), and add its Setup-screen binding in `polytrack_ui.py`. `tests/test_config_schema.py::test_every_config_getattr_read_matches_a_schema_field` and `tests/test_ui_config_save.py::test_every_schema_field_has_a_setup_screen_binding` fail the build if any of the three is missed.

## Versions and citing

Releases follow [semantic versioning](https://semver.org/): a new major version means an existing setup (install, command line or config) may need changes; a new minor version adds features without breaking existing configs.

| Version | Highlights |
|---|---|
| 6.2.0 | Duplicate-track suppression, weak-detection fill, static-track rules, label transfer, batch and resume tooling, about 2x faster |
| 6.1.0 | Bug fixes from a full code review, run summaries and provenance, wind and camera-shake handling, learned verifier, config lint and presets |
| 6.0.0 | Installable `polytrack` package and commands, config schema and validation, `config/default.yaml` replaces `config/config.yaml` |
| 5.2.0 | `start_frame`, new-track persistence gate, stationary-track rules |
| 5.1.0 | RF-DETR and YOLO detection backends, offline track stitching, validation tools, TRAIT scoring |
| 5.0.0 | TRAIT classifier, desktop UI, unverified tracks, include/exclude zones |
| 4.0.0 | Previous public release |

See [CHANGELOG.md](CHANGELOG.md) for details and upgrade notes. If you use Polytrack in your research, please cite the software (GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff)) and the relevant paper from the [References](#references) below.

## Contact

If there are any inquiries, please don't hesitate to contact me at Malika DOT Ratnayake AT monash DOT edu.

## References

[1] The YOLOv8 component of this repository was adopted from [Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/).

[2] Ratnayake, M. N., Amarathunga, D. C., Zaman, A., Dyer, A. G., & Dorin, A. (2023). [Spatial monitoring and insect behavioural analysis using computer vision for precision pollination.](https://rdcu.be/c0BsR) International Journal of Computer Vision, 131(3), 591-606.

[3] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Towards computer vision and deep learning facilitated pollination monitoring for agriculture.](https://openaccess.thecvf.com/content/CVPR2021W/AgriVision/html/Ratnayake_Towards_Computer_Vision_and_Deep_Learning_Facilitated_Pollination_Monitoring_for_CVPRW_2021_paper.html) In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (pp. 2921-2930).

[4] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Tracking individual honeybees among wildflower clusters with computer vision-facilitated pollinator monitoring.](https://doi.org/10.1371/journal.pone.0239504) Plos one, 16(2), e0239504.
