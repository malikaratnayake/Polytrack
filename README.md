<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo.svg" alt="Polytrack" height="110">
  </picture>
</p>

# Polytrack: follow insects to flowers in video

[![Latest release](https://img.shields.io/github/v/release/malikaratnayake/Polytrack)](https://github.com/malikaratnayake/Polytrack/releases)
[![CI](https://github.com/malikaratnayake/Polytrack/actions/workflows/ci.yml/badge.svg)](https://github.com/malikaratnayake/Polytrack/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Polytrack finds and follows insects in outdoor video, and records which flowers they
visit, when, and for how long. Give it a folder of videos and it gives you spreadsheets
for Excel or R.

It works in natural habitats and in crops, with one or many insect species. You can use
it as a **desktop app, with no programming**, or from the **command line** for large
batches and computer clusters. Both give the same results.

![The Check step: the sample video with a tracked insect](docs/images/check.png)

- [What it does](#what-it-does)
- [Installation](#installation)
- [Quick start](#quick-start)
- [What you get](#what-you-get)
- [Detection models](#detection-models)
- [Settings](#settings)
- [Documentation](#documentation)
- [Releases](#releases)
- [Citing Polytrack](#citing-polytrack)
- [Contact](#contact)
- [References](#references)

## What it does

- **Tracks small, fast insects.** Motion detection finds what moves; a recognition model
  (Ultralytics YOLO or [RF-DETR](https://github.com/roboflow/rf-detr)) confirms what is an
  insect, names it, and finds insects that sit still.
- **Records flower visits**, for any number of insect and flower species, in one
  spreadsheet covering all your videos.
- **Lets you check.** You see a short clip before a long run, and play the insects
  Polytrack was unsure about afterwards. Your answers count in the results.
- **Handles field footage**: wind, camera shake, sudden light changes, and small,
  distant insects.
- **Handles many videos**: finished videos are skipped when you start again, several can
  run at once, and each has a record of the version and settings used.
- **Reads compressed video** made with
  [EcoMotionZip](https://github.com/malikaratnayake/EcoMotionZip).

## Installation

You need [Python](https://www.python.org/downloads/) 3.10 or later and
[Git](https://git-scm.com/downloads). Open a terminal (on Windows, PowerShell) and
enter these lines one at a time.

**Mac and Linux**

```bash
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ui]"
```

**Windows**

```powershell
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[ui]"
```

If PowerShell does not allow the `Activate.ps1` line, enter
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

Next time, open a terminal in the `Polytrack` folder and enter only the `activate`
line before you start Polytrack.

<details>
<summary>Other ways to install</summary>

- **Command line only**, for example on a cluster: `pip install -e .`
- **For development**, with pytest and ruff: `pip install -e ".[ui,dev]"`
- **Without installing packages**, for example on a shared cluster module:
  `pip install -r requirements.txt` (plus `requirements-ui.txt` for the app), then
  `python -m polytrack.main` with `PYTHONPATH=src`.
- **A specific release**: see [Releases](#releases).
- **On some Macs** the optional insect/not-insect score (`insect_tracking.trait`) is
  left blank, because `xgboost` does not find the OpenMP library. Everything else works.
  Installing the library with Homebrew is not advised: it can clash with PyTorch's own.

</details>

## Quick start

### With the desktop app

```bash
polytrack-ui
```

Click **Try the sample** for a first result in about a minute, without any files of
your own. Then click **New project** for your videos:

1. **Setup**: three questions about your videos, insects and flowers.
2. **Check**: 20 seconds are tracked, and you say whether it looks right.
3. **Run**: tracks every video. Pause, stop and continue at any time.
4. **Review**: plays the insects Polytrack was unsure about; you say what they are.
5. **Results**: insects, visits by flower and activity over time, each with its clips,
   and spreadsheets to export.

![The Results step](docs/images/results.png)

The [desktop app guide](docs/gui.md) explains every step.

### On the command line

```bash
polytrack init my_project.yaml      # asks where your videos and model are
polytrack check my_project.yaml     # looks for problems before a long run
polytrack run my_project.yaml       # tracks every video, then makes the tables
```

Run the last command again to continue after a stop, or after adding videos: finished
videos are skipped. Project files work in both the app and the command line. See
[all commands and options](docs/command-line.md), and
[running on a cluster](docs/cluster.md).

## What you get

The results folder (`<output>/Polytrack/`) has two tables covering all videos:

- **`visits.csv`**: one row per stay on a flower, with video, insect, species,
  confirmed or not, flower, start, end and duration.
- **`summary.csv`**: confirmed and unconfirmed insects and visits per video and
  species, including videos in which nothing was seen.

Each video also has a folder with the path of every insect, frame by frame.

> **Visit counts are provisional in this version.** An insect that only flies
> over a flower can be counted as a visit, and one visit can be split in two.
> Check a sample against the video before you publish.

[Understanding your results](docs/results.md) explains every column and file. The
[other tools](docs/tools.md) measure accuracy, compare runs, and export to other formats.

## Detection models

The sample needs no model, and Polytrack can follow anything that moves without one. To
tell insects from moving leaves, and one species from another, it needs a recognition
model: a file trained on pictures of your insects. A second model can recognise flowers.

- **Starter model:** a YOLOv8 model for honeybees, hoverflies (syrphids), butterflies and
  moths (Lepidoptera), wasps (vespids) and strawberry flowers can be
  [downloaded here](https://drive.google.com/drive/folders/1yklR4kOtzVzgwknWcgWC7yKiby1JMjBt?usp=sharing).
  It comes with [this article](https://link.springer.com/article/10.1007/s11263-022-01715-4)
  and [dataset](https://doi.org/10.26180/21533760). Other species and places will need
  their own model for good results.
- **Your own model:** see
  [training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/),
  [a YOLOv8 tutorial](https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/) or
  [training RF-DETR](https://github.com/roboflow/rf-detr#training). The app can turn the
  tracks you have reviewed into a training dataset.

## Settings

The defaults and the three setup questions are enough to start. Every setting is in the
app under **Settings**, and in a YAML file that both the app and the command line read:

- a **project file**, made by the app or `polytrack init`, holds only the settings that
  differ from the defaults. Paths in it are relative to the file, so a folder with the
  project file, videos and models can be moved or shared;
- a **complete config** holds every setting, as in earlier versions, which still work.
  `config/default.yaml` is the annotated template.

The [configuration reference](docs/configuration.md) lists every setting, its default and
its range. To find settings that are valid but probably not what you meant, run
`polytrack check my_project.yaml`; to get suggestions from your own video, run
`polytrack tool calibrate --help`.

## Documentation

| Document | Contents |
|---|---|
| [Desktop app guide](docs/gui.md) | First result, every step, shortcuts |
| [Command line](docs/command-line.md) | Every command and option, stopping, exit codes |
| [Understanding your results](docs/results.md) | What the tables and files mean, and how far to trust them |
| [Tools](docs/tools.md) | Evaluation, comparison, export and a typical analysis workflow |
| [Configuration reference](docs/configuration.md) | Every setting |
| [Running on a cluster](docs/cluster.md) | SLURM |
| [Development](docs/development.md) | Code layout, tests, adding a setting |
| [Changelog](CHANGELOG.md) | Changes in each release |

## Releases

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
(up to 6.3.0 this gives the `polytrack` command only; `tools/`, `config/` and the
desktop app's automatic stitching need a clone). To reproduce published results, use the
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
