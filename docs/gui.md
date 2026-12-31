# Desktop app guide

The Polytrack desktop app covers the whole workflow in one window: set up a
run, process videos, then review and label the tracks it produced. It runs the
same tracker as the `polytrack` command, so a config made in the app works on
the command line (and on a cluster) unchanged.

- [Install and start](#install-and-start)
- [The window](#the-window)
- [1. Setup](#1-setup)
- [2. Processing](#2-processing)
- [3. Validation](#3-validation)
- [A typical first session](#a-typical-first-session)
- [Troubleshooting](#troubleshooting)

## Install and start

The app needs the `ui` extra, which adds PySide6:

```bash
pip install -e ".[ui]"
polytrack-ui                       # or: python -m polytrack.polytrack_ui
```

In a clone of the repository, your own configs are kept in `config/sites/`;
otherwise in a `Polytrack` folder in your home folder.

## The window

The header bar shows three numbered steps: **① Setup → ② Processing →
③ Validation**. Click a step to move between them. The header also has a
theme switch (**Auto** follows the operating system, or choose **Light** or
**Dark**) and a status pill that shows the source folder and run state.

The app opens on Setup and loads a config automatically. It tries the first
file in `config/sites/` (a git-ignored folder for your own site configs), then
`config/example.yaml`, then `config/default.yaml`.

## 1. Setup

Setup builds the run config: a YAML file with every setting Polytrack uses.
The left rail has five sections:

| Section | What it holds |
|---|---|
| **A · Input & Output** | Source and output folders, skip existing output, parallel workers and GPU IDs, compressed (EcoMotionZip) video, start frame, compute device, output video resolution and codec, saving the annotated video and insect snapshots, live preview, log level |
| **B · Insect Tracking** | The insect species and class ids to track, motion model (Kalman filter, constant velocity and others) and assignment (Hungarian or ABP), distances and occlusion limits, rules for which tracks are saved as verified, how new tracks start, include and exclude zones |
| **C · Detection Models** | Which detectors run (**AI detector**, **Motion detection**, or both), the model file and architecture (YOLO or RF-DETR, or auto-detect), confidence thresholds, optional second-opinion model, native-resolution crops, motion-detection (FGBG) settings, wind handling |
| **D · Flower Tracking** | Whether to track flowers, flower species and classes, flower model, how flowers are matched between detections, visit dwell times |
| **E · Stitching** | Offline reconnection of tracks that an occlusion split in two. When **Stitching enabled** is on, the app stitches the output after each run |

Every field has a one-line description under its name. Hover over the small
**i** after a field name for the full explanation. Fields that have no effect
with the current settings are greyed out, and the description says which
setting turns them on.

### Showing more or fewer fields

Each field belongs to one of three levels:

- **Essential** fields are always shown. A run cannot give correct results
  until these are set (folders, model files, what to track).
- **Tuning** fields have sensible defaults that you may want to change after
  your first run. Each section has a **Tuning options** switch at the top to
  show or hide them.
- **Advanced** fields are algorithm internals. They appear only when **Show
  advanced fields** (bottom of the rail) is on. Changing them without labelled
  data to measure the effect usually makes tracking worse.

### Editing species and classes

In **Insect Tracking** and **Flower Tracking**, the species row shows the
current labels and class ids (for example `bee · class 0`). Click **Edit**
and enter comma-separated labels, then the matching comma-separated class
ids from your detection model.

### Config buttons

The bar at the bottom of Setup shows the loaded file and a **valid** /
**invalid** pill (invalid means required sections are missing).

| Button | What it does |
|---|---|
| **Load config** | Open an existing YAML config |
| **New template** | Create a new config from `config/default.yaml` and save it where you choose (by default in `config/sites/`) |
| **New from preset** | Create a new config from `config/example.yaml`, a file in `config/presets/`, or one of your configs in `config/sites/`. Its tracking settings are copied; then change the folders and model files to your own |
| **Save config** | Write the current settings to the loaded file (or choose a file) |
| **Continue to Processing →** | Start the run with the current settings |

You do not have to save before running: **Continue** runs a temporary copy of
the current settings. Save if you want to keep them or use them on the command
line.

Optional settings you never touched are not written to the saved file, so the
code's own defaults still apply to them.

### Running several videos at once

**Parallel workers** (Input & Output, under Tuning options) processes that many
videos at the same time. The GPU is idle for much of each video, so 2 to 4
workers on one GPU usually raises throughput almost proportionally. Enter
**GPU IDs** (for example `0,1`, an advanced field) to spread workers over
several GPUs. With more than one worker the live preview is turned off, and
the app warns you if **Show preview** or the FGBG debug window is on.

## 2. Processing

**Continue to Processing** starts the run and switches to this screen.

- **Stat cards** show whole-job progress, videos completed, throughput (frames
  per second), saved tracks and estimated time remaining.
- **Job queue** lists every video with its own progress bar and state
  (queued, running, done, skipped, incomplete, failed, stopped or not started).
  Hover over a video for the reason and any warnings. *Incomplete* means the
  file could not be read to its end; the part that could be read was tracked.
- **Preview** shows the annotated frames as they are produced, when **Show
  preview** is on in Setup and only one worker is used.
- **Console** shows Polytrack's live output and the log level in use.

Controls:

| Button | What it does |
|---|---|
| **❚❚ Pause / ▶ Resume** | Suspend and continue the run |
| **■ Stop** | Stop the whole batch: tracks found so far are saved and the output video is closed. This can take a moment; the button then reads **■ End now**, which ends the run without saving |
| **Validation →** | Go to Validation to review the output |

When the run ends, `visits.csv` and `summary.csv` for all videos are in the output
folder's `Polytrack` folder; see [Understanding your results](results.md). If
**Stitching enabled** is on, split tracks are rejoined first (not when you stopped
the run). They go to a `stitched` folder in each video's folder, and the original
tracks are not changed.

To resume a stopped batch, turn on **Skip existing output** in Setup and
continue again. Videos with a complete output are skipped; interrupted ones
are processed again.

## 3. Validation

Validation lets you check the tracks a run produced, label them, and use the
labels to tune the config.

### Loading tracks

At the top, **Tracks** is the run's output folder and **Videos** is the folder
with the source videos. Both are filled in from the current config the first
time you open the screen. Click **↻ Reload** after changing either. The status
pill shows how many tracks are labelled.

### Reviewing the queue

The **Queue** lists every saved track. **Sort** orders it by:

- **Confidence**: most confident tracks first (the default);
- **Uncertain**: tracks closest to the decision threshold first, which are the
  most useful to label;
- **Random**: a random order, for an unbiased sample.

**Track filters** show or hide tracks by evidence: **DL verified**, **DL
unverified** and **FGBG only** (found by motion detection alone).

Select a track to play it. **Playback** shows a cropped clip around the insect
with its path drawn on top; use **▶ Play** and the speed buttons (0.25x to 2x).
The **Track** panel shows the track's combined confidence, DL confidence (mean
and median), number of DL detections, DL-confirmed ratio, length and category.

### Labelling

| Action | Button | Keys |
|---|---|---|
| Label as insect | **🐝 Insect** | J or 1 |
| Label as not an insect | **✕ Not insect** | L or 2 |
| Undo the last label | **↶ Undo** | Ctrl+Z |
| Play or pause | **▶ Play** | Space |
| Previous / next track | | ← / → |

Labels are saved immediately to `<tracks folder>/<tracks folder name>-annotations.csv`,
so you can close the app and continue later.

If you process the videos again, your labels are matched to the new tracks by
where and when each insect first appears, not by file name. A label that fits no
new track is kept in the labels file but not used, and the app tells you how
many there are.

### Evaluate & tune

After labelling some tracks (a few dozen of each kind is a useful start),
click **Evaluate & tune →**. The report shows how well Polytrack's own
signals (the verified flag and the DL-confirmed ratio) agree with your labels:
precision, recall and the best threshold at the required recall.

Below the report, **Proposed config changes** lists suggested settings, such
as a new verification threshold or blob-area limits, each with its current
value, proposed value and reason. Tick the ones you want and click **Apply
selected →**. They are written into the config in Setup; go back to Setup and
**Save config** to keep them, then run again.

The same evaluation is available on the command line:

```bash
python tools/evaluate_annotations.py <tracks folder>
```

### Create a training dataset

**Create dataset →** exports the labelled insect tracks as a YOLO training
dataset: images of sampled frames plus label files with one box per insect.
Choose an output folder and a sampling rate (**Sample every N frames**), then
click **Generate →**. Use it to retrain the detector on footage from your own
site. Keep some labelled videos out of the dataset to test the new model.
`tools/export_dataset.py` does the same from the command line and can also add
background images from tracks labelled not an insect.

## A typical first session

1. Start `polytrack-ui`. Click **New from preset**, choose
   `Example`, and save it as `config/sites/my_site.yaml`.
2. In **Input & Output**, set **Source folder** to a folder with a few short
   videos and **Output folder** to an empty folder.
3. In **Detection Models**, set the insect **Model file**. In **Insect
   Tracking** click **Edit** and enter your model's insect labels and class
   ids. Turn off **Track flowers** in **Flower Tracking** unless you have a
   flower model.
4. **Save config**, then **Continue to Processing**. Watch the console for
   warnings.
5. Open **Validation**, label 50 to 100 tracks, and run **Evaluate & tune**.
   Apply the proposals you agree with, save, and process the full dataset,
   from the app or with `polytrack --config config/sites/my_site.yaml`.

## Troubleshooting

- **The app does not start / `No module named PySide6`**: install the UI
  extra with `pip install -e ".[ui]"`.
- **On Linux, Qt reports a missing platform plugin**: install the system
  libraries Qt needs (for example `libegl1` and `libgl1` on Ubuntu).
- **The run stops at once with a config error**: the console lists every
  problem found (missing model file, mistyped key, invalid value). Fix them in
  Setup, or check the file with `python -m polytrack.config.lint <config>`.
- **No preview**: turn on **Show preview** in Input & Output and use one
  worker.
- **Videos are skipped**: their output folder already holds a finished run.
  Turn off **Skip existing output** to process them again (the old output is
  replaced once the new one is complete).
- **"holds the results of a different video"**: two recordings have the same
  file name, which happens when cameras restart their numbering. Use a separate
  output folder for each camera or card.
- **"contains the results of another video"**: a video and a folder of videos
  share a name. Rename one of them, or use another output folder.
- **"another Polytrack run is processing this video"**: wait for that run, or
  stop it. The message names a file to delete if you are sure none is running.
- **Validation shows no tracks**: check that **Tracks** points at the output
  folder that holds the `*_verification_Info.csv` files, then **Reload**.
