# Post-processing tools

The scripts in `tools/` work on videos before a run or on the output folders
Polytrack writes. Run one with `polytrack tool <name>`, or from the repository
root with `python tools/<name>.py`; add `--help` for every option. None of them change the
original track files; they write new files or print a report.

Most tools take a **per-video output folder**: the folder
`<output>/Polytrack/<video name>/` that holds the track CSVs and
`<video>_verification_Info.csv`. Tools that take a **run folder** accept a
folder of such per-video folders.

## A typical workflow

1. **Before a batch**: check the videos and calibrate the config.
   ```bash
   python tools/check_videos.py /data/videos
   python tools/calibrate.py --config my_config.yaml --video /data/videos/clip01.mp4
   ```
2. **Run** Polytrack (desktop app or `polytrack --config my_config.yaml`).
3. **Clean up** the tracks: stitch fragments, check for duplicates.
   ```bash
   python tools/stitch_tracks.py /data/out/Polytrack/clip01 --config my_config.yaml
   python tools/analyze_run.py --compare /data/out/Polytrack/clip01 /data/out/Polytrack/clip01/stitched
   ```
4. **Label and evaluate** in the desktop app's Validation screen, or score
   your labels from the command line.
   ```bash
   python tools/evaluate_annotations.py /data/out/Polytrack
   ```
5. **Export** results for analysis. Every run already writes `visits.csv` and
   `summary.csv` for all videos ([explained here](results.md)); `export_run.py`
   adds behaviour, real units and timestamps for one video.
   ```bash
   python tools/export_run.py --tracks /data/out/Polytrack/clip01 --out /data/analysis/clip01 --fps 30
   ```

## Before a run

### `check_videos.py`

```bash
python tools/check_videos.py <video or folder> [...] [--ext .mp4 .avi ...]
```

Opens each video, reads its first frame and a frame near its reported end,
and lists files that are unreadable or possibly truncated. Exit status 1 if
any video cannot be read at all, so it can guard a batch script.

### `calibrate.py`

```bash
python tools/calibrate.py --config my_config.yaml [--video clip.mp4] [--pairs 40] [--device cpu]
```

Runs the config's DL detector on pairs of consecutive frames across a video
and prints a paste-ready `insect_tracking` block with `reference_width`,
`min_blob_area`, `max_blob_area` and `jump_distance`. The values are starting
points; check them on a short run.

## Cleaning up tracks

### `stitch_tracks.py`

```bash
python tools/stitch_tracks.py TRACKS_DIR [--config my_config.yaml] [--out stitched] [--dry-run]
```

When an insect is hidden for longer than `max_occlusions`, its track ends and
it gets a new id when it reappears. This tool links such fragments when their
motion and species agree across the gap, and writes the stitched tracks (same
CSV format) to `TRACKS_DIR/stitched/`, with `stitch_map.csv` recording every
link. Settings come from the config's `stitching:` block; command-line flags
override them. The desktop app runs this automatically when
`stitching.enabled` is on. A folder with several videos is stitched one video at a
time, each into its own `stitched` folder.

### `clean_tracks.py`

```bash
python tools/clean_tracks.py --tracks TRACKS_DIR --out report_dir [--distance 12]
```

Writes `duplicates.csv` (pairs of tracks that follow the same insect, with
which one to keep) and `smoothed/<track>.csv` with smoothed coordinates and a
per-point jitter measure.

## Checking a run

### `analyze_run.py`

```bash
python tools/analyze_run.py TRACKS_DIR
python tools/analyze_run.py --compare BEFORE_DIR AFTER_DIR
```

Summarises a run without labels: track-length distribution, very short
tracks, suspected false positives (short and unverified), flower-visit
segments and flower coverage. `--compare` shows the change between two
folders, for example before and after stitching.

### `compare_runs.py`

```bash
python tools/compare_runs.py RUN_A RUN_B [--names A B] [--distance 15]
```

Compares two runs of the same video (for example two configs): track counts,
verified counts, detector calls per 1,000 frames, and how closely the paths
agree. Agreement shows where the runs differ, not which is right.

## Evaluating against labels or ground truth

### `evaluate_annotations.py`

```bash
python tools/evaluate_annotations.py TRACKS_DIR [--annotations labels.csv] [--min-recall 0.99] [--rank 20]
```

Uses the labels from the Validation screen (default
`TRACKS_DIR/<TRACKS_DIR name>-annotations.csv`) to report precision and recall
of Polytrack's verified flag and the best DL-confirmed-ratio threshold at the
required recall. `--rank N` prints the N most confident tracks without
needing labels.

### `train_verifier.py`

```bash
python tools/train_verifier.py --tracks RUN_DIR [--labels labels.csv] [--model verifier.json] [--score scores.csv] [--queue 50]
```

Trains a small model on your labelled tracks (length, distance, straightness,
DL evidence and more) and reports its cross-validated performance. Every track
is placed in an accept, review or reject band; `--queue N` lists the
unlabelled tracks most worth labelling next. Set
`insect_tracking.verifier_model` to the saved model to use it during
tracking.

### `evaluate_tracking.py`

```bash
python tools/evaluate_tracking.py --gt gt.txt --tracks TRACKS_DIR [--distance 15] [--json out.json]
```

Scores a run against frame-level ground truth in MOTChallenge format (or
`frame,id,x,y` rows): recall, precision, ID switches, fragmentations, MOTA,
IDF1 and mostly-tracked. Matching is by centre distance in pixels.

### `evaluate_visits.py`

```bash
python tools/evaluate_visits.py --truth truth.csv --pred visits.csv [--min-iou 0.3] [--json out.json]
```

Scores predicted flower visits against observed ones. Both files need columns
`flower,start,end`; `export_run.py` writes a suitable `visits.csv`. Reports
precision, recall, duration bias with limits of agreement, and per-flower
count errors.

## Exporting results

### `export_run.py`

```bash
python tools/export_run.py --tracks TRACKS_DIR --out export_dir --fps 30 \
    [--start 2026-05-12T09:15:30] [--mm-per-px 0.8] [--body-length-px 40] [--flower-map flower_map.csv]
```

Writes analysis-ready tables: `visits.csv` (one row per flower visit),
`behaviour.csv` (stationary, slow and fast segments; needs
`--body-length-px`), `tracks_units.csv` (positions and speeds in mm or body
lengths), `mot.txt` (MOTChallenge format) and `tracks_time.csv` (absolute
timestamps; the start time comes from `--start` or the folder name).
`--flower-map` uses site-wide flower ids from `register_flowers.py`.

### `register_flowers.py`

```bash
python tools/register_flowers.py --runs RUN_DIR --out site_registry [--distance 40]
```

Each video numbers its flowers from 1. This matches flowers across all the
videos of one camera position by location and writes `site_flowers.csv` and
`flower_map.csv`, so visit counts can be added up per flower. The camera must
not move between the videos.

### `flower_phenology.py`

```bash
python tools/flower_phenology.py --runs RUN_DIR --out phenology.csv
```

Flower count, mean radius and total flower area per video, in time order,
for runs made with flower tracking on.

## Training data for the detector

### `export_dataset.py`

```bash
python tools/export_dataset.py --tracks RUN_DIR --videos VIDEO_DIR --out dataset \
    [--sample-rate 5] [--keep-species] [--hard-negatives 500] [--motion-out DIR]
```

Builds a YOLO dataset from tracks labelled insect in the Validation screen.
`--keep-species` keeps one class per species, `--hard-negatives N` adds up to
N background images from tracks labelled not an insect, and `manifest.json`
records what went in. Keep some labelled videos out of the dataset to test
the trained model.

### `export_motion_dataset.py`

```bash
python tools/export_motion_dataset.py --dataset dataset --videos VIDEO_DIR --out motion_dataset
```

Converts a YOLO dataset to three-channel motion-aware images (the frame and
the two most recent frame differences). Train on these, then set
`dl_detection.motion_input: true`.
