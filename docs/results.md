# Understanding your results

Everything is in `<output folder>/Polytrack/`.

## The two tables

Both are made again after every run, so keep your own work in a copy with another
name. Times are left empty if the video's frame rate is not known. To make
them yourself: `polytrack export my_project.yaml`.

### visits.csv: one row per stay on a flower

| Column | Meaning |
|---|---|
| `video` | The video, with its sub-folder if there is one |
| `insect` | The insect's track in that video |
| `species` | As named in your settings |
| `confirmed` | `yes` if the insect detector recognised the insect often enough, or you answered *Insect* in the app's Review. An answer of *Unsure* makes it `no` |
| `flower`, `flower_species` | The flower's number in that video, and its species |
| `start_s`, `end_s`, `seconds` | Seconds from the start of the video, and how long the stay lasted |
| `start_time` | Date and time, if the file name contains them (such as `20260512_091530`) |
| `start_frame`, `end_frame` | The same moments as frame numbers |

### summary.csv: one row per video and species

| Column | Meaning |
|---|---|
| `status` | `finished`; `incomplete` (the file could not be read to its end); `not finished`; or `same video as ...` (the same recording is in the results twice; it is counted once). The last two have empty counts |
| `insects`, `insects_unconfirmed` | Number of tracks |
| `visits`, `visits_unconfirmed` | Stays on flowers |
| `visit_seconds` | Total time on flowers, confirmed tracks only |
| `video_minutes` | How much video was tracked, from the start frame on |
| `removed_in_review` | Tracks left out because you answered *Not an insect* in the app's Review |

A video in which nothing was seen still has a row, with zeros. Keep those rows:
"watched and saw nothing" is a result.

## How far to trust the numbers

- **A track is not an individual.** An insect that leaves the picture and comes
  back gets a new track, so `insects` counts appearances.
- **Confirmed or not.** Unconfirmed tracks may be shadows, leaves, or insects the
  detector was unsure about. For most analyses use confirmed rows only, and
  report that you did. With motion detection alone, nothing is
  confirmed until you do it in Review.
- **Visits are provisional in this version.** Flying low over a flower can count
  as a visit, and one visit can be split in two when the insect is lost from
  sight for a moment. Compare a sample of clips with the table before you
  publish, and name the Polytrack version you used.
- **Minutes matter.** Videos differ in length, so compare visits per
  `video_minutes` rather than raw counts.

## Tracks that were joined

When an insect is hidden for a while its track can end, and a new one starts.
Stitching rejoins such tracks: set `stitching: {enabled: true}`, or run
`polytrack stitch my_project.yaml`. The joined tracks go to a `stitched` folder
in each video's folder and the originals are kept. The tables then use the
joined tracks, so each insect is still counted once.

## The files of each video

For each video, Polytrack writes a folder `<output>/Polytrack/<video name>/`
containing:

- **`<video>_<insect_id>.csv`**: one file per saved insect track, with
  `nframe, x, y, flower, insect_area, detection_method, confidence` for every
  frame (plus normalised YOLO box columns if
  `insect_tracking.record_yolo_bbox` is set). Tracks that do not meet the
  verification rules are written to an `unverified/` sub-folder.
- **`<video>_verification_Info.csv`**: one row per saved track with its
  verification result, confidence statistics, length, distance and
  DL-confirmed ratio. The app and the evaluation tools read
  this file.
- **`<video>_flower_tracks.csv`** and **`<video>_flower_positions.csv`**:
  flower species, ids and positions, when flower tracking is on.
- **`run_summary.json`**: Polytrack version, git commit, the settings used,
  run statistics and health warnings. **`config_copy.yaml`** is the config the
  video ran with.
- A trajectory plot of all saved tracks, the annotated output video (if
  `output.save`) and per-insect snapshots (if `output.save_insect_snapshots`).

A `_previous` folder holds earlier results until their replacement is complete.
