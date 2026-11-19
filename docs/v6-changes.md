# Polytrack 6.0 - what changed and how to use it

Everything here follows the gap-analysis report ("Polytrack v5.2 - Gap Analysis and
Proposed Improvements"). Item numbers (1-21), bug ids (B1-B16) and feature ids (N1-N17)
refer to that report. Every new option is **off by default** unless it fixes a bug, so a v5.2
config runs as before apart from the fixes listed under Phase 1.

## Phase 1 - Fix
B1-B15 fixed (see the Phase 1 commit message), plus B16 (FGBG-only runs mislabelled new
tracks as DL hits), found by the golden clip. Item 7: `tests/test_golden_clip.py` runs the real
CLI on a synthetic clip; every run now writes `run_summary.json` (code commit, video/config/model
hashes, frame/DL/wind counters, health flags).

Behaviour changes to be aware of: `insect_tracking.detection_interval` now triggers a periodic DL
sweep; the stationary-track rule fires at DL ratio >= 0.9 (was exactly 1.0); CSV headers no longer
contain spaces; a missing track now coasts along its last velocity (damped 0.9/frame) instead of
sitting still.

## Phase 2 - Measure
- `*_verification_Info.csv` gains `dl_attempts` and `dl_hits`.
- `tools/evaluate_tracking.py --gt gt.txt --tracks <run dir>`: recall, precision, MOTA, IDF1, ID switches, fragmentations.
- `tools/evaluate_visits.py --truth t.csv --pred p.csv`: visit precision/recall, duration bias with limits of agreement, per-flower count error.
- `--record-detections DIR` then `--replay-detections DIR`: record detector output once, re-run tracking from it in seconds.
  Recording runs DL on every frame. Settings that change what a detector sees need a fresh recording.

## Phase 3 - Rescale
- `insect_tracking.reference_width` / `reference_fps`: tune once, run on any camera. Scaled values are written to `config_scaled.yaml`.
- `tools/calibrate.py --config cfg.yaml`: proposes `reference_width`, blob-area limits and `jump_distance` from the detector's own boxes.
- `dl_detection.native_crops`: detect at native resolution on windows around motion and tracks.

## Phase 4 - Harden
`wind_hold_frames`, `stabilise`, `normalise_illumination`, `overlap_use_boxes`, gate-before-solve in the Hungarian
solver, `tools/clean_tracks.py` (duplicate tracks, smoothed paths). Presets: `--preset windy_site | shaky_camera | small_distant_insects`.

## Phase 5 - Verify
- `tools/train_verifier.py --tracks <run dir>`: trains on your Validation labels, reports cross-validated accept / review / reject bands with intervals.
- Validation numbers now carry 95% Wilson intervals; `validation/stats.py` has the stratified sampler for choosing what to label.
- `python -m polytrack.config.lint cfg.yaml` (also run at startup, warnings only).

## Completion pass - remaining items and new features
- **Item 12** finished: wind is called against a learned calm baseline (`wind_baseline_frames`), and in wind mode candidates far from the typical DL-confirmed insect size cannot start tracks (`wind_size_check`).
- **Item 13** finished: every predictor steps by the real frame gap (compressed video). Two-stage association already exists (primary match, then `relink_missing_tracks`).
- **B17** (found while testing N6): `KalmanFilter` / `ExtendedKalmanFilter`, the spellings the schema, Setup screen and site configs use, silently ran ConstantVelocity. They now activate the filters.
- **N1** `dl_detection.motion_input` + `tools/export_motion_dataset.py` (needs a model you train on those images).
- **N2** `mask_geometry.py` measures area/length/width/angle from a mask. No segmentation model ships, so nothing produces masks yet.
- **N3** `generate_hard_negatives` + dataset `manifest.json`.
- **N4** `track_appearance` writes `appearance.npz`; `tools/stitch_tracks.py --w-appearance W` uses it.
- **N5** `patch_flow`: keep a track alive through missed detections by following its pixels; rows are recorded as `flow`.
- **N6** `prediction_method: Switching` (moving vs hovering).
- **N7** is the existing global stitching (`resolve_chains`), now with the appearance term.
- **N8-N11, N17** `tools/export_run.py`; **N12** `tools/flower_phenology.py`; **N9** species vote; **N14** `train_verifier.py --queue`; **N15/N16** `scene_index.csv` and camera flags.

## Final pass
- `online_relink_frames` (item 19, online half): finished tracks are held for that many frames and a track restarting beside one (same species) continues it; the gap becomes missing rows. Off by default; start at 30.
- `new_track_reversal_max` (item 12, direction check): refuses candidates whose steps keep reversing, as swaying foliage does. Off by default; ~0.5 for windy sites.
- **v6.1** `new_track_suppress_scale` (tracking diagnosis item 1): a new candidate is dropped when it lies within `new_track_distance_thresh` + scale x body lengths of a tracked insect, and tracks that missed this frame (up to 10 frames) now count. On site A C1 day 1, 93% of breaks on a labelled insect were a second track starting while the first was alive, about 50 px away, and the 5 px check never saw coasting tracks. Off by default.
- **v6.1** `new_track_activity_applies_to_dl`, `local_activity`, `wind_local` (tracking diagnosis item 3): late starts followed frame-wide activity and wind mode (61% of insects appearing in a wind window started 10+ frames late, 90% when frame activity was 2+). A candidate keeps all its sightings, so a late start means it expired before reaching the raised hit bar. `new_track_activity_applies_to_dl: false` stops the bar applying to confident detector boxes; `local_activity` measures activity per grid cell and applies the cell's figure to motion candidates; `wind_local` lets motion blobs more than one cell from a windy patch start tracks while wind mode is on. All off by default.
- **v6.1** `lowconf_fill`, `trim_trailing_missing` (tracking diagnosis item 4): on site A day 1, 45% of rows inside tracks were coasting rows with no position and every saved CSV ended with about 61 empty rows (33% of all rows). `lowconf_fill` takes a detector box between `detection_confidence_floor` and `detection_confidence` that lies within `lowconf_fill_gate_scale` x the normal gate of a track both detectors missed, and records it as `dl_low` (at most `lowconf_fill_max_frames` in a row). `dl_low` rows count like floor-cleared hits in `dl_confirmed_ratio` and their confidences join the mean/median, but they are never a confirmed detection, never start a track, and are not counted twice. `trim_trailing_missing` drops the empty rows after a track's last detection when it is saved; length, distance and verification are unchanged, TRAIT sees the shorter track. Both off by default. Counters: `lowconf_fill_attempts/fills/capped`, `trailing_rows_trimmed`.
- **v6.1 robustness and cost** (remaining smaller items): `dl_unverified_interval` (the detector ran on 99% of site A frames because any unverified live track asks for it every frame; with N > 1 it runs every Nth frame for that reason alone, and still runs on unexplained motion, lost tracks, wind mode and the sweep; default 1 = v6.0). `slow_frame_warn_seconds` logs a WARNING with a read / tracker / recorder breakdown for any frame slower than that, so a stalled video shows in its own log while running (the site A stalls of 4-19 minutes per frame left no trace). `run_summary.json` gains `seconds_read/track/dl/record`, `slowest_frame_number/seconds`, `slow_frames`, `peak_rss_mb` and a `video_check` block. New preflight `polytrack/video_check.py` runs when a video is opened (first frame, seek near the end) and warns about files that look cut short; `tools/check_videos.py DIR` scans a folder before a batch. Lint now notes a detector NMS IoU of 0 (drops any touching box, can merge two insects on one flower), `lowconf_fill` without the detector, and a missing model file. `lowconf_fill_max_frames` and `online_relink_frames` now scale with `reference_fps` (the latter was missed in v6.0). The end-of-video log no longer says "saved" for a track that was too short to save.
- **v6.1 label transfer** (`tools/transfer_labels.py`, `polytrack/validation/transfer.py`): scores any run against labels made on another run of the same videos, which file-name matching cannot do. Each labelled track is matched to a run's tracks by trajectory (same frame, centres within 30 px, at least 30% of the labelled track's detected frames covered). Per run it reports labelled insects found (any track / verified), not_insects wrongly verified, precision of verified tracks on the labelled part, tracks per insect, start delay, and the verified tracks no label covers (hot-spot cells recurring across 3+ videos listed separately); with two or more runs it adds insects gained and lost against the first. `--queue` writes the unlabelled verified tracks, hot spots first, for review; `--per-video` adds a per-video table. On the site A C1 day-1 runs it reproduces the v5.2 vs v6.0 comparison (verified insects 55.0% vs 85.5% of 422). Recall is of known insects only; insects every run missed need hand-counted clips.
- **v6.1 run logging** (to compare runs afterwards): `run_summary.json` now carries `tracking_settings` (the options in force) and counters for how new tracks start and are lost: `cand_started_*`, `cand_expired_*`, `cand_lost_to_activity_bar_*` (seen often enough for a calm scene, lost to the busy-scene bar), `cand_rejected_reversal_*`, `cand_suppressed_*` and `cand_suppressed_*_by_v61_rule` (only the widened radius caught them), `tracks_born_*` and `tracks_born_*_after_extra_hits`, `wind_episodes`, `wind_longest_episode_frames`, `wind_fallback_attempts/rescues`, `wind_local_blobs_released/held`. Each video also writes `<video>_track_birth.csv` (one row per new track: source, sightings seen vs needed, local and frame activity). Wind mode now logs one INFO line when it switches on and one when it switches off, not one per windy frame. `tools/compare_run_summaries.py A B` sums these across a run's videos and shows which settings differ.
- `verifier_model`: adds `verifier_probability` and `verifier_band` to the verification info. Informational only.
- `tools/compare_runs.py A B`: track counts, verified counts, DL calls per 1,000 frames and path agreement between two runs of one video.
- `tools/register_flowers.py` + `export_run.py --flower-map`: stable flower ids across a site's videos (assumes a fixed camera).
- `tools/export_dataset.py`: insect boxes (`--keep-species` for one class per species), hard negatives, motion-aware copy.
- The `movement_threshold` lint note now says when it is inert (MOG2 at downscale 1); it is not removed because the full-resolution re-check uses it at higher downscale.

## Not done
- N2's mask-producing model and N1's trained detector: they need weights and labels the repo does not have.
- Every accuracy gate that needs real footage or labels: DL calls per 1,000 frames, false tracks per hour, verifier vs TRAIT, and whether `stabilise`, `native_crops`, `patch_flow`, `Switching`, `online_relink_frames` and `new_track_reversal_max` help on your videos. Tests use synthetic clips.
- Adding the new dataset exports to the Validation screen's "Create dataset" dialog (the CLI covers them).
