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

## Not done
Item 12 rolling-quantile wind baseline and size/direction checks; item 13 Kalman filter stepped by true
frame gap and two-stage association; item 19 online re-link beyond the existing one; new features N1-N17
except those named above. None of the accuracy gates that need real footage or labels (DL calls per
1,000 frames, false tracks per hour, verifier vs TRAIT) has been measured - the repo contains none.
