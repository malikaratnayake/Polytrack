# Polytrack configuration reference

Generated from `src/polytrack/config/schema.py` - do not hand-edit; regenerate with `python -m polytrack.config.generate --emit-docs`.

Every key below can be set in a Polytrack YAML config (see `config/default.yaml` for an annotated starting point, or `config/example.yaml` for a complete real-world configuration). Fields marked *optional* may be omitted entirely - the code falls back to a documented default.

## Input & Output

### Folders

- **`directories.source`** — Path to a video file, or a directory of videos.
  (type: `str`; default: `'REPLACE_WITH_INPUT_VIDEO_OR_DIRECTORY'`)
- **`directories.output`** — Path to write processed output.
  (type: `str`; default: `'REPLACE_WITH_OUTPUT_DIRECTORY'`)

### Source

- **`source.compressed_video`** — Indicates if the input video is compressed (see EcoMotionZip).
  (type: `bool`; default: `False`)
- **`source.compression_info`** _(advanced)_ — Filepath to the compression sidecar CSV, if compressed_video is True.
  (type: `str`; default: `''`)
- **`source.skip_frames`** — Skip and only process odd frames (deinterlaced videos).
  (type: `bool`; default: `False`)
- **`source.start_frame`** — Start processing from this frame number (1-indexed). 0 or 1 = from the beginning.
  (type: `int`; default: `0`; range: (0, None))
- **`source.device`** — "auto" or explicit device string (e.g., "cuda:0", "cpu").
  (type: `str`; default: `'auto'`; choices: ['auto', 'cpu', 'cuda:0', 'mps'])

### Output video

- **`output.resolution.0`** — Width of the output video in pixels.
  (type: `int`; default: `1920`; range: (16, None))
- **`output.resolution.1`** — Height of the output video in pixels.
  (type: `int`; default: `1080`; range: (16, None))
- **`output.codec`** — Codec used for the output video.
  (type: `str`; default: `'mp4v'`; choices: ['mp4v', 'avc1', 'XVID', 'MJPG'])
- **`output.save`** — Save the annotated video output to a file.
  (type: `bool`; default: `True`)
- **`output.show`** — Display the video output during processing.
  (type: `bool`; default: `False`)
- **`output.save_insect_snapshots`** — Save per-insect snapshot images for manual verification.
  (type: `bool`; default: `True`)
- **`output.log_level`** — Console/file logging level (DEBUG, INFO, WARNING, ERROR).
  (type: `str`; default: `'INFO'`; choices: ['DEBUG', 'INFO', 'WARNING', 'ERROR'])
- **`output.compressed_time_as_filename`** _(advanced)_ — Use compressed-video time as filenames for insect detections.
  (type: `bool`; default: `False`)

## Insect Tracking

### Target classes

- **`insect_tracking.labels`** — Human-readable labels for tracked insect classes.
  (type: `list`; default: `['insect']`)
- **`insect_tracking.classes`** — Class IDs corresponding to tracked insect classes.
  (type: `list`; default: `[0]`)

### Algorithms

- **`insect_tracking.prediction_method`** — Algorithm for predicting insect movement.
  (type: `list`; default: `['ConstantVelocity']`; choices: ['ConstantVelocity', 'KalmanFilter', 'ExtendedKalmanFilter'])
- **`insect_tracking.assignment_method`** — Algorithm for assigning detections to tracks.
  (type: `list`; default: `['HungarianMethod']`; choices: ['HungarianMethod', 'ABP'])

### Detection & tracking

- **`insect_tracking.detection_interval`** — Frames between re-evaluating insect positions.
  (type: `int`; default: `300`; range: (1, None))
- **`insect_tracking.min_track_length`** — Minimum frames a track must span to be saved.
  (type: `int`; default: `10`; range: (1, None))
- **`insect_tracking.max_occlusions`** — Max frames an insect can be occluded and still be tracked.
  (type: `int`; default: `60`; range: (0, None))
- **`insect_tracking.max_occlusions_on_flower`** _(advanced)_ — Max frames an insect can be occluded while on a flower.
  (type: `int`; default: `150`; range: (0, None))
- **`insect_tracking.new_track_distance_thresh`** — Suppress new tracks within this distance of an existing one.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.min_blob_area`** — Minimum area (px) for a detected insect blob.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.max_blob_area`** — Maximum area (px) for a detected insect blob.
  (type: `int`; default: `8000`; range: (0, None))
- **`insect_tracking.insect_boundary_extension`** _(advanced)_ — Scale factor to extend the boundary around detected insects.
  (type: `float`; default: `2.5`; range: (1.0, None))
- **`insect_tracking.iou_threshold`** _(advanced)_ — IoU threshold for validating insect detections.
  (type: `float`; default: `0`; range: (0.0, 1.0))
- **`insect_tracking.jump_distance.0`** — Max px an insect moves between frames with AI (DL) detection.
  (type: `int`; default: `50`; range: (0, None))
- **`insect_tracking.jump_distance.1`** _(advanced)_ — Max px an insect moves between frames with foreground (FGBG) detection.
  (type: `int`; default: `50`; range: (0, None))
- **`insect_tracking.record_yolo_bbox`** _(advanced)_ — Also save normalized YOLO-format bbox columns in the insect CSV.
  (type: `bool`; default: `False`)

### Track verification

- **`insect_tracking.verified_confidence_ratio_threshold`** — Fraction of a track's dl+fgbg evidence that must be DL (confidence >= detection_confidence_floor) for it to count as verified, once it has at least one hit at the full detection_confidence gate.
  (type: `float`; default: `0.25`; range: (0.0, 1.0))
- **`insect_tracking.stationary_verified_max_displacement`** — If dl_confirmed_ratio is 1.0 but displacement is below this, save as unverified.
  (type: `float`; default: `6.0`; range: (0.0, None))
- **`insect_tracking.trait.enabled`** — Score every saved track with TRAIT, a trajectory-shape insect classifier (informational only, never affects which tracks are kept).
  (type: `bool`; default: `False`)
- **`insect_tracking.trait.threshold`** _(advanced)_ — Score >= threshold => "insect". Matches TRAIT's own tuned threshold.
  (type: `float`; default: `0.53`; range: (0.0, 1.0))
- **`insect_tracking.trait.model_path`** _(optional, advanced)_ — Path to a TRAIT xgboost model file. Defaults to the bundled model (models/trait/xgboost_prauc.ubj) if unset.
  (type: `str`; default: `None`)

### Adaptive association gate

- **`insect_tracking.missing_jump_scale`** — Multiplier for relaxed association on missing tracks.
  (type: `float`; default: `1.5`; range: (0.0, None))
- **`insect_tracking.gate_speed_multiplier`** — Gate growth per px/frame of a track's last-known speed.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`insect_tracking.gate_missing_growth_px`** — Gate growth per consecutive missing frame.
  (type: `float`; default: `5.0`; range: (0.0, None))
- **`insect_tracking.gate_missing_growth_cap_frames`** — Missing-frame count stops adding to the gate beyond this.
  (type: `int`; default: `10`; range: (0, None))
- **`insect_tracking.gate_max_multiplier`** — Hard ceiling on the adaptive gate, as a multiple of jump_distance.
  (type: `float`; default: `3.0`; range: (1.0, None))

### New-track persistence

- **`insect_tracking.new_track_min_hits_dl`** — Hits required for a DL-sourced candidate (already model-confidence-gated).
  (type: `int`; default: `1`; range: (1, None))
- **`insect_tracking.new_track_min_hits_fgbg`** — Hits required for an FGBG-only candidate.
  (type: `int`; default: `2`; range: (1, None))
- **`insect_tracking.new_track_activity_hit_growth`** — Extra hits required per unit of scene_activity_scale above calm.
  (type: `float`; default: `3.0`; range: (0.0, None))
- **`insect_tracking.new_track_pending_expiry_frames`** — Drop a pending candidate not re-matched within this many frames.
  (type: `int`; default: `5`; range: (1, None))
- **`insect_tracking.new_track_pending_match_distance`** _(optional)_ — Base distance (px) to match a new detection to a pending candidate across frames. Defaults to jump_distance[0] (the DL association budget) if unset - NOT new_track_distance_thresh, which is a much tighter check for suppressing a pending candidate that lands on top of an already-confirmed track. A real insect can move up to jump_distance px/frame, so a tighter default here would make the persistence gate select for stationary debris.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.new_track_pending_speed_multiplier`** _(advanced)_ — Further widens the pending-match gate by a candidate's own observed speed (px/frame) between hits, so a fast-moving candidate keeps matching its own pending entry instead of spawning duplicates.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`insect_tracking.new_track_pending_max_age_frames`** _(optional, advanced)_ — Hard cap (frames since first sighting) on how long a pending candidate may keep accumulating hits before it expires outright, independent of the re-match expiry above.
  (type: `int`; default: `60`; range: (1, None))
- **`insect_tracking.allow_fgbg_new_tracks`** _(optional, advanced)_ — Whether an FGBG-only sighting (no DL evidence at all) may start a new pending candidate. Disable to require every new track to have at least one DL hit.
  (type: `bool`; default: `True`)

### Kalman filter (advanced)

- **`insect_tracking.kalman_initial_covariance`** _(optional, advanced)_ — Starting position uncertainty for a new Kalman/EKF filter.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.kalman_process_noise`** _(optional, advanced)_ — How much the Kalman/EKF filter trusts its own motion model.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.kalman_observation_noise`** _(optional, advanced)_ — How much the Kalman/EKF filter trusts each new detection.
  (type: `float`; default: `None`; range: (0.0, None))

### New-track persistence

- **`insect_tracking.dl_rescue_require_species_match`** _(optional, advanced)_ — When a missing track is rescued by a DL detection at the relaxed missing-track gate, require the detection's class to match the track's own species (see missing_jump_scale_by_class).
  (type: `bool`; default: `True`)
- **`insect_tracking.missing_jump_scale_by_class`** _(optional, advanced)_ — Per-class override of missing_jump_scale, in the same order as insect_tracking.classes - lets one species (e.g. a fast-flying moth) get a wider missing-track rescue gate than the rest without loosening it globally.
  (type: `list`; default: `None`)

### Edge / compressed video

- **`insect_tracking.compressed_video_time_jump`** _(advanced)_ — Time jump after which edge insects are re-evaluated (compressed video).
  (type: `int`; default: `100`; range: (0, None))
- **`insect_tracking.edge_analysis.edge_pixels`** _(advanced)_ — Pixels from the frame edge considered a border case.
  (type: `int`; default: `40`; range: (0, None))
- **`insect_tracking.edge_analysis.max_edge_occlusions`** _(advanced)_ — Max occlusion frames near the frame edge.
  (type: `int`; default: `32`; range: (0, None))
- **`insect_tracking.edge_analysis.continious_analysis`** _(advanced)_ — Enable continuous analysis of edge insects.
  (type: `bool`; default: `False`)
- **`insect_tracking.edge_analysis.compressed_video_time_jump`** _(advanced)_ — Time jump for edge re-evaluation, compressed-video variant.
  (type: `int`; default: `100`; range: (0, None))

### Spatial filtering

- **`insect_tracking.spatial_filtering.use_include_zone`** — Only track insects inside include_zone_coord.
  (type: `bool`; default: `False`)
- **`insect_tracking.spatial_filtering.include_zone_coord`** — x1, y1, x2, y2 in source pixels.
  (type: `list`; default: `[0, 0, 0, 0]`)
- **`insect_tracking.spatial_filtering.use_exclude_zone`** _(advanced)_ — Ignore insects inside exclude_zone_coord.
  (type: `bool`; default: `False`)
- **`insect_tracking.spatial_filtering.exclude_zone_coord`** _(advanced)_ — x1, y1, x2, y2 in source pixels.
  (type: `list`; default: `[0, 0, 0, 0]`)

## Detection Models

### Primary detector

- **`insect_tracking.detector_properties.dl_detection.model`** — Path to the primary insect-detection model (.pt/.onnx/.engine for YOLO, .pth for RF-DETR).
  (type: `str`; default: `'REPLACE_WITH_INSECT_MODEL_PATH.pt'`)
- **`insect_tracking.detector_properties.dl_detection.architecture`** — "auto" (infer from file extension), "yolo", or "rfdetr".
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`insect_tracking.detector_properties.dl_detection.detection_confidence`** — Minimum confidence per tracked class.
  (type: `list`; default: `[0.2]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.detection_confidence_floor`** — Inference floor; below this, detections are discarded.
  (type: `list`; default: `[0.05]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.image_size.0`** — Inference image width.
  (type: `int`; default: `1024`; range: (64, None))
- **`insect_tracking.detector_properties.dl_detection.image_size.1`** _(advanced)_ — Inference image height.
  (type: `int`; default: `1024`; range: (64, None))
- **`insect_tracking.detector_properties.dl_detection.use_fp16`** — Half-precision inference on CUDA-capable GPUs.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.iou_threshold`** _(advanced)_ — NMS IoU threshold. Ultralytics only - RF-DETR does its own set prediction and ignores this.
  (type: `float`; default: `0`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.optimize_for_inference`** — RF-DETR only: trace/compile the model once at load for faster inference. Ignored by the YOLO backend.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.rfdetr_variant`** _(optional)_ — nano/small/medium/base/large - only needed if loading fails with "Could not infer model class..." (this checkpoint's own metadata doesn't say which size it is).
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`insect_tracking.detector_properties.dl_detection.class_id_offset`** _(optional, advanced)_ — Some checkpoints (e.g. Roboflow-exported COCO) come out with every real detection shifted one class id above what `classes:` expects. Set to 1 to compensate; see detection_backends.py's "Class id offset" note.
  (type: `int`; default: `0`)

### Secondary verification

- **`insect_tracking.detectors`** — Insect detection methods to run - any subset of dl_detection, fgbg_detection, secondary_verification. The Setup screen currently only exposes toggling secondary_verification (validate new detections with a 2nd model before confirming them); dl_detection/fgbg_detection are set once here from the template's own on/off choice.
  (type: `list`; default: `['dl_detection', 'fgbg_detection']`; choices: ['dl_detection', 'fgbg_detection', 'secondary_verification'])
- **`insect_tracking.detector_properties.secondary_verification.model`** — Path to the secondary verification model (optional).
  (type: `str`; default: `''`)
- **`insect_tracking.detector_properties.secondary_verification.architecture`** — "auto", "yolo", or "rfdetr".
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`insect_tracking.detector_properties.secondary_verification.detection_confidence`** — Confidence for the primary class.
  (type: `list`; default: `[0.5]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.secondary_verification.black_pixel_threshold`** _(advanced)_ — Fraction of black pixels in a crop above which it's rejected.
  (type: `float`; default: `0.5`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.secondary_verification.image_size.0`** _(advanced)_ — Inference image width.
  (type: `int`; default: `640`; range: (64, None))
- **`insect_tracking.detector_properties.secondary_verification.image_size.1`** _(advanced)_ — Inference image height.
  (type: `int`; default: `640`; range: (64, None))
- **`insect_tracking.detector_properties.secondary_verification.rfdetr_variant`** _(optional)_ — nano/small/medium/base/large.
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`insect_tracking.detector_properties.secondary_verification.class_id_offset`** _(optional, advanced)_ — See the primary detector's class_id_offset note.
  (type: `int`; default: `0`)

### Foreground segmentation

- **`insect_tracking.detector_properties.fgbg_detection.model`** — "MOG2" or "FrameDifference".
  (type: `list`; default: `['MOG2']`; choices: ['MOG2', 'FrameDifference'])
- **`insect_tracking.detector_properties.fgbg_detection.movement_threshold`** — Intensity threshold for motion. Must stay below 127 (see detect_shadows).
  (type: `int`; default: `80`; range: (0, 255))
- **`insect_tracking.detector_properties.fgbg_detection.dilate_kernel_size`** — Kernel size for blob dilation.
  (type: `int`; default: `4`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.warmup_frames`** — MOG2 background warmup.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.downscale_factor`** _(advanced)_ — Downscale the frame before FGBG (1 = no downscale).
  (type: `int`; default: `1`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.detect_shadows`** _(advanced)_ — MOG2 shadow detection. Only meaningful if movement_threshold >= 127 (MOG2's shadow-pixel value) - below that, shadow pixels already pass the threshold as foreground either way, so this just adds cost for no behavioural change.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.show`** _(advanced)_ — Display the raw FGBG mask during processing.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.clean_detections`** _(advanced)_ — Remove FGBG blobs that closely track a previous-frame blob's position/area (likely static noise, not an insect).
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.clean_distance_thresh`** _(advanced)_ — Max centroid drift (px) between frames still counted as the same static blob.
  (type: `float`; default: `3.0`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.clean_area_ratio_thresh`** _(advanced)_ — Max relative area change between frames still counted as the same static blob.
  (type: `float`; default: `0.25`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.max_fgbg_candidates`** _(advanced)_ — Above this candidate count, thin gracefully rather than discarding every FGBG detection for the frame.
  (type: `int`; default: `500`; range: (1, None))

### Wind robustness (adaptive)

- **`insect_tracking.detector_properties.fgbg_detection.activity_ema_alpha`** — How quickly the 'normal' scene-activity baseline adapts (lower = slower-moving baseline).
  (type: `float`; default: `0.05`; range: (0.001, 1.0))
- **`insect_tracking.detector_properties.fgbg_detection.activity_gain`** — Converts activity above baseline into a gate/hit-count multiplier.
  (type: `float`; default: `40.0`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.activity_scale_cap`** — Ceiling on the activity scale factor.
  (type: `float`; default: `4.0`; range: (1.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.candidate_thin_growth`** — Per-step area-threshold growth when thinning excess candidates.
  (type: `float`; default: `1.5`; range: (1.01, None))
- **`insect_tracking.detector_properties.fgbg_detection.candidate_thin_max_steps`** — Max thinning steps before falling back to keep-largest-N.
  (type: `int`; default: `5`; range: (1, None))

### Wind mode (YOLO-first, confident FGBG fallback)

- **`insect_tracking.detector_properties.fgbg_detection.wind_yolo_only`** — Give YOLO first look on a high-clutter frame, with a confidence-gated FGBG fallback.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.wind_excess_blob_margin`** — Wind requires FGBG blob count > tracked insects + this margin.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_dispersion_grid`** — Frame split into an NxN grid to measure how spread out/dense blobs are.
  (type: `int`; default: `8`; range: (2, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_min_cell_fraction`** — Scene-wide: blobs must occupy >= this fraction of grid cells to trigger wind mode.
  (type: `float`; default: `0.2`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.fgbg_detection.wind_cluster_blob_threshold`** — Localized: blobs packed into any single grid cell >= this count triggers wind mode.
  (type: `int`; default: `6`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_fallback_gate_scale`** — FGBG may rescue a YOLO-missed track only within this x the normal FGBG jump gate of its predicted position (tighter = stricter).
  (type: `float`; default: `0.5`; range: (0.0, None))

## Flower Tracking

### Tracking

- **`flower_tracking.track`** — Enable/disable flower tracking.
  (type: `bool`; default: `False`)
- **`flower_tracking.labels`** — One or more flower classes from the detection model.
  (type: `list`; default: `['flower']`)
- **`flower_tracking.classes`** — Class IDs corresponding to flower_tracking.labels, in the same order.
  (type: `list`; default: `[0]`)
- **`flower_tracking.position_source`** — "detection" (YOLO model) or "annotation" (manual YOLO .txt files).
  (type: `str`; default: `'detection'`; choices: ['detection', 'annotation'])
- **`flower_tracking.annotation_directory`** — Directory of YOLO-format .txt annotations (position_source: annotation).
  (type: `str`; default: `''`)
- **`flower_tracking.detector_properties.model`** — Path to the flower-detection model (used when track: True; .pt/.onnx/.engine for YOLO, .pth for RF-DETR).
  (type: `str`; default: `'REPLACE_WITH_FLOWER_MODEL_PATH.pt'`)
- **`flower_tracking.detector_properties.architecture`** — "auto" (infer from file extension), "yolo", or "rfdetr".
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`flower_tracking.detector_properties.rfdetr_variant`** _(optional)_ — nano/small/medium/base/large.
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`flower_tracking.detector_properties.class_id_offset`** _(optional, advanced)_ — See the insect primary detector's class_id_offset note.
  (type: `int`; default: `0`)
- **`flower_tracking.detector_properties.detection_confidence`** — Minimum confidence for valid detections.
  (type: `float`; default: `0.1`; range: (0.0, 1.0))
- **`flower_tracking.detection_interval`** — Frames between flower detection updates.
  (type: `int`; default: `4000`; range: (1, None))
- **`flower_tracking.detector_properties.image_size.0`** — Inference image width.
  (type: `int`; default: `1024`; range: (64, None))
- **`flower_tracking.detector_properties.image_size.1`** _(advanced)_ — Inference image height.
  (type: `int`; default: `1024`; range: (64, None))
- **`flower_tracking.detector_properties.use_fp16`** _(advanced)_ — Half-precision inference on CUDA-capable GPUs.
  (type: `bool`; default: `False`)
- **`flower_tracking.detector_properties.iou_threshold`** _(advanced)_ — NMS IoU threshold. Ultralytics only - RF-DETR ignores this for inference (same-class box merging still runs on either backend's output).
  (type: `float`; default: `0.95`; range: (0.0, 1.0))
- **`flower_tracking.detector_properties.optimize_for_inference`** _(advanced)_ — RF-DETR only: trace/compile the model once at load.
  (type: `bool`; default: `False`)
- **`flower_tracking.prediction_method`** _(advanced)_ — Algorithm for predicting flower position between detections.
  (type: `str`; default: `'ConstantVelocity'`; choices: ['ConstantVelocity'])

### Position smoothing

- **`flower_tracking.flower_smoothing_half_life_seconds`** — Time for a new detection to close half the gap to the smoothed position.
  (type: `float`; default: `60.0`; range: (0.0, None))
- **`flower_tracking.match_distance`** — Minimum association gate for a flower with no recorded radius yet.
  (type: `float`; default: `40.0`; range: (0.0, None))
- **`flower_tracking.match_radius_scale`** — Association gate grows with a flower's own last-known radius.
  (type: `float`; default: `2.0`; range: (0.0, None))

### Visit detection

- **`flower_tracking.visit_dwell_open_seconds`** — Time inside a flower's radius required to confirm a visit.
  (type: `float`; default: `0.3`; range: (0.0, None))
- **`flower_tracking.visit_dwell_close_seconds`** — Time outside a flower's radius required to end a visit.
  (type: `float`; default: `0.5`; range: (0.0, None))

### Shading

- **`flower_tracking.output_shape`** — How flower areas are shaded.
  (type: `str`; default: `'Circle'`; choices: ['Circle', 'Box'])
- **`flower_tracking.border_extension`** — Scale factor to extend flower boundaries.
  (type: `float`; default: `2.5`; range: (0.1, None))
- **`flower_tracking.mark_insects_on_flower`** — Mark insect positions inside flower radius.
  (type: `bool`; default: `True`)
- **`flower_tracking.show_border_extension`** _(advanced)_ — Draw the extended border (not just the flower's own radius) in the output video.
  (type: `bool`; default: `True`)

## Stitching

### General

- **`stitching.enabled`** — When True, the desktop UI (Processing screen) automatically runs tools/stitch_tracks.py after a successful tracking run. Has no effect on the CLI/headless path - main.py never reads this block; run tools/stitch_tracks.py yourself there.
  (type: `bool`; default: `False`)
- **`stitching.max_gap_frames`** — Longest tracklet-to-tracklet gap (frames) worth even considering.
  (type: `int`; default: `60`; range: (1, None))
- **`stitching.jump_distance`** — Base association distance (px, gap of 0 frames).
  (type: `float`; default: `35`; range: (0.0, None))
- **`stitching.species_strict`** — Forbid linking two DL-confirmed tracklets of different species.
  (type: `bool`; default: `True`)

### Adaptive gate

- **`stitching.gate_speed_multiplier`** — Gate growth per px/frame of a tracklet's own exit speed.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`stitching.gate_missing_growth_px`** — Gate growth per frame of the gap being bridged.
  (type: `float`; default: `5.0`; range: (0.0, None))
- **`stitching.gate_missing_growth_cap_frames`** — Gap-length contribution to the gate stops growing beyond this.
  (type: `int`; default: `10`; range: (0, None))
- **`stitching.gate_max_multiplier`** — Hard ceiling on the gate, as a multiple of jump_distance.
  (type: `float`; default: `3.0`; range: (1.0, None))

### Plausibility ranking

- **`stitching.heading_max_deg`** — Hard reject beyond this angle (degrees) between a tracklet's exit heading and the candidate link.
  (type: `float`; default: `150`; range: (0.0, 180.0))
- **`stitching.w_heading`** — Soft per-degree cost weight - the main plausibility ranking signal.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`stitching.w_appearance`** _(advanced)_ — Extra cost weight for an optional appearance/crop-similarity term.
  (type: `float`; default: `0.0`; range: (0.0, None))
