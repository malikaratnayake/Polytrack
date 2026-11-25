# Polytrack configuration reference

Generated from `src/polytrack/config/schema.py` - do not hand-edit; regenerate with `python -m polytrack.config.generate --emit-docs`.

Every key below can be set in a Polytrack YAML config (see `config/default.yaml` for an annotated starting point, or `config/example.yaml` for a complete real-world configuration). Fields marked *optional* may be omitted entirely - the code falls back to a documented default.

Every field carries a tier (see `docs/config-ux-plan.md`), which is also what the desktop Setup screen uses to decide how prominently to show it:

- **essential** - a run cannot produce correct results until this is set. Always shown.
- **tuning** - has a sensible default, but is what you legitimately change after looking at your first run's output.
- **expert** - algorithm internals with tuned defaults; changing one without ground truth to measure against usually makes things worse.

## Input & Output

### Folders

- **`directories.source`** _(essential)_ — The video file, or the folder of video files, you want to process.
  (type: `str`; default: `'REPLACE_WITH_INPUT_VIDEO_OR_DIRECTORY'`)
- **`directories.output`** _(essential)_ — Where Polytrack writes everything it produces: the annotated video, the track spreadsheets, and the insect snapshots.
  (type: `str`; default: `'REPLACE_WITH_OUTPUT_DIRECTORY'`)

### Source

- **`source.compressed_video`** _(tuning)_ — Turn on if your videos came out of EcoMotionZip, which drops still frames and records what it removed in a separate CSV. Polytrack needs to know so it can map results back to real recording times. Leave off for ordinary video.
  (type: `bool`; default: `False`)
- **`source.compression_info`** _(tuning)_ — The CSV that came with your compressed video. Required whenever Compressed video is on - without it, the times in your results will be wrong.
  (type: `str`; default: `''`)
- **`source.skip_frames`** _(tuning)_ — Processes only every other frame. Halves processing time and is the right choice for interlaced footage, but fast insects travel twice as far between the frames Polytrack sees.
  (type: `bool`; default: `False`)
- **`source.start_frame`** _(tuning)_ — Begin at this frame instead of at the start of the video, counting from 1. Use it to skip a setup period at the beginning of a recording. 0 and 1 both mean “from the beginning”.
  (type: `int`; default: `0`; range: (0, None))
- **`source.device`** _(essential)_ — Which processor runs the AI detector. “auto” uses a graphics card if one is available and falls back to the CPU otherwise. A CPU run is typically tens of times slower, so set this deliberately if you have a GPU.
  (type: `str`; default: `'auto'`; choices: ['auto', 'cpu', 'cuda:0', 'mps'])

### Output video

- **`output.resolution.0`** _(tuning)_ — Width of the annotated output video, in pixels.
  (type: `int`; default: `1920`; range: (16, None))
- **`output.resolution.1`** _(tuning)_ — Height of the annotated output video, in pixels.
  (type: `int`; default: `1080`; range: (16, None))
- **`output.codec`** _(expert)_ — The video format the annotated output is written in. “mp4v” plays almost everywhere; change this only if your video player refuses the output.
  (type: `str`; default: `'mp4v'`; choices: ['mp4v', 'avc1', 'XVID', 'MJPG'])
- **`output.save`** _(essential)_ — Writes the annotated video, with tracks drawn on it, to the output folder. The track spreadsheets are written either way, so turn this off to save a lot of disk space if you only need the numbers.
  (type: `bool`; default: `True`)
- **`output.show`** _(tuning)_ — Opens a window showing each frame as it is processed. Useful for checking a setup on your own machine. It needs a display, so it will fail or hang on a computing cluster, and it cannot be used with more than one parallel worker.
  (type: `bool`; default: `False`)
- **`output.save_insect_snapshots`** _(tuning)_ — Saves a small cut-out image of every insect so you can check by eye what was detected. Costs disk space, but it is the fastest way to spot a model that is mis-detecting.
  (type: `bool`; default: `True`)
- **`output.log_level`** _(expert)_ — How much detail Polytrack writes to its log. INFO suits normal use; DEBUG is very verbose and mainly useful when reporting a problem.
  (type: `str`; default: `'INFO'`; choices: ['DEBUG', 'INFO', 'WARNING', 'ERROR'])
- **`output.compressed_time_as_filename`** _(expert)_ — Names each saved insect image after its real recording time rather than its frame number. Only meaningful for compressed video.
  (type: `bool`; default: `False`)

## Insect Tracking

### Target classes

- **`insect_tracking.labels`** _(essential)_ — The names of the insect types you want to track, for example “honeybee”. These are your own labels and they appear in the output video and the spreadsheets.
  (type: `list`; default: `['insect']`)
- **`insect_tracking.classes`** _(essential)_ — The number your detection model uses internally for each name above, in the same order. If these do not match your model, nothing will be detected.
  (type: `list`; default: `[0]`)

### Algorithms

- **`insect_tracking.prediction_method`** _(expert)_ — How Polytrack guesses where an insect will be next. ConstantVelocity assumes it carries on the way it was heading and suits most footage. The Kalman options also model acceleration and use the three Kalman settings below. Switching weighs "keeps moving" against "stays put" by how each has been predicting, which suits insects that stop on flowers.
  (type: `list`; default: `['ConstantVelocity']`; choices: ['ConstantVelocity', 'KalmanFilter', 'ExtendedKalmanFilter', 'Switching'])
- **`insect_tracking.assignment_method`** _(expert)_ — How detections are matched to the insects already being tracked, each frame. Hungarian finds the combination with the lowest total error across all insects at once; ABP matches each insect to its nearest detection in turn. Hungarian is more reliable when insects pass close to one another.
  (type: `list`; default: `['HungarianMethod']`; choices: ['HungarianMethod', 'ABP'])

### Detection & tracking

- **`insect_tracking.detection_interval`** _(tuning)_ — How often the AI detector runs a full sweep looking for insects that have just arrived. Between sweeps, insects already being tracked are followed by motion detection, which is far cheaper. Lower = notices arrivals sooner but takes longer to process.
  (type: `int`; default: `300`; range: (1, None))
- **`insect_tracking.reference_width`** _(tuning, optional)_ — The video width, in pixels, that your pixel and area settings were tuned at. Leave unset to use them exactly as written. Set it (for example 1920) and Polytrack rescales every pixel distance, blob area and kernel to each video's own width, so one tuned config works across cameras and resolutions.
  (type: `int`; default: `None`; range: (16, None))
- **`insect_tracking.reference_fps`** _(tuning, optional)_ — The frame rate your frame-count settings (occlusion budgets, expiry times) and per-frame speeds were tuned at. Leave unset to use them as written. Set it and they are converted to each video's own frame rate.
  (type: `float`; default: `None`; range: (0.1, None))
- **`insect_tracking.dl_unverified_interval`** _(expert)_ — While tracks exist that the AI detector has not yet confirmed, the detector normally runs on every frame to try to confirm them. With this above 1 it runs only every Nth frame for that reason alone (it still runs whenever motion detection finds something unexplained or loses a track, in wind mode, and on the periodic sweep). Cuts detector cost on busy footage; confirmation takes proportionally longer.
  (type: `int`; default: `1`; range: (1, None))
- **`insect_tracking.slow_frame_warn_seconds`** _(expert)_ — Writes a warning to the log, with a breakdown by stage, for any frame that takes longer than this many seconds, so a stalled video shows up while it is still running. 0 turns it off.
  (type: `float`; default: `20.0`; range: (0.0, None))
- **`insect_tracking.lowconf_fill`** _(expert)_ — When neither detector confidently sees a tracked insect for a frame, accept a weak AI-detector box (between the confidence floor and the detection confidence) right beside where the insect should be as its position that frame. Rows made this way are recorded as 'dl_low'; they never start tracks and never count as confirmed detections.
  (type: `bool`; default: `False`)
- **`insect_tracking.lowconf_fill_gate_scale`** _(expert)_ — How close a weak box must be to the expected position, as a fraction of the normal detector search distance (which still widens with the insect's speed). Lower = safer, fills fewer gaps.
  (type: `float`; default: `0.6`; range: (0.1, 3.0))
- **`insect_tracking.lowconf_fill_max_frames`** _(expert)_ — The most consecutive frames a track may be carried by weak detections alone, so a string of false boxes cannot keep a lost track alive.
  (type: `int`; default: `15`; range: (1, None))
- **`insect_tracking.trim_trailing_missing`** _(expert)_ — Drops the empty rows a saved track carries after its last detection (the occlusion allowance, about a third of all rows in a typical run). Track length, distance and verification are unchanged.
  (type: `bool`; default: `False`)
- **`insect_tracking.patch_flow`** _(expert)_ — When neither detector sees a tracked insect for a frame, follow the pixels inside its last box to the next frame and keep the track alive from them. Rows made this way are recorded as 'flow' and never count towards verifying a track.
  (type: `bool`; default: `False`)
- **`insect_tracking.patch_flow_max_frames`** _(expert)_ — The most consecutive frames a track may be kept alive by following pixels alone.
  (type: `int`; default: `5`; range: (1, None))
- **`insect_tracking.track_appearance`** _(expert)_ — Saves a small colour signature for each track (appearance.npz) so that the stitching step can avoid joining a dark insect to a pale one, or an insect to a leaf. Cheap: one small histogram every few frames per tracked insect.
  (type: `bool`; default: `False`)
- **`insect_tracking.min_track_length`** _(tuning)_ — Throw away any track shorter than this. Raise it to clear out brief flickers of noise; lower it if you need to record very short visits.
  (type: `int`; default: `10`; range: (1, None))
- **`insect_tracking.online_relink_frames`** _(expert)_ — Hold each finished track for this many frames before saving it. If a new track starts close to where it ended (same species), the two are joined into one path instead of being saved as separate fragments. 0 saves tracks immediately, as before. Costs a short delay before tracks are written; an insect that really left and another that arrived nearby could be wrongly joined, so start small (30 frames).
  (type: `int`; default: `0`; range: (0, None))
- **`insect_tracking.max_occlusions`** _(tuning)_ — How long an insect may vanish - behind a leaf, or simply undetected - before Polytrack gives up and ends the track. Higher = follows insects through longer hidden stretches, at the risk of joining two different insects into one track.
  (type: `int`; default: `60`; range: (0, None))
- **`insect_tracking.max_occlusions_on_flower`** _(expert)_ — The same allowance, but for an insect last seen on a flower, where it is probably feeding and partly hidden. Usually set higher than the general allowance.
  (type: `int`; default: `150`; range: (0, None))
- **`insect_tracking.new_track_distance_thresh`** _(expert)_ — Stops a second track being started right on top of one that already exists. Raise it if single insects are being tracked twice.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.min_blob_area`** _(tuning)_ — The smallest a patch of movement may be, in pixels, to be considered a possible insect. Anything smaller is treated as sensor noise.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.max_blob_area`** _(tuning)_ — The largest a patch of movement may be, in pixels, to be considered a possible insect. Anything larger is treated as a swaying branch or a shadow.
  (type: `int`; default: `8000`; range: (0, None))
- **`insect_tracking.insect_boundary_extension`** _(expert)_ — How much room to leave around an insect when cutting out its picture. 2.5 means the saved snapshot is 2.5 times the detected box, so wings and legs are not clipped.
  (type: `float`; default: `2.5`; range: (1.0, None))
- **`insect_tracking.overlap_use_boxes`** _(expert)_ — When deciding whether a detection is just a second sighting of an insect already being followed, compare the actual detected boxes instead of enlarged circles. The default test treats any overlap of enlarged circles as the same insect, which can swallow a second insect resting right beside the first on one flower. A detection is dropped only when its box overlaps by more than the IoU threshold below (at least 0.2).
  (type: `bool`; default: `False`)
- **`insect_tracking.iou_threshold`** _(expert)_ — How much two detection boxes must overlap before they are treated as the same insect. 0 switches this check off, which is the default and suits most setups.
  (type: `float`; default: `0`; range: (0.0, 1.0))
- **`insect_tracking.jump_distance.0`** _(tuning)_ — The furthest an insect is expected to travel between two frames, in pixels, when the AI detector found it. This is the starting size of the search area; it widens automatically for fast-moving insects. Too small and fast insects are lost, too large and nearby insects get confused with each other.
  (type: `int`; default: `50`; range: (0, None))
- **`insect_tracking.jump_distance.1`** _(expert)_ — The same distance budget, but for insects found by motion detection rather than by the AI detector.
  (type: `int`; default: `50`; range: (0, None))
- **`insect_tracking.record_yolo_bbox`** _(expert)_ — Adds the raw detection box coordinates to the insect spreadsheet, in the format used for training models. Turn on if you plan to reuse these results as training data.
  (type: `bool`; default: `False`)

### Which tracks get saved

- **`insect_tracking.verified_confidence_ratio_threshold`** _(tuning)_ — How sure we must be that a track is a real insect. Each track is a mix of sightings by the AI detector and sightings by motion detection alone; this is the share that must come from the AI detector before the track is marked verified in your results. Higher = fewer, cleaner tracks. Raise it if your output is full of false insects; lower it if real visits are being left unverified.
  (type: `float`; default: `0.25`; range: (0.0, 1.0))
- **`insect_tracking.stationary_verified_max_displacement`** _(tuning)_ — Rejects “insects” that never moved. A track the AI detector was completely confident about, but which travelled less than this many pixels from start to finish, is almost always a leaf or a mark on the lens - it is saved, but not marked verified.
  (type: `float`; default: `6.0`; range: (0.0, None))
- **`insect_tracking.stationary_verified_min_spread`** _(expert)_ — Rejects “insects” that stay in one place, such as a spent flower the AI detector keeps finding. If a track's positions stay within this many pixels of its centre (measured as the 90th percentile, so a few stray points do not count) it is saved, but not marked verified - whatever the AI detector said. 0 turns the rule off. About 5 px on 1080p footage separated static flowers from every labelled insect in the site A data; check your own footage before relying on it.
  (type: `float`; default: `0.0`; range: (0.0, None))
- **`insect_tracking.stationary_verified_spread_window`** _(expert)_ — Makes the static track limit look at stretches of the track instead of the whole track. A track is static only if its positions stay close together in every stretch of this many consecutive detections (about 250 is a good start). This stops a long track that mostly sits still, such as a bee feeding on one flower and then flying off, from being rejected. 0 uses the whole track.
  (type: `int`; default: `0`; range: (0, None))
- **`insect_tracking.trait.enabled`** _(tuning)_ — Scores every saved track on the shape of its path using TRAIT, a separate classifier that recognises insect-like movement. The score is recorded alongside your results for reference and never changes which tracks are kept.
  (type: `bool`; default: `False`)
- **`insect_tracking.trait.threshold`** _(expert)_ — The TRAIT score at or above which a path's shape is called insect-like. The default matches the value TRAIT's own authors tuned.
  (type: `float`; default: `0.53`; range: (0.0, 1.0))
- **`insect_tracking.trait.model_path`** _(expert, optional)_ — Use a different TRAIT scoring model instead of the one bundled with Polytrack. Leave blank unless you have trained your own.
  (type: `str`; default: `None`)
- **`insect_tracking.verifier_model`** _(expert, optional)_ — A track verifier you trained on your own labels (tools/train_verifier.py). Every saved track is then given a probability of being a real insect and a band (accept, review or reject) in the verification info. Recorded for your reference only; it never changes which tracks are kept. Leave blank to skip.
  (type: `str`; default: `None`)

### Following an insect through a gap

- **`insect_tracking.missing_jump_scale`** _(expert)_ — How far to widen the search when an insect disappears for a frame. When a track goes missing, Polytrack looks again over a larger area before giving up. 1.5 means “look 50% further than normal”. Higher = better at following insects through brief occlusions, more likely to jump onto the wrong target.
  (type: `float`; default: `1.5`; range: (0.0, None))
- **`insect_tracking.gate_speed_multiplier`** _(expert)_ — Extra search area given to fast-moving insects. At the default of 2, a bee travelling 10 pixels per frame gets a search area 20 pixels wider than a stationary one. Higher = keeps up with fast fliers, more risk of swapping identities in a crowd.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`insect_tracking.gate_missing_growth_px`** _(expert)_ — How much wider the search area gets for each frame an insect stays missing. Lets a track survive a short disappearance without the search area growing without limit.
  (type: `float`; default: `5.0`; range: (0.0, None))
- **`insect_tracking.gate_missing_growth_cap_frames`** _(expert)_ — After this many missing frames the search area stops growing, so a long-lost track cannot eventually match anything on screen.
  (type: `int`; default: `10`; range: (0, None))
- **`insect_tracking.gate_max_multiplier`** _(expert)_ — A hard ceiling on how far the search area may ever grow, as a multiple of Jump distance. 3 means it can never exceed three times the base distance, however fast or long-missing the insect.
  (type: `float`; default: `3.0`; range: (1.0, None))

### Starting a new track

- **`insect_tracking.new_track_min_hits_dl`** _(tuning)_ — How many separate sightings are needed before a new insect becomes a real track, when the AI detector is the one seeing it. The detector's own confidence has already been checked, so 1 is usually enough.
  (type: `int`; default: `1`; range: (1, None))
- **`insect_tracking.new_track_min_hits_fgbg`** _(tuning)_ — How many separate sightings are needed before something becomes a track when the AI detector never confirmed it - motion alone. Higher = far fewer wind and debris tracks, but very brief real visits are missed. Raise this first if windy footage is producing junk.
  (type: `int`; default: `2`; range: (1, None))
- **`insect_tracking.new_track_activity_hit_growth`** _(expert)_ — Demands extra sightings when the scene is busier than usual, so a gust of wind has to work harder to start a track. Higher = stricter in wind, more likely to miss brief real visits.
  (type: `float`; default: `3.0`; range: (0.0, None))
- **`insect_tracking.new_track_activity_applies_to_dl`** _(expert)_ — When on, a busy scene raises the sightings needed to start a track even for a confident AI-detector box. Off lets a detector box start a track on its normal sightings count, so only motion-only candidates face the busy-scene bar.
  (type: `bool`; default: `True`)
- **`insect_tracking.new_track_reversal_max`** _(expert)_ — Refuses to start a track from motion that keeps doubling back on itself, as a swaying leaf does and a travelling insect does not. This is the largest share of its steps that may reverse direction; 0.5 is a reasonable start for windy sites. 0 switches the check off. Only judged once the candidate has been seen at least four times.
  (type: `float`; default: `0.0`; range: (0.0, 1.0))
- **`insect_tracking.new_track_suppress_scale`** _(expert)_ — Stops a second track starting beside an insect that is already tracked, even one that missed this frame. The distance is the New-track distance plus this many body lengths of the tracked insect, so it follows insect size. 0 keeps the fixed distance only. Try 1.0-1.5 if one insect is being split into several tracks; too high may stop two insects feeding side by side from being tracked separately.
  (type: `float`; default: `0.0`; range: (0.0, 5.0))
- **`insect_tracking.new_track_pending_expiry_frames`** _(expert)_ — How long a possible new insect is remembered while waiting to be seen again. If it is not re-sighted within this many frames it is forgotten.
  (type: `int`; default: `5`; range: (1, None))
- **`insect_tracking.new_track_pending_match_distance`** _(expert, optional)_ — How far away a new sighting may be and still count as the same possible insect. Best left unset: it then follows Jump distance (AI detector), which is tuned to how fast a real insect actually moves. Setting it tighter makes this check select for things that do not move, which is the opposite of what it is for.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.new_track_pending_speed_multiplier`** _(expert)_ — Widens the matching distance above for a possible insect that is itself moving quickly, so a fast arrival keeps matching its own record instead of spawning several duplicates.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`insect_tracking.new_track_pending_max_age_frames`** _(expert, optional)_ — The longest a possible new insect may keep collecting sightings before it is discarded outright, however recently it was last seen. A backstop against something slowly accumulating sightings forever.
  (type: `int`; default: `60`; range: (1, None))
- **`insect_tracking.allow_fgbg_new_tracks`** _(tuning, optional)_ — Whether something seen only by motion detection, and never confirmed by the AI detector, may start a new track at all. Turn off to require AI evidence for every track: the strongest single defence against wind and debris, at the cost of missing insects your model does not recognise.
  (type: `bool`; default: `True`)

### Kalman filter

- **`insect_tracking.kalman_initial_covariance`** _(expert, optional)_ — How unsure the motion predictor is about where a brand-new insect is. Higher = it trusts the first few detections more than its own guess. Only used when Motion prediction is Kalman or EKF.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.kalman_process_noise`** _(expert, optional)_ — How much the motion predictor trusts its own guess rather than the camera. Low = it assumes insects fly smoothly and irons out jitter. High = it follows every detection closely, including noisy ones. Only used when Motion prediction is Kalman or EKF.
  (type: `float`; default: `None`; range: (0.0, None))
- **`insect_tracking.kalman_observation_noise`** _(expert, optional)_ — How much the motion predictor trusts each new detection. Higher = it treats detections as noisy and leans on its own smooth prediction instead. Only used when Motion prediction is Kalman or EKF.
  (type: `float`; default: `None`; range: (0.0, None))

### Starting a new track

- **`insect_tracking.dl_rescue_require_species_match`** _(expert, optional)_ — When a missing insect is picked up again by the AI detector at the widened search area, require the detector to agree it is the same species. Turn off if your model regularly confuses two of your classes but still follows the same physical insect correctly.
  (type: `bool`; default: `True`)
- **`insect_tracking.missing_jump_scale_by_class`** _(expert, optional)_ — Give individual species their own value for Missing rescue scale, listed in the same order as your tracked labels. Lets one fast-flying species get a wider search area without loosening it for everything else. Leave blank to use the same value for all.
  (type: `list`; default: `None`)

### Edge / compressed video

- **`insect_tracking.edge_analysis.edge_pixels`** _(expert)_ — How close to the edge of the frame an insect must be, in pixels, to be treated as a border case. Insects near the edge are handled more carefully because they may be about to leave the scene.
  (type: `int`; default: `40`; range: (0, None))
- **`insect_tracking.edge_analysis.max_edge_occlusions`** _(expert)_ — How long an insect near the frame edge may go missing before its track is ended. Usually shorter than the general allowance, because an insect at the edge has probably flown out of shot.
  (type: `int`; default: `32`; range: (0, None))
- **`insect_tracking.edge_analysis.continious_analysis`** _(expert)_ — Keeps re-examining insects near the frame edge on every frame, rather than only when they are first noticed there.
  (type: `bool`; default: `False`)
- **`insect_tracking.edge_analysis.compressed_video_time_jump`** _(expert)_ — For compressed video: how big a jump in recording time must be before insects near the frame edge are re-examined. Compressed video can skip long still periods, during which an insect at the edge has almost certainly gone.
  (type: `int`; default: `100`; range: (0, None))

### Spatial filtering

- **`insect_tracking.spatial_filtering.use_include_zone`** _(tuning)_ — Only track insects inside a rectangle you choose, ignoring everything outside it. Use it to exclude a busy background such as a path or a neighbouring plot.
  (type: `bool`; default: `False`)
- **`insect_tracking.spatial_filtering.include_zone_coord`** _(tuning)_ — The rectangle to track inside, as two corners in source-video pixels: left, top, then right, bottom.
  (type: `list`; default: `[0, 0, 0, 0]`)
- **`insect_tracking.spatial_filtering.use_exclude_zone`** _(tuning)_ — Ignore insects inside a rectangle you choose. Use it to blank out a single trouble spot - a rustling hedge, a moving shadow - while still tracking everywhere else.
  (type: `bool`; default: `False`)
- **`insect_tracking.spatial_filtering.exclude_zone_coord`** _(tuning)_ — The rectangle to ignore, as two corners in source-video pixels: left, top, then right, bottom.
  (type: `list`; default: `[0, 0, 0, 0]`)

## Detection Models

### Primary detector

- **`insect_tracking.detector_properties.dl_detection.model`** _(essential)_ — The trained AI model file that finds your insects. YOLO models end in .pt, .onnx or .engine; RF-DETR models end in .pth.
  (type: `str`; default: `'REPLACE_WITH_INSECT_MODEL_PATH.pt'`)
- **`insect_tracking.detector_properties.dl_detection.architecture`** _(tuning)_ — Which kind of AI detector the model file is. “auto” works this out from the file extension and is almost always right.
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`insect_tracking.detector_properties.dl_detection.detection_confidence`** _(essential)_ — How sure the AI detector must be before it reports an insect, from 0 to 1. Lower = finds more insects but more false ones. This is the single biggest lever on your results, and the right value differs for every model.
  (type: `list`; default: `[0.2]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.detection_confidence_floor`** _(tuning)_ — The weakest detection Polytrack will even look at; anything below this is thrown away. Kept lower than Detection confidence so that faint repeat sightings can still support a track that has already been confirmed once.
  (type: `list`; default: `[0.05]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.image_size.0`** _(tuning)_ — Width each frame is resized to before the AI detector sees it. Should match what the model was trained at, or detections will be poor.
  (type: `int`; default: `1024`; range: (64, None))
- **`insect_tracking.detector_properties.dl_detection.image_size.1`** _(expert)_ — Height each frame is resized to before the AI detector sees it. Should match what the model was trained at.
  (type: `int`; default: `1024`; range: (64, None))
- **`insect_tracking.detector_properties.dl_detection.use_fp16`** _(tuning)_ — Runs the AI detector at half precision, which is faster and uses less memory on an NVIDIA graphics card. Has no effect on a CPU or an Apple GPU.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.motion_input`** _(expert)_ — Feeds the AI detector the current frame together with how much it changed over the last two frames, instead of the plain colour picture. ONLY turn this on for a model that was trained on such images (see tools/export_motion_dataset.py); an ordinary model will give nonsense. Pair with steady-camera correction.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.native_crops`** _(expert)_ — Also runs the AI detector on full-resolution windows around moving objects and tracked insects, then merges the results. Helps find small or distant insects that shrink to a few pixels when the whole frame is resized for the model. Costs extra detector calls on frames larger than the model's image size; has no effect on smaller frames.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.native_crop_size`** _(expert)_ — Width and height of each full-resolution window.
  (type: `int`; default: `640`; range: (64, None))
- **`insect_tracking.detector_properties.dl_detection.native_crop_max`** _(expert)_ — The most windows examined on one frame. Lower = faster.
  (type: `int`; default: `6`; range: (1, None))
- **`insect_tracking.detector_properties.dl_detection.iou_threshold`** _(expert)_ — How much two overlapping boxes from the AI detector must overlap before the weaker one is dropped as a duplicate. 0 drops any box that touches a stronger one, so two insects side by side can be merged into one; 0.45-0.7 is typical. Applies to YOLO models only - RF-DETR removes its own duplicates and ignores this.
  (type: `float`; default: `0`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.dl_detection.optimize_for_inference`** _(expert)_ — Compiles an RF-DETR model once when it loads, making every later frame faster at the cost of a slower start. Ignored by YOLO models.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.dl_detection.rfdetr_variant`** _(expert, optional)_ — The size of RF-DETR model this file holds. Only needed if loading fails with “Could not infer model class”, which means the file does not record its own size.
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`insect_tracking.detector_properties.dl_detection.class_id_offset`** _(expert, optional)_ — Shifts every class number the model reports by this amount. Some exported models number their classes one higher than expected; set this to 1 if all your detections are being read as the wrong species.
  (type: `int`; default: `0`)

### Secondary verification

- **`insect_tracking.detectors`** _(tuning)_ — Which detection methods run. The AI detector recognises the species you trained it on; motion detection finds anything that moves, which is cheap but easily fooled by wind; second-opinion verification re-checks each new detection with a second model before accepting it. At least one must stay switched on.
  (type: `list`; default: `['dl_detection', 'fgbg_detection']`; choices: ['dl_detection', 'fgbg_detection', 'secondary_verification'])
- **`insect_tracking.detector_properties.secondary_verification.model`** _(tuning)_ — The second AI model used to double-check new detections before they are accepted. Slower, but cuts down on false insects.
  (type: `str`; default: `''`)
- **`insect_tracking.detector_properties.secondary_verification.architecture`** _(expert)_ — Which kind of AI detector the second model file is. “auto” works it out from the file extension.
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`insect_tracking.detector_properties.secondary_verification.detection_confidence`** _(tuning)_ — How sure the second model must be to confirm a detection, from 0 to 1.
  (type: `list`; default: `[0.5]`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.secondary_verification.black_pixel_threshold`** _(expert)_ — Discards cut-outs that are mostly empty black. When an insect is right at the edge of the frame its cut-out is padded with black; above this fraction the second model refuses to judge it. 0.5 rejects anything more than half black.
  (type: `float`; default: `0.5`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.secondary_verification.image_size.0`** _(expert)_ — Width each cut-out is resized to before the second model sees it. Should match what that model was trained at.
  (type: `int`; default: `640`; range: (64, None))
- **`insect_tracking.detector_properties.secondary_verification.image_size.1`** _(expert)_ — Height each cut-out is resized to before the second model sees it. Should match what that model was trained at.
  (type: `int`; default: `640`; range: (64, None))
- **`insect_tracking.detector_properties.secondary_verification.rfdetr_variant`** _(expert, optional)_ — The size of RF-DETR model the second model file holds. Only needed if loading fails.
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`insect_tracking.detector_properties.secondary_verification.class_id_offset`** _(expert, optional)_ — Shifts every class number the second model reports, exactly as for the main detector.
  (type: `int`; default: `0`)

### Motion detection

- **`insect_tracking.detector_properties.fgbg_detection.model`** _(expert)_ — How motion detection separates moving things from the still background. MOG2 learns the background over time and copes with gradual light changes; FrameDifference simply compares consecutive frames, which is faster but noisier.
  (type: `list`; default: `['MOG2']`; choices: ['MOG2', 'FrameDifference'])
- **`insect_tracking.detector_properties.fgbg_detection.movement_threshold`** _(tuning)_ — How much a pixel's brightness must change to count as movement, from 0 to 255. Lower = notices fainter movement, including more noise. Keep it below 127.
  (type: `int`; default: `80`; range: (0, 255))
- **`insect_tracking.detector_properties.fgbg_detection.mog2_history`** _(expert)_ — How many recent frames the background model remembers. Longer = slower to absorb an insect that stops moving into the background, but slower to adapt when lighting changes. Only used by the MOG2 model.
  (type: `int`; default: `100`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.mog2_var_threshold`** _(expert)_ — How far a pixel must differ from the learned background, in squared grey levels, before the background model calls it movement. Lower = more sensitive to faint or low-contrast insects and to noise; higher = steadier in wind and flicker. This is the setting that actually controls sensitivity for the MOG2 model - the Movement threshold above acts on an already-binary result.
  (type: `float`; default: `100.0`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.dilate_kernel_size`** _(expert)_ — Grows each patch of movement by this many pixels, so an insect broken into fragments is joined back into one patch.
  (type: `int`; default: `4`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.warmup_frames`** _(expert)_ — How many frames motion detection watches before it starts reporting anything, so that it has learned what the still background looks like.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.downscale_factor`** _(expert)_ — How much to shrink the frame before looking for movement. Higher = faster, but needs a bigger minimum blob size below to still catch anything - see the Min/max blob area setting. Set to Auto to have Polytrack work out the largest shrink that still finds something as small as your minimum blob size, recalibrated whenever your source resolution or that minimum changes. 1 means no shrinking.
  (type: `int or str`; default: `1`; range: (1, None); choices: ['auto'])
- **`insect_tracking.detector_properties.fgbg_detection.downscale_max`** _(expert)_ — The largest shrink factor Auto is allowed to pick. Higher = lets Auto go faster on footage that can support it; lower = keeps Auto conservative. Rarely worth raising past 3 - a bigger shrink saves little further processing time and starts missing more insects.
  (type: `int`; default: `3`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.downscale_min_height`** _(expert)_ — Auto will never shrink the frame below this many rows, whatever shrink factor the minimum blob size would otherwise allow. Higher = keeps more detail on footage with very small insects, at some cost to speed; lower = allows a more aggressive shrink on tall source video.
  (type: `int`; default: `360`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.downscale_area_tolerance`** _(expert)_ — How exactly Auto must still be able to see your minimum blob size after shrinking, as a multiple of it. Higher = Auto accepts some loss of detection sharpness in exchange for extra speed; 1.0 = the shrunk frame must still resolve the minimum blob size exactly.
  (type: `float`; default: `1.0`; range: (1.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.refine_candidates_full_res`** _(expert)_ — Re-measures every shrunk-frame detection against the original full-resolution picture before accepting it. Keeps positions and sizes accurate however much the frame was shrunk; turning it off is a little faster but reintroduces the size and position blur shrinking causes. Has no effect when Downscale factor is 1.
  (type: `bool`; default: `True`)
- **`insect_tracking.detector_properties.fgbg_detection.refine_roi_padding`** _(expert)_ — How much full-resolution margin is kept around each detection during that double-check, in pixels. Higher = more tolerant of a detection landing slightly off during the shrunk-frame pass, at a small extra cost; lower = faster but may clip a detection whose true position sits near the edge of the margin.
  (type: `int`; default: `16`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.detect_shadows`** _(expert)_ — Asks the background model to label shadows separately. This only has any effect when Movement threshold is 127 or above; below that, shadow pixels already count as movement either way. MOG2 only.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.show`** _(expert)_ — Opens a window showing the raw motion-detection mask. A diagnostic view for working out why wind or shadows are being picked up. Needs a display, so it will fail or hang on a computing cluster.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.clean_detections`** _(tuning)_ — Discards patches of movement that stay in the same place and stay the same size frame after frame - almost always a mark on the lens or a still object, not an insect.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.clean_distance_thresh`** _(expert)_ — How far a patch may drift between frames and still be judged the same still object, in pixels.
  (type: `float`; default: `3.0`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.clean_area_ratio_thresh`** _(expert)_ — How much a patch may change size between frames and still be judged the same still object, as a fraction of its area.
  (type: `float`; default: `0.25`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.max_fgbg_candidates`** _(expert)_ — Above this many patches of movement in a single frame, Polytrack starts dropping the least insect-like rather than trying to consider them all.
  (type: `int`; default: `500`; range: (1, None))

### Windy footage - automatic handling

- **`insect_tracking.detector_properties.fgbg_detection.activity_ema_alpha`** _(expert)_ — How fast Polytrack re-learns what a calm scene looks like. It keeps a running sense of normal background movement so it can spot a gust. Higher = adapts within seconds, so a long steady breeze becomes the new “calm”. Lower = remembers the calm baseline for minutes.
  (type: `float`; default: `0.05`; range: (0.001, 1.0))
- **`insect_tracking.detector_properties.fgbg_detection.activity_gain`** _(expert)_ — How strongly extra movement in the scene tightens the checks for starting a new track. Higher = reacts sharply to a gust; lower = barely reacts at all.
  (type: `float`; default: `40.0`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.activity_scale_cap`** _(expert)_ — A ceiling on how strict that wind reaction may become, however violent the gust.
  (type: `float`; default: `4.0`; range: (1.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.candidate_thin_growth`** _(expert)_ — When there are too many patches of movement, how quickly the minimum size is raised on each pass to thin them out. Higher = thins more aggressively per pass.
  (type: `float`; default: `1.5`; range: (1.01, None))
- **`insect_tracking.detector_properties.fgbg_detection.candidate_thin_max_steps`** _(expert)_ — How many thinning passes to try before simply keeping the largest patches and discarding the rest.
  (type: `int`; default: `5`; range: (1, None))

### Windy footage - strict mode

- **`insect_tracking.detector_properties.fgbg_detection.wind_yolo_only`** _(tuning)_ — In frames that look wind-blown, let the AI detector decide first and accept motion detection only where it closely agrees. Turn on for footage with moving foliage.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.wind_excess_blob_margin`** _(expert)_ — How many more patches of movement than tracked insects a frame must contain before it is even considered windy.
  (type: `int`; default: `5`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_dispersion_grid`** _(expert)_ — The frame is divided into this many squares across and down to measure how spread out the movement is. A finer grid picks up smaller clumps.
  (type: `int`; default: `8`; range: (2, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_min_cell_fraction`** _(tuning)_ — How widely movement must be spread across the whole frame before it is called wind. Higher setting = calls it wind sooner. This is the check for scene-wide sway.
  (type: `float`; default: `0.2`; range: (0.0, 1.0))
- **`insect_tracking.detector_properties.fgbg_detection.wind_cluster_blob_threshold`** _(tuning)_ — How densely movement must pack into one part of the frame before it is called wind. Higher setting = calls it wind sooner. This is the check for a single rustling bush.
  (type: `int`; default: `6`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_fallback_gate_scale`** _(expert)_ — In wind mode, how close a patch of movement must land to where an insect was expected before it is trusted, as a fraction of the normal search area. Higher = more insects kept through gusts, more risk of following blowing foliage. Lower = safer, but loses more tracks.
  (type: `float`; default: `0.5`; range: (0.0, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_hold_frames`** _(expert)_ — Once a frame is called windy, keep treating the next frames as windy for this many frames. Gusts flicker on and off; without a hold, tracking flips between strict and normal mode every few frames and lets blowing foliage in during the gaps. 0 = no hold.
  (type: `int`; default: `10`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_baseline_frames`** _(expert)_ — How many recent frames are used to learn what a calm frame looks like at this site. Wind is only called when the excess movement is above that calm level plus the margin, so a site with constant background shimmer is not stuck in wind mode. 0 = use the margin alone.
  (type: `int`; default: `300`; range: (0, None))
- **`insect_tracking.detector_properties.fgbg_detection.wind_size_check`** _(expert)_ — In wind mode, do not let a patch of movement start a new track if its size is far from that of insects the AI detector has confirmed here (under a quarter or over four times the typical size). Takes effect once 30 insects have been confirmed.
  (type: `bool`; default: `True`)
- **`insect_tracking.detector_properties.fgbg_detection.wind_local`** _(expert)_ — In wind mode, movement in parts of the picture away from the windy patches can still start a new track (it still faces the size check and the sightings requirement). Off keeps the whole picture AI-detector-only while wind mode is on.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.wind_local_cell_blobs`** _(expert)_ — With 'Wind: calm areas keep tracking' on, a grid cell holding this many movement blobs (or sitting beside one that does) counts as a windy patch.
  (type: `int`; default: `3`; range: (1, None))
- **`insect_tracking.detector_properties.fgbg_detection.local_activity`** _(expert)_ — Judges how busy the scene is separately for each part of the picture, so a gust in one corner raises the sightings needed to start a track there and nowhere else. Off uses one figure for the whole frame.
  (type: `bool`; default: `False`)

### Motion detection

- **`insect_tracking.detector_properties.fgbg_detection.stabilise`** _(expert)_ — Measures how far the whole picture has shifted since the first frame and shifts it back before looking for movement, so a camera knocked by wind or a tripod that wobbles does not make every edge look like an insect. Corrects sideways and up-down shifts only.
  (type: `bool`; default: `False`)
- **`insect_tracking.detector_properties.fgbg_detection.normalise_illumination`** _(expert)_ — Scales each frame so its overall brightness stays steady, which stops a cloud passing over or a camera exposure change from lighting up the whole frame as movement. Slow daylight changes are still handled by the background model.
  (type: `bool`; default: `False`)

## Flower Tracking

### Tracking

- **`flower_tracking.track`** _(essential)_ — Find flowers as well as insects, and record which flowers each insect visits. Needs either its own trained flower model or a folder of flower positions you marked by hand. Costs a second model in graphics memory, but it runs rarely, so it adds little to processing time.
  (type: `bool`; default: `False`)
- **`flower_tracking.labels`** _(essential)_ — The names of the flower types you want to find, for example “strawberry”. Each gets its own colour in the output video when there is more than one.
  (type: `list`; default: `['flower']`)
- **`flower_tracking.classes`** _(essential)_ — The number your flower model uses internally for each name above, in the same order.
  (type: `list`; default: `[0]`)
- **`flower_tracking.position_source`** _(tuning)_ — Where flower positions come from. “detection” runs a trained flower model on the video; “annotation” reads positions you marked by hand.
  (type: `str`; default: `'detection'`; choices: ['detection', 'annotation'])
- **`flower_tracking.annotation_directory`** _(tuning)_ — The folder of hand-marked flower position files, used when Position source is set to annotation.
  (type: `str`; default: `''`)
- **`flower_tracking.detector_properties.model`** _(essential)_ — The trained AI model file that finds your flowers. YOLO models end in .pt, .onnx or .engine; RF-DETR models end in .pth.
  (type: `str`; default: `'REPLACE_WITH_FLOWER_MODEL_PATH.pt'`)
- **`flower_tracking.detector_properties.architecture`** _(tuning)_ — Which kind of AI detector the flower model file is. “auto” works it out from the file extension.
  (type: `str`; default: `'auto'`; choices: ['auto', 'yolo', 'rfdetr'])
- **`flower_tracking.detector_properties.rfdetr_variant`** _(expert, optional)_ — The size of RF-DETR model the flower model file holds. Only needed if loading fails.
  (type: `str`; default: `None`; choices: ['nano', 'small', 'medium', 'base', 'large'])
- **`flower_tracking.detector_properties.class_id_offset`** _(expert, optional)_ — Shifts every class number the flower model reports, exactly as for the insect detector.
  (type: `int`; default: `0`)
- **`flower_tracking.detector_properties.detection_confidence`** _(tuning)_ — How sure the flower detector must be before it reports a flower, from 0 to 1.
  (type: `float`; default: `0.1`; range: (0.0, 1.0))
- **`flower_tracking.detection_interval`** _(tuning)_ — How often to look for flowers again. Flowers barely move, so this can be far less frequent than insect detection - the default is roughly every couple of minutes of footage.
  (type: `int`; default: `4000`; range: (1, None))
- **`flower_tracking.detector_properties.image_size.0`** _(tuning)_ — Width each frame is resized to before the flower detector sees it. Should match what the model was trained at.
  (type: `int`; default: `1024`; range: (64, None))
- **`flower_tracking.detector_properties.image_size.1`** _(expert)_ — Height each frame is resized to before the flower detector sees it. Should match what the model was trained at.
  (type: `int`; default: `1024`; range: (64, None))
- **`flower_tracking.detector_properties.use_fp16`** _(expert)_ — Runs the flower detector at half precision, which is faster on an NVIDIA graphics card. Has no effect on a CPU or an Apple GPU.
  (type: `bool`; default: `False`)
- **`flower_tracking.detector_properties.iou_threshold`** _(expert)_ — How much two overlapping flower boxes must overlap before the weaker one is dropped as a duplicate. Applies to YOLO models only.
  (type: `float`; default: `0.95`; range: (0.0, 1.0))
- **`flower_tracking.detector_properties.optimize_for_inference`** _(expert)_ — Compiles an RF-DETR flower model once when it loads, making later frames faster. Ignored by YOLO models.
  (type: `bool`; default: `False`)
- **`flower_tracking.prediction_method`** _(expert)_ — How a flower's position is carried forward between detections. Flowers barely move, so there is only one option.
  (type: `str`; default: `'ConstantVelocity'`; choices: ['ConstantVelocity'])

### Position smoothing

- **`flower_tracking.flower_smoothing_half_life_seconds`** _(expert)_ — How quickly a flower's recorded position follows a new detection. After this many seconds the stored position has moved half way towards the new one. Higher = steadier in wind, slower to follow a flower that really has moved.
  (type: `float`; default: `60.0`; range: (0.0, None))
- **`flower_tracking.match_distance`** _(expert)_ — How far a new detection may be from a known flower and still count as the same flower, for a flower whose size is not yet known.
  (type: `float`; default: `40.0`; range: (0.0, None))
- **`flower_tracking.match_radius_scale`** _(expert)_ — Lets the matching distance above grow with the flower's own size, so large flowers get more room than small ones.
  (type: `float`; default: `2.0`; range: (0.0, None))

### Visit detection

- **`flower_tracking.visit_dwell_open_seconds`** _(tuning)_ — How long an insect must stay within a flower's area before it counts as a visit. Stops an insect that merely passes overhead being recorded as visiting.
  (type: `float`; default: `0.3`; range: (0.0, None))
- **`flower_tracking.visit_dwell_close_seconds`** _(tuning)_ — How long an insect must stay away before a visit is recorded as over. Stops one visit being split in two when tracking flickers.
  (type: `float`; default: `0.5`; range: (0.0, None))

### Shading

- **`flower_tracking.output_shape`** _(tuning)_ — Whether flowers are shaded as circles or as rectangles in the output video.
  (type: `str`; default: `'Circle'`; choices: ['Circle', 'Box'])
- **`flower_tracking.border_extension`** _(tuning)_ — Enlarges each flower's area by this multiple when deciding whether an insect is on it. At 2.5, an insect within 2.5 times the flower's own radius counts as visiting.
  (type: `float`; default: `2.5`; range: (0.1, None))
- **`flower_tracking.mark_insects_on_flower`** _(tuning)_ — Highlights insects in the output video while they are on a flower, so visits are easy to pick out when reviewing.
  (type: `bool`; default: `True`)
- **`flower_tracking.show_border_extension`** _(expert)_ — Draws the enlarged visit area in the output video, not just the flower itself. Useful for checking whether Border extension is set sensibly.
  (type: `bool`; default: `True`)

## Stitching

### General

- **`stitching.enabled`** _(tuning)_ — After tracking finishes, automatically run the track-joining step that reconnects fragments of the same insect's path. Desktop app only - when running from the command line, run tools/stitch_tracks.py yourself.
  (type: `bool`; default: `False`)
- **`stitching.max_gap_frames`** _(tuning)_ — The longest break between two track fragments that is worth trying to bridge. Longer gaps are left as separate tracks.
  (type: `int`; default: `60`; range: (1, None))
- **`stitching.jump_distance`** _(tuning)_ — How far apart two track fragments may be, in pixels, to be joined when there is no gap between them. The allowance grows with the length of the gap and the insect's speed.
  (type: `float`; default: `35`; range: (0.0, None))
- **`stitching.species_strict`** _(tuning)_ — Refuse to join two fragments the AI detector identified as different species. Turn off only if your model regularly confuses two of your classes.
  (type: `bool`; default: `True`)

### Adaptive gate

- **`stitching.gate_speed_multiplier`** _(expert)_ — Extra joining distance allowed per pixel-per-frame of the first fragment's exit speed, so a fast-moving insect can be joined across a wider gap.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`stitching.gate_missing_growth_px`** _(expert)_ — Extra joining distance allowed for each frame of the gap being bridged.
  (type: `float`; default: `5.0`; range: (0.0, None))
- **`stitching.gate_missing_growth_cap_frames`** _(expert)_ — Once the gap is this long, the joining distance stops growing with it.
  (type: `int`; default: `10`; range: (0, None))
- **`stitching.gate_max_multiplier`** _(expert)_ — A hard ceiling on the joining distance, as a multiple of Jump distance.
  (type: `float`; default: `3.0`; range: (1.0, None))

### Plausibility ranking

- **`stitching.heading_max_deg`** _(expert)_ — How sharp a turn an insect is allowed to make across a gap. When joining two fragments, the second must not sit more than this many degrees off the direction the first was travelling. 150° allows almost any turn including a near-reversal; 90° allows only forward-ish continuations.
  (type: `float`; default: `150`; range: (0.0, 180.0))
- **`stitching.w_heading`** _(expert)_ — How strongly a change of direction counts against joining two fragments. This is the main signal used to choose between competing joins. Higher = strongly prefers joins that carry straight on.
  (type: `float`; default: `2.0`; range: (0.0, None))
- **`stitching.w_appearance`** _(expert)_ — How strongly the two fragments needing to look alike counts towards joining them. 0 switches the appearance check off, which is the default.
  (type: `float`; default: `0.0`; range: (0.0, None))
