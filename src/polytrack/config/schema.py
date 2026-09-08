"""
schema.py
=========
Single source of truth for every Polytrack config key: path, type, default,
optional-ness, valid range/choices, and UI placement (section/group/label/
help/widget hint).

Why this exists (see docs/refactor-plan.md phase 4): before this module,
the config's surface was defined in three places that drifted independently
- config/default.yaml (the template), a scatter of `getattr(config, "x",
default)` calls through the tracker/recorder/detector modules, and the
Setup screen's hand-written `_add()` calls. A key could land in any one or
two of those without the third ever finding out - concretely, four tuning
parameters added alongside config/example.yaml (allow_fgbg_new_tracks,
dl_rescue_require_species_match, missing_jump_scale_by_class,
new_track_pending_max_age_frames) reached the code and a config file but
never the template or the UI.

This module is that source of truth. Three things are derived from it,
not hand-maintained against it:
  - config/default.yaml is generated from SCHEMA (`python -m
    polytrack.config.schema --emit-template`) - see generate.py.
  - validate_config() (see loader.py) checks every configured key against
    its declared type/range/choices and flags unknown keys, instead of the
    previous ad-hoc `if` chain in main.py.
  - The Setup screen's field list (see docs/refactor-plan.md phase 5) is
    cross-checked against SCHEMA by tests/test_config_schema.py, so a new
    `getattr(config, ...)` read with no matching Field fails the suite
    immediately instead of silently shipping undocumented and unreachable
    from the UI.

`optional=True` is the fix for a live bug this schema audit found (see
docs/refactor-plan.md §3.3): the old Setup screen wrote every bound
widget's value into the saved config unconditionally, so opening a config
that correctly omitted an optional key (e.g. new_track_pending_match_
distance, meant to default to jump_distance[0] when unset) and pressing
Save would materialise that widget's constructor default instead - 5 of 6
site configs picked up new_track_pending_match_distance: 5 this way, a
value 7-14x tighter than the tuned default the code falls back to. A field
marked optional=True must never be written by the UI unless the user
actually changed it from the value the config was loaded with.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dc_field
from typing import Any


@dataclass(frozen=True)
class Field:
    """One config key.

    path: dotted-path tuple into the YAML tree, e.g.
        ("insect_tracking", "verified_confidence_ratio_threshold").
        An int element addresses a list index, e.g.
        ("output", "resolution", 0).
    type: the Python type the value must be (bool/int/float/str/list).
    default: value used to (a) render config/default.yaml when the field
        is not optional, and (b) fall back to in validate()/get() helpers.
        For optional fields this is the code's own fallback (documentation
        only) - default.yaml renders these commented out.
    optional: if True, this key may legitimately be absent from a config
        file (the code has its own fallback via getattr). The UI must
        never write it unless the user changed it. default.yaml renders
        it as a commented-out example line, matching the pre-existing
        kalman_*/new_track_pending_match_distance convention.
    advanced: hint for the UI - render behind an "Advanced" disclosure
        rather than in the main flow of its group.
    value_range: inclusive (lo, hi) for numeric validation, or None.
    choices: allowed literal values for validation (segmented/enum-style
        fields), or None if unconstrained.
    widget: documentation hint for which control kind this maps to in the
        existing uikit.py vocabulary (Stepper/Slider/Segmented/
        ToggleSwitch/PathPicker) - see docs/refactor-plan.md phase 5 for
        why this schema doesn't drive a fully generic renderer.
    """

    path: tuple[str | int, ...]
    type: type
    default: Any
    label: str
    help: str
    section: str
    group: str = ""
    optional: bool = False
    advanced: bool = False
    value_range: tuple[float, float] | None = None
    choices: tuple[Any, ...] | None = None
    widget: str = "num"
    widget_opts: dict = _dc_field(default_factory=dict)

    @property
    def dotted(self) -> str:
        return ".".join(str(p) for p in self.path)


# ---------------------------------------------------------------------------
# Sections, in Setup-screen rail order. "Stitching" is new (§3.5 / phase 6);
# the other four match RAIL_SECTIONS in polytrack_ui.py exactly.
# ---------------------------------------------------------------------------
SEC_IO = "Input & Output"
SEC_INSECT = "Insect Tracking"
SEC_MODELS = "Detection Models"
SEC_FLOWER = "Flower Tracking"
SEC_STITCH = "Stitching"


SCHEMA: tuple[Field, ...] = (

    # =========================================================== Input & Output
    Field(("directories", "source"), str, "REPLACE_WITH_INPUT_VIDEO_OR_DIRECTORY",
          "Source folder", "Path to a video file, or a directory of videos.",
          SEC_IO, "Folders", widget="path", widget_opts={"kind": "dir"}),
    Field(("directories", "output"), str, "REPLACE_WITH_OUTPUT_DIRECTORY",
          "Output folder", "Path to write processed output.",
          SEC_IO, "Folders", widget="path", widget_opts={"kind": "dir"}),

    Field(("source", "compressed_video"), bool, False,
          "Compressed video", "Indicates if the input video is compressed (see EcoMotionZip).",
          SEC_IO, "Source", widget="bool"),
    Field(("source", "compression_info"), str, "", "Compression info CSV",
          "Filepath to the compression sidecar CSV, if compressed_video is True.",
          SEC_IO, "Source", advanced=True, widget="path", widget_opts={"kind": "file"}),
    Field(("source", "skip_frames"), bool, False,
          "Skip frames", "Skip and only process odd frames (deinterlaced videos).",
          SEC_IO, "Source", widget="bool"),
    Field(("source", "start_frame"), int, 0,
          "Start frame",
          "Start processing from this frame number (1-indexed). 0 or 1 = from the beginning.",
          SEC_IO, "Source", value_range=(0, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("source", "device"), str, "auto",
          "Compute device", '"auto" or explicit device string (e.g., "cuda:0", "cpu").',
          SEC_IO, "Source", choices=("auto", "cpu", "cuda:0", "mps"), widget="seg"),

    Field(("output", "resolution", 0), int, 1920, "Resolution width",
          "Width of the output video in pixels.", SEC_IO, "Output video",
          value_range=(16, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("output", "resolution", 1), int, 1080, "Resolution height",
          "Height of the output video in pixels.", SEC_IO, "Output video",
          value_range=(16, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("output", "codec"), str, "mp4v", "Codec", "Codec used for the output video.",
          SEC_IO, "Output video", choices=("mp4v", "avc1", "XVID", "MJPG"), widget="seg"),
    Field(("output", "save"), bool, True, "Save output video",
          "Save the annotated video output to a file.", SEC_IO, "Output video", widget="bool"),
    Field(("output", "show"), bool, False, "Show preview",
          "Display the video output during processing.", SEC_IO, "Output video", widget="bool"),
    Field(("output", "save_insect_snapshots"), bool, True, "Save insect snapshots",
          "Save per-insect snapshot images for manual verification.",
          SEC_IO, "Output video", widget="bool"),
    Field(("output", "log_level"), str, "INFO", "Log level",
          "Console/file logging level (DEBUG, INFO, WARNING, ERROR).",
          SEC_IO, "Output video", choices=("DEBUG", "INFO", "WARNING", "ERROR"), widget="seg"),
    Field(("output", "compressed_time_as_filename"), bool, False,
          "Compressed time as filename",
          "Use compressed-video time as filenames for insect detections.",
          SEC_IO, "Output video", advanced=True, widget="bool"),

    # ========================================================= Insect Tracking
    Field(("insect_tracking", "labels"), list, ["insect"], "Tracked labels",
          "Human-readable labels for tracked insect classes.",
          SEC_INSECT, "Target classes", widget="tags"),
    Field(("insect_tracking", "classes"), list, [0], "Tracked class IDs",
          "Class IDs corresponding to tracked insect classes.",
          SEC_INSECT, "Target classes", widget="tags"),

    Field(("insect_tracking", "prediction_method"), list, ["ConstantVelocity"],
          "Motion prediction", "Algorithm for predicting insect movement.",
          SEC_INSECT, "Algorithms",
          choices=("ConstantVelocity", "KalmanFilter", "ExtendedKalmanFilter"),
          widget="seg_map_list"),
    Field(("insect_tracking", "assignment_method"), list, ["HungarianMethod"],
          "Track assignment", "Algorithm for assigning detections to tracks.",
          SEC_INSECT, "Algorithms", choices=("HungarianMethod", "ABP"), widget="seg_map_list"),

    Field(("insect_tracking", "detection_interval"), int, 300, "Detection interval",
          "Frames between re-evaluating insect positions.", SEC_INSECT, "Detection & tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "min_track_length"), int, 10, "Min track length",
          "Minimum frames a track must span to be saved.", SEC_INSECT, "Detection & tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "max_occlusions"), int, 60, "Max occlusions",
          "Max frames an insect can be occluded and still be tracked.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "max_occlusions_on_flower"), int, 150, "Max occlusions on flower",
          "Max frames an insect can be occluded while on a flower.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), advanced=True,
          widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "new_track_distance_thresh"), int, 5, "New-track distance",
          "Suppress new tracks within this distance of an existing one.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "min_blob_area"), int, 5, "Min blob area",
          "Minimum area (px) for a detected insect blob.", SEC_INSECT, "Detection & tracking",
          value_range=(0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "max_blob_area"), int, 8000, "Max blob area",
          "Maximum area (px) for a detected insect blob.", SEC_INSECT, "Detection & tracking",
          value_range=(0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "insect_boundary_extension"), float, 2.5, "Boundary extension",
          "Scale factor to extend the boundary around detected insects.",
          SEC_INSECT, "Detection & tracking", value_range=(1.0, None), advanced=True, widget="num"),
    Field(("insect_tracking", "iou_threshold"), float, 0, "IoU threshold",
          "IoU threshold for validating insect detections.",
          SEC_INSECT, "Detection & tracking", value_range=(0.0, 1.0), advanced=True, widget="num"),
    Field(("insect_tracking", "jump_distance", 0), int, 50, "Jump distance (DL)",
          "Max px an insect moves between frames with AI (DL) detection.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num_index",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "jump_distance", 1), int, 50, "Jump distance (FGBG)",
          "Max px an insect moves between frames with foreground (FGBG) detection.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), advanced=True,
          widget="num_index", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "record_yolo_bbox"), bool, False, "Record YOLO bbox",
          "Also save normalized YOLO-format bbox columns in the insect CSV.",
          SEC_INSECT, "Detection & tracking", advanced=True, widget="bool"),

    Field(("insect_tracking", "verified_confidence_ratio_threshold"), float, 0.25,
          "Verified confidence ratio",
          "Fraction of a track's dl+fgbg evidence that must be DL (confidence >= "
          "detection_confidence_floor) for it to count as verified, once it has at "
          "least one hit at the full detection_confidence gate.",
          SEC_INSECT, "Track verification", value_range=(0.0, 1.0), widget="num"),
    Field(("insect_tracking", "stationary_verified_max_displacement"), float, 6.0,
          "Stationary verified limit",
          "If dl_confirmed_ratio is 1.0 but displacement is below this, save as unverified.",
          SEC_INSECT, "Track verification", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "trait", "enabled"), bool, False, "Enable TRAIT scoring",
          "Score every saved track with TRAIT, a trajectory-shape insect classifier "
          "(informational only, never affects which tracks are kept).",
          SEC_INSECT, "Track verification", widget="bool"),
    Field(("insect_tracking", "trait", "threshold"), float, 0.53, "TRAIT threshold",
          "Score >= threshold => \"insect\". Matches TRAIT's own tuned threshold.",
          SEC_INSECT, "Track verification", value_range=(0.0, 1.0), advanced=True, widget="num"),
    Field(("insect_tracking", "trait", "model_path"), str, None, "TRAIT model path",
          "Path to a TRAIT xgboost model file. Defaults to the bundled model "
          "(models/trait/xgboost_prauc.ubj) if unset.",
          SEC_INSECT, "Track verification", optional=True, advanced=True, widget="path",
          widget_opts={"kind": "file"}),

    Field(("insect_tracking", "missing_jump_scale"), float, 1.5, "Missing rescue scale",
          "Multiplier for relaxed association on missing tracks.",
          SEC_INSECT, "Adaptive association gate", value_range=(0.0, None), widget="num"),
    Field(("insect_tracking", "gate_speed_multiplier"), float, 2.0, "Speed multiplier",
          "Gate growth per px/frame of a track's last-known speed.",
          SEC_INSECT, "Adaptive association gate", value_range=(0.0, None), widget="num"),
    Field(("insect_tracking", "gate_missing_growth_px"), float, 5.0, "Missing-frame growth",
          "Gate growth per consecutive missing frame.",
          SEC_INSECT, "Adaptive association gate", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "gate_missing_growth_cap_frames"), int, 10, "Growth cap",
          "Missing-frame count stops adding to the gate beyond this.",
          SEC_INSECT, "Adaptive association gate", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "gate_max_multiplier"), float, 3.0, "Gate ceiling",
          "Hard ceiling on the adaptive gate, as a multiple of jump_distance.",
          SEC_INSECT, "Adaptive association gate", value_range=(1.0, None), widget="num"),

    Field(("insect_tracking", "new_track_min_hits_dl"), int, 1, "DL hits required",
          "Hits required for a DL-sourced candidate (already model-confidence-gated).",
          SEC_INSECT, "New-track persistence", value_range=(1, None), widget="num",
          widget_opts={"unit": "hits"}),
    Field(("insect_tracking", "new_track_min_hits_fgbg"), int, 2, "FGBG hits required",
          "Hits required for an FGBG-only candidate.",
          SEC_INSECT, "New-track persistence", value_range=(1, None), widget="num",
          widget_opts={"unit": "hits"}),
    Field(("insect_tracking", "new_track_activity_hit_growth"), float, 3.0, "Activity hit growth",
          "Extra hits required per unit of scene_activity_scale above calm.",
          SEC_INSECT, "New-track persistence", value_range=(0.0, None), widget="num"),
    Field(("insect_tracking", "new_track_pending_expiry_frames"), int, 5, "Pending expiry",
          "Drop a pending candidate not re-matched within this many frames.",
          SEC_INSECT, "New-track persistence", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "new_track_pending_match_distance"), float, None,
          "Pending match distance",
          "Base distance (px) to match a new detection to a pending candidate across "
          "frames. Defaults to jump_distance[0] (the DL association budget) if unset - "
          "NOT new_track_distance_thresh, which is a much tighter check for suppressing "
          "a pending candidate that lands on top of an already-confirmed track. A real "
          "insect can move up to jump_distance px/frame, so a tighter default here would "
          "make the persistence gate select for stationary debris.",
          SEC_INSECT, "New-track persistence", optional=True, value_range=(0.0, None),
          widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "new_track_pending_speed_multiplier"), float, 2.0,
          "Pending speed multiplier",
          "Further widens the pending-match gate by a candidate's own observed speed "
          "(px/frame) between hits, so a fast-moving candidate keeps matching its own "
          "pending entry instead of spawning duplicates.",
          SEC_INSECT, "New-track persistence", value_range=(0.0, None), advanced=True, widget="num"),
    Field(("insect_tracking", "new_track_pending_max_age_frames"), int, 60,
          "Pending max age",
          "Hard cap (frames since first sighting) on how long a pending candidate may "
          "keep accumulating hits before it expires outright, independent of the "
          "re-match expiry above.",
          SEC_INSECT, "New-track persistence", optional=True, value_range=(1, None),
          advanced=True, widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "allow_fgbg_new_tracks"), bool, True, "Allow FGBG new tracks",
          "Whether an FGBG-only sighting (no DL evidence at all) may start a new pending "
          "candidate. Disable to require every new track to have at least one DL hit.",
          SEC_INSECT, "New-track persistence", optional=True, advanced=True, widget="bool"),

    Field(("insect_tracking", "kalman_initial_covariance"), float, None, "Initial covariance",
          "Starting position uncertainty for a new Kalman/EKF filter.",
          SEC_INSECT, "Kalman filter (advanced)", optional=True, value_range=(0.0, None),
          advanced=True, widget="num"),
    Field(("insect_tracking", "kalman_process_noise"), float, None, "Process noise",
          "How much the Kalman/EKF filter trusts its own motion model.",
          SEC_INSECT, "Kalman filter (advanced)", optional=True, value_range=(0.0, None),
          advanced=True, widget="num"),
    Field(("insect_tracking", "kalman_observation_noise"), float, None, "Observation noise",
          "How much the Kalman/EKF filter trusts each new detection.",
          SEC_INSECT, "Kalman filter (advanced)", optional=True, value_range=(0.0, None),
          advanced=True, widget="num"),

    Field(("insect_tracking", "dl_rescue_require_species_match"), bool, True,
          "DL rescue requires species match",
          "When a missing track is rescued by a DL detection at the relaxed "
          "missing-track gate, require the detection's class to match the track's own "
          "species (see missing_jump_scale_by_class).",
          SEC_INSECT, "New-track persistence", optional=True, advanced=True, widget="bool"),
    Field(("insect_tracking", "missing_jump_scale_by_class"), list, None,
          "Missing rescue scale by class",
          "Per-class override of missing_jump_scale, in the same order as "
          "insect_tracking.classes - lets one species (e.g. a fast-flying moth) get a "
          "wider missing-track rescue gate than the rest without loosening it globally.",
          SEC_INSECT, "New-track persistence", optional=True, advanced=True, widget="text"),

    Field(("insect_tracking", "compressed_video_time_jump"), int, 100, "Compressed time jump",
          "Time jump after which edge insects are re-evaluated (compressed video).",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None), advanced=True,
          widget="num"),
    Field(("insect_tracking", "edge_analysis", "edge_pixels"), int, 40, "Edge pixels",
          "Pixels from the frame edge considered a border case.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None), advanced=True,
          widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "edge_analysis", "max_edge_occlusions"), int, 32,
          "Max edge occlusions", "Max occlusion frames near the frame edge.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None), advanced=True,
          widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "edge_analysis", "continious_analysis"), bool, False,
          "Continuous edge analysis", "Enable continuous analysis of edge insects.",
          SEC_INSECT, "Edge / compressed video", advanced=True, widget="bool"),
    Field(("insect_tracking", "edge_analysis", "compressed_video_time_jump"), int, 100,
          "Edge compressed time jump",
          "Time jump for edge re-evaluation, compressed-video variant.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None), advanced=True,
          widget="num"),

    Field(("insect_tracking", "spatial_filtering", "use_include_zone"), bool, False,
          "Restrict tracking to a region", "Only track insects inside include_zone_coord.",
          SEC_INSECT, "Spatial filtering", widget="bool"),
    Field(("insect_tracking", "spatial_filtering", "include_zone_coord"), list, [0, 0, 0, 0],
          "Include zone", "x1, y1, x2, y2 in source pixels.",
          SEC_INSECT, "Spatial filtering", widget="zone"),
    Field(("insect_tracking", "spatial_filtering", "use_exclude_zone"), bool, False,
          "Exclude a region", "Ignore insects inside exclude_zone_coord.",
          SEC_INSECT, "Spatial filtering", advanced=True, widget="bool"),
    Field(("insect_tracking", "spatial_filtering", "exclude_zone_coord"), list, [0, 0, 0, 0],
          "Exclude zone", "x1, y1, x2, y2 in source pixels.",
          SEC_INSECT, "Spatial filtering", advanced=True, widget="zone"),

    # -------------------------------------------------- Detection Models (insect)
    Field(("insect_tracking", "detector_properties", "dl_detection", "model"), str,
          "REPLACE_WITH_INSECT_MODEL_PATH.pt", "Model file",
          "Path to the primary insect-detection model (.pt/.onnx/.engine for YOLO, "
          ".pth for RF-DETR).", SEC_MODELS, "Primary detector", widget="path",
          widget_opts={"kind": "file"}),
    Field(("insect_tracking", "detector_properties", "dl_detection", "architecture"), str,
          "auto", "Architecture", '"auto" (infer from file extension), "yolo", or "rfdetr".',
          SEC_MODELS, "Primary detector", choices=("auto", "yolo", "rfdetr"), widget="seg"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "detection_confidence"),
          list, [0.2], "Detection confidence", "Minimum confidence per tracked class.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), widget="num_list"),
    Field(("insect_tracking", "detector_properties", "dl_detection",
           "detection_confidence_floor"), list, [0.05], "Confidence floor",
          "Inference floor; below this, detections are discarded.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), widget="num_list"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "image_size", 0), int,
          1024, "Image width", "Inference image width.", SEC_MODELS, "Primary detector",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "dl_detection", "image_size", 1), int,
          1024, "Image height", "Inference image height.", SEC_MODELS, "Primary detector",
          value_range=(64, None), advanced=True, widget="num_index", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "dl_detection", "use_fp16"), bool, False,
          "Use FP16", "Half-precision inference on CUDA-capable GPUs.",
          SEC_MODELS, "Primary detector", widget="bool"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "iou_threshold"), float, 0,
          "NMS IoU threshold", "NMS IoU threshold. Ultralytics only - RF-DETR does its own "
          "set prediction and ignores this.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), advanced=True, widget="num"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "optimize_for_inference"),
          bool, False, "Optimize for inference",
          "RF-DETR only: trace/compile the model once at load for faster inference. "
          "Ignored by the YOLO backend.", SEC_MODELS, "Primary detector", widget="bool"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "rfdetr_variant"), str,
          None, "RF-DETR variant",
          "nano/small/medium/base/large - only needed if loading fails with \"Could not "
          "infer model class...\" (this checkpoint's own metadata doesn't say which size "
          "it is).", SEC_MODELS, "Primary detector", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "class_id_offset"), int,
          0, "Class ID offset",
          "Some checkpoints (e.g. Roboflow-exported COCO) come out with every real "
          "detection shifted one class id above what `classes:` expects. Set to 1 to "
          "compensate; see detection_backends.py's \"Class id offset\" note.",
          SEC_MODELS, "Primary detector", optional=True, advanced=True, widget="num"),

    Field(("insect_tracking", "detectors"), list, ["dl_detection", "fgbg_detection"],
          "Enable secondary verification",
          "Insect detection methods to run - any subset of dl_detection, fgbg_detection, "
          "secondary_verification. The Setup screen currently only exposes toggling "
          "secondary_verification (validate new detections with a 2nd model before "
          "confirming them); dl_detection/fgbg_detection are set once here from the "
          "template's own on/off choice.",
          SEC_MODELS, "Secondary verification",
          choices=("dl_detection", "fgbg_detection", "secondary_verification"),
          widget="list_membership", widget_opts={"value": "secondary_verification"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "model"), str,
          "", "Model file",
          "Path to the secondary verification model (optional).",
          SEC_MODELS, "Secondary verification", widget="path", widget_opts={"kind": "file"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "architecture"),
          str, "auto", "Architecture", '"auto", "yolo", or "rfdetr".',
          SEC_MODELS, "Secondary verification", choices=("auto", "yolo", "rfdetr"), widget="seg"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "detection_confidence"), list, [0.5], "Detection confidence",
          "Confidence for the primary class.", SEC_MODELS, "Secondary verification",
          value_range=(0.0, 1.0), widget="num_list"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "black_pixel_threshold"), float, 0.5, "Black pixel threshold",
          "Fraction of black pixels in a crop above which it's rejected.",
          SEC_MODELS, "Secondary verification", value_range=(0.0, 1.0), advanced=True,
          widget="num"),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "image_size", 0),
          int, 640, "Image width", "Inference image width.", SEC_MODELS,
          "Secondary verification", value_range=(64, None), advanced=True, widget="num_index",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "image_size", 1),
          int, 640, "Image height", "Inference image height.", SEC_MODELS,
          "Secondary verification", value_range=(64, None), advanced=True, widget="num_index",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "rfdetr_variant"),
          str, None, "RF-DETR variant", "nano/small/medium/base/large.",
          SEC_MODELS, "Secondary verification", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "class_id_offset"), int, 0, "Class ID offset",
          "See the primary detector's class_id_offset note.",
          SEC_MODELS, "Secondary verification", optional=True, advanced=True, widget="num"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "model"), list,
          ["MOG2"], "Method", '"MOG2" or "FrameDifference".',
          SEC_MODELS, "Foreground segmentation", choices=("MOG2", "FrameDifference"),
          widget="seg_list"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "movement_threshold"),
          int, 80, "Movement threshold",
          "Intensity threshold for motion. Must stay below 127 (see detect_shadows).",
          SEC_MODELS, "Foreground segmentation", value_range=(0, 255), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "dilate_kernel_size"),
          int, 4, "Dilate kernel size", "Kernel size for blob dilation.",
          SEC_MODELS, "Foreground segmentation", value_range=(0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "warmup_frames"), int,
          5, "Warmup frames", "MOG2 background warmup.",
          SEC_MODELS, "Foreground segmentation", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "downscale_factor"), int,
          1, "Downscale factor", "Downscale the frame before FGBG (1 = no downscale).",
          SEC_MODELS, "Foreground segmentation", value_range=(1, None), advanced=True,
          widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "detect_shadows"), bool,
          False, "Detect shadows",
          "MOG2 shadow detection. Only meaningful if movement_threshold >= 127 (MOG2's "
          "shadow-pixel value) - below that, shadow pixels already pass the threshold as "
          "foreground either way, so this just adds cost for no behavioural change.",
          SEC_MODELS, "Foreground segmentation", advanced=True, widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "show"), bool, False,
          "Show FGBG debug window", "Display the raw FGBG mask during processing.",
          SEC_MODELS, "Foreground segmentation", advanced=True, widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "clean_detections"),
          bool, False, "Clean detections",
          "Remove FGBG blobs that closely track a previous-frame blob's position/area "
          "(likely static noise, not an insect).",
          SEC_MODELS, "Foreground segmentation", advanced=True, widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "clean_distance_thresh"),
          float, 3.0, "Clean distance threshold",
          "Max centroid drift (px) between frames still counted as the same static blob.",
          SEC_MODELS, "Foreground segmentation", value_range=(0.0, None), advanced=True,
          widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "clean_area_ratio_thresh"), float, 0.25, "Clean area ratio threshold",
          "Max relative area change between frames still counted as the same static blob.",
          SEC_MODELS, "Foreground segmentation", value_range=(0.0, None), advanced=True,
          widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "max_fgbg_candidates"),
          int, 500, "Max FGBG candidates",
          "Above this candidate count, thin gracefully rather than discarding every FGBG "
          "detection for the frame.",
          SEC_MODELS, "Foreground segmentation", value_range=(1, None), advanced=True,
          widget="num"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_ema_alpha"),
          float, 0.05, "Baseline adaptation rate",
          "How quickly the 'normal' scene-activity baseline adapts (lower = slower-moving "
          "baseline).", SEC_MODELS, "Wind robustness (adaptive)", value_range=(0.001, 1.0),
          widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_gain"), float,
          40.0, "Activity gain",
          "Converts activity above baseline into a gate/hit-count multiplier.",
          SEC_MODELS, "Wind robustness (adaptive)", value_range=(0.0, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_scale_cap"),
          float, 4.0, "Activity scale ceiling", "Ceiling on the activity scale factor.",
          SEC_MODELS, "Wind robustness (adaptive)", value_range=(1.0, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "candidate_thin_growth"),
          float, 1.5, "Thinning growth",
          "Per-step area-threshold growth when thinning excess candidates.",
          SEC_MODELS, "Wind robustness (adaptive)", value_range=(1.01, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "candidate_thin_max_steps"), int, 5, "Thinning max steps",
          "Max thinning steps before falling back to keep-largest-N.",
          SEC_MODELS, "Wind robustness (adaptive)", value_range=(1, None), widget="num"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_yolo_only"), bool,
          False, "Enable wind mode",
          "Give YOLO first look on a high-clutter frame, with a confidence-gated FGBG "
          "fallback.", SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_excess_blob_margin"),
          int, 5, "Excess blob margin",
          "Wind requires FGBG blob count > tracked insects + this margin.",
          SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          value_range=(0, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_dispersion_grid"),
          int, 8, "Dispersion grid size",
          "Frame split into an NxN grid to measure how spread out/dense blobs are.",
          SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          value_range=(2, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_min_cell_fraction"),
          float, 0.2, "Wind sensitivity (scene-wide)",
          "Scene-wide: blobs must occupy >= this fraction of grid cells to trigger wind mode.",
          SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          value_range=(0.0, 1.0), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "wind_cluster_blob_threshold"), int, 6, "Wind sensitivity (local clump)",
          "Localized: blobs packed into any single grid cell >= this count triggers wind "
          "mode.", SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          value_range=(1, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "wind_fallback_gate_scale"), float, 0.5, "FGBG rescue leniency",
          "FGBG may rescue a YOLO-missed track only within this x the normal FGBG jump "
          "gate of its predicted position (tighter = stricter).",
          SEC_MODELS, "Wind mode (YOLO-first, confident FGBG fallback)",
          value_range=(0.0, None), widget="num"),

    # ============================================================= Flower Tracking
    Field(("flower_tracking", "track"), bool, False, "Track flowers",
          "Enable/disable flower tracking.", SEC_FLOWER, "Tracking", widget="bool"),
    Field(("flower_tracking", "labels"), list, ["flower"], "Flower species",
          "One or more flower classes from the detection model.",
          SEC_FLOWER, "Tracking", widget="tags"),
    Field(("flower_tracking", "classes"), list, [0], "Flower class IDs",
          "Class IDs corresponding to flower_tracking.labels, in the same order.",
          SEC_FLOWER, "Tracking", widget="tags"),
    Field(("flower_tracking", "position_source"), str, "detection", "Position source",
          '"detection" (YOLO model) or "annotation" (manual YOLO .txt files).',
          SEC_FLOWER, "Tracking", choices=("detection", "annotation"), widget="seg"),
    Field(("flower_tracking", "annotation_directory"), str, "", "Annotation directory",
          "Directory of YOLO-format .txt annotations (position_source: annotation).",
          SEC_FLOWER, "Tracking", widget="path", widget_opts={"kind": "dir"}),
    Field(("flower_tracking", "detector_properties", "model"), str,
          "REPLACE_WITH_FLOWER_MODEL_PATH.pt", "Model file",
          "Path to the flower-detection model (used when track: True; .pt/.onnx/.engine "
          "for YOLO, .pth for RF-DETR).", SEC_FLOWER, "Tracking", widget="path",
          widget_opts={"kind": "file"}),
    Field(("flower_tracking", "detector_properties", "architecture"), str, "auto",
          "Architecture", '"auto" (infer from file extension), "yolo", or "rfdetr".',
          SEC_FLOWER, "Tracking", choices=("auto", "yolo", "rfdetr"), widget="seg"),
    Field(("flower_tracking", "detector_properties", "rfdetr_variant"), str, None,
          "RF-DETR variant", "nano/small/medium/base/large.",
          SEC_FLOWER, "Tracking", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text"),
    Field(("flower_tracking", "detector_properties", "class_id_offset"), int, 0,
          "Class ID offset", "See the insect primary detector's class_id_offset note.",
          SEC_FLOWER, "Tracking", optional=True, advanced=True, widget="num"),
    Field(("flower_tracking", "detector_properties", "detection_confidence"), float, 0.1,
          "Detection confidence", "Minimum confidence for valid detections.",
          SEC_FLOWER, "Tracking", value_range=(0.0, 1.0), widget="num"),
    Field(("flower_tracking", "detection_interval"), int, 4000, "Detection interval",
          "Frames between flower detection updates.", SEC_FLOWER, "Tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("flower_tracking", "detector_properties", "image_size", 0), int, 1024,
          "Image width", "Inference image width.", SEC_FLOWER, "Tracking",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("flower_tracking", "detector_properties", "image_size", 1), int, 1024,
          "Image height", "Inference image height.", SEC_FLOWER, "Tracking",
          value_range=(64, None), advanced=True, widget="num_index", widget_opts={"unit": "px"}),
    Field(("flower_tracking", "detector_properties", "use_fp16"), bool, False, "Use FP16",
          "Half-precision inference on CUDA-capable GPUs.",
          SEC_FLOWER, "Tracking", advanced=True, widget="bool"),
    Field(("flower_tracking", "detector_properties", "iou_threshold"), float, 0.95,
          "NMS IoU threshold",
          "NMS IoU threshold. Ultralytics only - RF-DETR ignores this for inference "
          "(same-class box merging still runs on either backend's output).",
          SEC_FLOWER, "Tracking", value_range=(0.0, 1.0), advanced=True, widget="num"),
    Field(("flower_tracking", "detector_properties", "optimize_for_inference"), bool, False,
          "Optimize for inference",
          "RF-DETR only: trace/compile the model once at load.",
          SEC_FLOWER, "Tracking", advanced=True, widget="bool"),
    Field(("flower_tracking", "prediction_method"), str, "ConstantVelocity",
          "Prediction method", "Algorithm for predicting flower position between detections.",
          SEC_FLOWER, "Tracking", choices=("ConstantVelocity",), advanced=True, widget="seg"),

    Field(("flower_tracking", "flower_smoothing_half_life_seconds"), float, 60.0,
          "Smoothing half-life",
          "Time for a new detection to close half the gap to the smoothed position.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}),
    Field(("flower_tracking", "match_distance"), float, 40.0, "Match distance floor",
          "Minimum association gate for a flower with no recorded radius yet.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("flower_tracking", "match_radius_scale"), float, 2.0, "Match radius scale",
          "Association gate grows with a flower's own last-known radius.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num"),

    Field(("flower_tracking", "visit_dwell_open_seconds"), float, 0.3, "Visit open dwell",
          "Time inside a flower's radius required to confirm a visit.",
          SEC_FLOWER, "Visit detection", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}),
    Field(("flower_tracking", "visit_dwell_close_seconds"), float, 0.5, "Visit close dwell",
          "Time outside a flower's radius required to end a visit.",
          SEC_FLOWER, "Visit detection", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}),

    Field(("flower_tracking", "output_shape"), str, "Circle", "Output shape",
          "How flower areas are shaded.", SEC_FLOWER, "Shading",
          choices=("Circle", "Box"), widget="seg"),
    Field(("flower_tracking", "border_extension"), float, 2.5, "Border extension",
          "Scale factor to extend flower boundaries.", SEC_FLOWER, "Shading",
          value_range=(0.1, None), widget="num"),
    Field(("flower_tracking", "mark_insects_on_flower"), bool, True,
          "Mark insects on flower", "Mark insect positions inside flower radius.",
          SEC_FLOWER, "Shading", widget="bool"),
    Field(("flower_tracking", "show_border_extension"), bool, True, "Show border extension",
          "Draw the extended border (not just the flower's own radius) in the output video.",
          SEC_FLOWER, "Shading", advanced=True, widget="bool"),
    # NOTE: flower_annotation_file is NOT a user-facing config key - it's
    # runtime plumbing main.py's cli_main() injects into a per-video copy of
    # directories at dispatch time (from map_annotations_to_videos(), which
    # maps flower_tracking.annotation_directory's files to videos by nearest-
    # preceding timestamp). It has no schema entry deliberately.

    # ================================================================= Stitching
    # main.py / the online tracker never reads this block - it's read only by
    # tools/stitch_tracks.py, run as a separate offline post-process. Every
    # value is also overridable by an equivalent --flag on that CLI.
    Field(("stitching", "enabled"), bool, False, "Stitching enabled",
          "When True, the desktop UI (Processing screen) automatically runs "
          "tools/stitch_tracks.py after a successful tracking run. Has no effect on "
          "the CLI/headless path - main.py never reads this block; run "
          "tools/stitch_tracks.py yourself there.",
          SEC_STITCH, "General", widget="bool"),
    Field(("stitching", "max_gap_frames"), int, 60, "Max gap frames",
          "Longest tracklet-to-tracklet gap (frames) worth even considering.",
          SEC_STITCH, "General", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("stitching", "jump_distance"), float, 35, "Jump distance",
          "Base association distance (px, gap of 0 frames).",
          SEC_STITCH, "General", value_range=(0.0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("stitching", "species_strict"), bool, True, "Species strict",
          "Forbid linking two DL-confirmed tracklets of different species.",
          SEC_STITCH, "General", widget="bool"),

    Field(("stitching", "gate_speed_multiplier"), float, 2.0, "Speed multiplier",
          "Gate growth per px/frame of a tracklet's own exit speed.",
          SEC_STITCH, "Adaptive gate", value_range=(0.0, None), widget="num"),
    Field(("stitching", "gate_missing_growth_px"), float, 5.0, "Missing-frame growth",
          "Gate growth per frame of the gap being bridged.",
          SEC_STITCH, "Adaptive gate", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("stitching", "gate_missing_growth_cap_frames"), int, 10, "Growth cap",
          "Gap-length contribution to the gate stops growing beyond this.",
          SEC_STITCH, "Adaptive gate", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("stitching", "gate_max_multiplier"), float, 3.0, "Gate ceiling",
          "Hard ceiling on the gate, as a multiple of jump_distance.",
          SEC_STITCH, "Adaptive gate", value_range=(1.0, None), widget="num"),

    Field(("stitching", "heading_max_deg"), float, 150, "Heading hard cutoff",
          "Hard reject beyond this angle (degrees) between a tracklet's exit heading and "
          "the candidate link.", SEC_STITCH, "Plausibility ranking",
          value_range=(0.0, 180.0), widget="num", widget_opts={"unit": "deg"}),
    Field(("stitching", "w_heading"), float, 2.0, "Heading cost weight",
          "Soft per-degree cost weight - the main plausibility ranking signal.",
          SEC_STITCH, "Plausibility ranking", value_range=(0.0, None), widget="num"),
    Field(("stitching", "w_appearance"), float, 0.0, "Appearance cost weight",
          "Extra cost weight for an optional appearance/crop-similarity term.",
          SEC_STITCH, "Plausibility ranking", value_range=(0.0, None), advanced=True,
          widget="num"),
)


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def by_path(path: tuple) -> Field | None:
    for f in SCHEMA:
        if f.path == tuple(path):
            return f
    return None


def sections() -> list[str]:
    seen: list[str] = []
    for f in SCHEMA:
        if f.section not in seen:
            seen.append(f.section)
    return seen


def fields_in(section: str, group: str | None = None) -> list[Field]:
    return [f for f in SCHEMA
            if f.section == section and (group is None or f.group == group)]
