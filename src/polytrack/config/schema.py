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
class Dep:
    """One condition under which a field (or group) is shown or usable.

    Semantics: a field is visible/enabled iff EVERY Dep attached to it
    evaluates True. `mode` picks what failing means:

      "hide"    - the row disappears. For a setting that is meaningless
                  when its parent feature is off (all 25 flower fields
                  when flower tracking is off).
      "disable" - the row stays, greyed, with `reason` shown in place of
                  its help. For a setting that is legal and settable but
                  silently ignored by the code that reads it (use_fp16 on
                  a non-CUDA device, detection_backends.py:288). Hiding
                  those would be worse than explaining them: the user has
                  set a value and deserves to know it is doing nothing.

    A row is never hidden by a Dep that names its own path, so a switch
    can live in the group it controls (wind_yolo_only sits inside "Windy
    footage - strict mode", use_include_zone inside its own zone group).

    ops:
      truthy/falsy         - `path`'s current value is/isn't set
      eq/ne                - equals / does not equal `value`
      contains/not_contains- `path` is a list and does/doesn't hold `value`
      any_truthy           - `path` is a TUPLE of paths, at least one set
      gte                  - `path`'s value is >= `value`. Note every op
                             states when the field IS shown/usable, so
                             "no effect below 127" is written gte 127.
      arch_is              - `path` is an architecture field; resolve it
                             ("auto" means infer from the sibling model
                             file's extension) and compare with `value`
    """

    path: tuple
    op: str
    value: Any = None
    mode: str = "hide"
    reason: str = ""


# Group-level dependencies, keyed by the Setup-screen heading exactly as
# GROUP_NOTES is. Declaring "flower tracking is off" once here beats
# repeating it on all 25 flower fields.
IT = "insect_tracking"
DP = (IT, "detector_properties")
FT = "flower_tracking"

_DETECTORS = (IT, "detectors")
_FGBG_ON = Dep(_DETECTORS, "contains", "fgbg_detection")
_DL_ON = Dep(_DETECTORS, "contains", "dl_detection")
_FLOWERS_ON = Dep((FT, "track"), "truthy")
_STITCH_ON = Dep(("stitching", "enabled"), "truthy")

GROUP_DEPS: dict[str, tuple[Dep, ...]] = {
    # Motion detection and everything built on top of it.
    "Motion detection": (_FGBG_ON,),
    "Windy footage - automatic handling": (_FGBG_ON,),
    "Windy footage - strict mode": (
        _FGBG_ON,
        Dep((*DP, "fgbg_detection", "wind_yolo_only"), "truthy"),
    ),
    # The AI detector and the optional second opinion.
    "Primary detector": (_DL_ON,),
    "Secondary verification": (Dep(_DETECTORS, "contains", "secondary_verification"),),
    # Motion prediction internals are inert under ConstantVelocity.
    "Kalman filter": (Dep((IT, "prediction_method"), "ne", "ConstantVelocity"),),
    # Zone boxes follow their own switch.
    "Spatial filtering - include zone": (
        Dep((IT, "spatial_filtering", "use_include_zone"), "truthy"),),
    "Spatial filtering - exclude zone": (
        Dep((IT, "spatial_filtering", "use_exclude_zone"), "truthy"),),
    # The whole flower half of the pipeline.
    "Tracking": (_FLOWERS_ON,),
    "Position smoothing": (_FLOWERS_ON,),
    "Visit detection": (_FLOWERS_ON,),
    # Shading only exists to be drawn, so it also needs a video to draw on.
    "Shading": (
        _FLOWERS_ON,
        Dep((("output", "save"), ("output", "show")), "any_truthy"),
    ),
    # The offline stitching pass.
    "General": (_STITCH_ON,),
    "Adaptive gate": (_STITCH_ON,),
    "Plausibility ranking": (_STITCH_ON,),
}


# Per-field dependencies for rules that do not cover a whole group.
# Keyed by field path; merged with the field's group rules by the UI.
FIELD_DEPS: dict[tuple, tuple[Dep, ...]] = {
    ("source", "compression_info"): (Dep(("source", "compressed_video"), "truthy"),),
    ("output", "compressed_time_as_filename"): (
        Dep(("source", "compressed_video"), "truthy"),),
    (IT, "edge_analysis", "compressed_video_time_jump"): (
        Dep(("source", "compressed_video"), "truthy"),),

    # --- output video settings need an output video ---
    ("output", "resolution", 0): (Dep((("output", "save"), ("output", "show")), "any_truthy"),),
    ("output", "resolution", 1): (Dep((("output", "save"), ("output", "show")), "any_truthy"),),
    ("output", "codec"): (Dep((("output", "save"), ("output", "show")), "any_truthy"),),

    # --- motion-detection-only settings living in other groups ---
    (IT, "jump_distance", 1): (_FGBG_ON,),
    (IT, "new_track_min_hits_fgbg"): (_FGBG_ON,),
    (IT, "allow_fgbg_new_tracks"): (_FGBG_ON,),
    (IT, "min_blob_area"): (_FGBG_ON,),
    (IT, "max_blob_area"): (_FGBG_ON,),

    # --- resolution auto-selection, only meaningful while downscale_factor
    #     is set to "auto" (docs/low-res-fgbg-plan.md) ---
    (*DP, "fgbg_detection", "downscale_max"): (
        Dep((*DP, "fgbg_detection", "downscale_factor"), "eq", "auto"),),
    (*DP, "fgbg_detection", "downscale_min_height"): (
        Dep((*DP, "fgbg_detection", "downscale_factor"), "eq", "auto"),),
    (*DP, "fgbg_detection", "downscale_area_tolerance"): (
        Dep((*DP, "fgbg_detection", "downscale_factor"), "eq", "auto"),),
    (*DP, "fgbg_detection", "refine_roi_padding"): (
        Dep((*DP, "fgbg_detection", "refine_candidates_full_res"), "truthy"),),

    # --- AI-detector-only settings living in other groups ---
    (IT, "new_track_min_hits_dl"): (_DL_ON,),
    (IT, "dl_rescue_require_species_match"): (_DL_ON,),
    (IT, "verified_confidence_ratio_threshold"): (_DL_ON,),

    # --- TRAIT scoring ---
    (IT, "trait", "threshold"): (Dep((IT, "trait", "enabled"), "truthy"),),
    (IT, "trait", "model_path"): (Dep((IT, "trait", "enabled"), "truthy"),),

    # --- static-blob cleaning ---
    (*DP, "fgbg_detection", "clean_distance_thresh"): (
        Dep((*DP, "fgbg_detection", "clean_detections"), "truthy"),),
    (*DP, "fgbg_detection", "clean_area_ratio_thresh"): (
        Dep((*DP, "fgbg_detection", "clean_detections"), "truthy"),),

    # --- flower positions: model vs hand-marked annotations ---
    (FT, "annotation_directory"): (Dep((FT, "position_source"), "eq", "annotation"),),
    (FT, "detection_interval"): (Dep((FT, "position_source"), "eq", "detection"),),
    **{(FT, "detector_properties", *rest): (
           Dep((FT, "position_source"), "eq", "detection"),)
       for rest in (("model",), ("architecture",), ("rfdetr_variant",),
                    ("class_id_offset",), ("detection_confidence",),
                    ("image_size", 0), ("image_size", 1), ("use_fp16",),
                    ("iou_threshold",), ("optimize_for_inference",))},

    # --- legal but silently ignored: greyed with a reason, never hidden ---
    (*DP, "dl_detection", "use_fp16"): (
        Dep(("source", "device"), "ne", "cpu", mode="disable",
            reason="Half precision needs an NVIDIA (CUDA) graphics card - it is "
                   "ignored on this device."),
        Dep(("source", "device"), "ne", "mps", mode="disable",
            reason="Half precision needs an NVIDIA (CUDA) graphics card - it is "
                   "ignored on this device."),
    ),
    (FT, "detector_properties", "use_fp16"): (
        Dep((FT, "position_source"), "eq", "detection"),
        Dep(("source", "device"), "ne", "cpu", mode="disable",
            reason="Half precision needs an NVIDIA (CUDA) graphics card - it is "
                   "ignored on this device."),
        Dep(("source", "device"), "ne", "mps", mode="disable",
            reason="Half precision needs an NVIDIA (CUDA) graphics card - it is "
                   "ignored on this device."),
    ),
    (*DP, "dl_detection", "rfdetr_variant"): (
        Dep((*DP, "dl_detection", "architecture"), "arch_is", "rfdetr", mode="disable",
            reason="Only applies to RF-DETR models; this one is a YOLO model."),),
    (*DP, "secondary_verification", "rfdetr_variant"): (
        Dep((*DP, "secondary_verification", "architecture"), "arch_is", "rfdetr",
            mode="disable",
            reason="Only applies to RF-DETR models; this one is a YOLO model."),),
    (*DP, "dl_detection", "optimize_for_inference"): (
        Dep((*DP, "dl_detection", "architecture"), "arch_is", "rfdetr", mode="disable",
            reason="Only applies to RF-DETR models; this one is a YOLO model."),),
    (*DP, "dl_detection", "iou_threshold"): (
        Dep((*DP, "dl_detection", "architecture"), "arch_is", "yolo", mode="disable",
            reason="Only applies to YOLO models - RF-DETR removes its own duplicate "
                   "boxes and ignores this."),),
    (FT, "detector_properties", "iou_threshold"): (
        Dep((FT, "position_source"), "eq", "detection"),
        Dep((FT, "detector_properties", "architecture"), "arch_is", "yolo", mode="disable",
            reason="Only applies to YOLO models - RF-DETR removes its own duplicate "
                   "boxes and ignores this."),),
    (*DP, "fgbg_detection", "detect_shadows"): (
        Dep((*DP, "fgbg_detection", "model"), "eq", "MOG2", mode="disable",
            reason="Only the MOG2 background model can label shadows."),
        Dep((*DP, "fgbg_detection", "movement_threshold"), "gte", 127, mode="disable",
            reason="No effect below a Movement threshold of 127 - shadow pixels "
                   "already count as movement either way."),
    ),
}


TIER_ESSENTIAL = "essential"
TIER_TUNING = "tuning"
TIER_EXPERT = "expert"
TIERS = (TIER_ESSENTIAL, TIER_TUNING, TIER_EXPERT)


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
    tier: how much of the UI's attention this field deserves - see
        docs/config-ux-plan.md §2. One of:
          "essential" - a run cannot produce correct results until this is
            set; it has no usable default (every REPLACE_WITH_... path
            lives here) or it selects what is being tracked. Always shown.
          "tuning" - has a sane default, but is what you legitimately
            change after looking at your first run's output. Shown behind
            a per-section disclosure that starts open. This is the
            default, so a Field with no explicit tier is a tuning field.
          "expert" - algorithm internals with tuned defaults; changing one
            without ground truth usually makes things worse. Shown only
            when the rail's "Show advanced fields" toggle is on.
        `advanced` remains available as a derived property (tier ==
        "expert") so existing callers and tests keep working.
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
    tier: str = "tuning"
    value_range: tuple[float, float] | None = None
    choices: tuple[Any, ...] | None = None
    widget: str = "num"
    widget_opts: dict = _dc_field(default_factory=dict)

    @property
    def dotted(self) -> str:
        return ".".join(str(p) for p in self.path)

    @property
    def advanced(self) -> bool:
        """Back-compat alias: "advanced" was this schema's original
        two-state flag before the three-tier split (docs/config-ux-plan.md
        §2.1). The Setup screen's global "Show advanced fields" toggle and
        generate.py's [advanced] marker still mean exactly "expert"."""
        return self.tier == TIER_EXPERT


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
          "Source folder", "The video file, or the folder of video files, you want to "
                           "process.",
          SEC_IO, "Folders", widget="path", widget_opts={"kind": "dir"}, tier="essential"),
    Field(("directories", "output"), str, "REPLACE_WITH_OUTPUT_DIRECTORY",
          "Output folder", "Where Polytrack writes everything it produces: the annotated "
                           "video, the track spreadsheets, and the insect snapshots.",
          SEC_IO, "Folders", widget="path", widget_opts={"kind": "dir"}, tier="essential"),

    Field(("source", "compressed_video"), bool, False,
          "Compressed video", "Turn on if your videos came out of EcoMotionZip, which drops "
                              "still frames and records what it removed in a separate CSV. "
                              "Polytrack needs to know so it can map results back to real "
                              "recording times. Leave off for ordinary video.",
          SEC_IO, "Source", widget="bool"),
    Field(("source", "compression_info"), str, "", "Compression info CSV",
          "The CSV that came with your compressed video. Required whenever Compressed video "
          "is on - without it, the times in your results will be wrong.",
          SEC_IO, "Source", widget="path", widget_opts={"kind": "file"}),
    Field(("source", "skip_frames"), bool, False,
          "Skip frames", "Processes only every other frame. Halves processing time and is "
                         "the right choice for interlaced footage, but fast insects travel "
                         "twice as far between the frames Polytrack sees.",
          SEC_IO, "Source", widget="bool"),
    Field(("source", "start_frame"), int, 0,
          "Start frame",
          "Begin at this frame instead of at the start of the video, counting from 1. Use "
          "it to skip a setup period at the beginning of a recording. 0 and 1 both mean "
          "“from the beginning”.",
          SEC_IO, "Source", value_range=(0, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("source", "device"), str, "auto",
          "Compute device", "Which processor runs the AI detector. “auto” uses a graphics "
                            "card if one is available and falls back to the CPU otherwise. "
                            "A CPU run is typically tens of times slower, so set this "
                            "deliberately if you have a GPU.",
          SEC_IO, "Source", choices=("auto", "cpu", "cuda:0", "mps"), widget="seg", tier="essential"),

    Field(("output", "resolution", 0), int, 1920, "Resolution width",
          "Width of the annotated output video, in pixels.", SEC_IO, "Output video",
          value_range=(16, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("output", "resolution", 1), int, 1080, "Resolution height",
          "Height of the annotated output video, in pixels.", SEC_IO, "Output video",
          value_range=(16, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("output", "codec"), str, "mp4v", "Codec", "The video format the annotated output "
                                                     "is written in. “mp4v” plays almost "
                                                     "everywhere; change this only if your "
                                                     "video player refuses the output.",
          SEC_IO, "Output video", choices=("mp4v", "avc1", "XVID", "MJPG"), widget="seg", tier="expert"),
    Field(("output", "save"), bool, True, "Save output video",
          "Writes the annotated video, with tracks drawn on it, to the output folder. The "
          "track spreadsheets are written either way, so turn this off to save a lot of "
          "disk space if you only need the numbers.", SEC_IO, "Output video", widget="bool", tier="essential"),
    Field(("output", "show"), bool, False, "Show preview",
          "Opens a window showing each frame as it is processed. Useful for checking a "
          "setup on your own machine. It needs a display, so it will fail or hang on a "
          "computing cluster, and it cannot be used with more than one parallel worker.", SEC_IO, "Output video", widget="bool"),
    Field(("output", "save_insect_snapshots"), bool, True, "Save insect snapshots",
          "Saves a small cut-out image of every insect so you can check by eye what was "
          "detected. Costs disk space, but it is the fastest way to spot a model that is "
          "mis-detecting.",
          SEC_IO, "Output video", widget="bool"),
    Field(("output", "log_level"), str, "INFO", "Log level",
          "How much detail Polytrack writes to its log. INFO suits normal use; DEBUG is "
          "very verbose and mainly useful when reporting a problem.",
          SEC_IO, "Output video", choices=("DEBUG", "INFO", "WARNING", "ERROR"), widget="seg", tier="expert"),
    Field(("output", "compressed_time_as_filename"), bool, False,
          "Compressed time as filename",
          "Names each saved insect image after its real recording time rather than its "
          "frame number. Only meaningful for compressed video.",
          SEC_IO, "Output video", widget="bool", tier="expert"),

    # ========================================================= Insect Tracking
    Field(("insect_tracking", "labels"), list, ["insect"], "Tracked labels",
          "The names of the insect types you want to track, for example “honeybee”. These "
          "are your own labels and they appear in the output video and the spreadsheets.",
          SEC_INSECT, "Target classes", widget="tags", tier="essential"),
    Field(("insect_tracking", "classes"), list, [0], "Tracked class IDs",
          "The number your detection model uses internally for each name above, in the same "
          "order. If these do not match your model, nothing will be detected.",
          SEC_INSECT, "Target classes", widget="tags", tier="essential"),

    Field(("insect_tracking", "prediction_method"), list, ["ConstantVelocity"],
          "Motion prediction", "How Polytrack guesses where an insect will be next. "
                               "ConstantVelocity assumes it carries on the way it was "
                               "heading and suits most footage. The Kalman options also "
                               "model acceleration and use the three Kalman settings below. Switching "
                               "weighs \"keeps moving\" against \"stays put\" by how each has been "
                               "predicting, which suits insects that stop on flowers.",
          SEC_INSECT, "Algorithms",
          choices=("ConstantVelocity", "KalmanFilter", "ExtendedKalmanFilter", "Switching"),
          widget="seg_map_list", tier="expert"),
    Field(("insect_tracking", "assignment_method"), list, ["HungarianMethod"],
          "Track assignment", "How detections are matched to the insects already being "
                              "tracked, each frame. Hungarian finds the combination with "
                              "the lowest total error across all insects at once; ABP "
                              "matches each insect to its nearest detection in turn. "
                              "Hungarian is more reliable when insects pass close to one "
                              "another.",
          SEC_INSECT, "Algorithms", choices=("HungarianMethod", "ABP"), widget="seg_map_list", tier="expert"),

    Field(("insect_tracking", "detection_interval"), int, 300, "Detection interval",
          "How often the AI detector runs a full sweep looking for insects that have just "
          "arrived. Between sweeps, insects already being tracked are followed by motion "
          "detection, which is far cheaper. Lower = notices arrivals sooner but takes "
          "longer to process.", SEC_INSECT, "Detection & tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "reference_width"), int, None, "Reference width",
          "The video width, in pixels, that your pixel and area settings were tuned at. "
          "Leave unset to use them exactly as written. Set it (for example 1920) and "
          "Polytrack rescales every pixel distance, blob area and kernel to each video's "
          "own width, so one tuned config works across cameras and resolutions.",
          SEC_INSECT, "Detection & tracking", optional=True, value_range=(16, None),
          widget="num", widget_opts={"unit": "px"}, tier="tuning"),
    Field(("insect_tracking", "reference_fps"), float, None, "Reference frame rate",
          "The frame rate your frame-count settings (occlusion budgets, expiry times) and "
          "per-frame speeds were tuned at. Leave unset to use them as written. Set it "
          "and they are converted to each video's own frame rate.",
          SEC_INSECT, "Detection & tracking", optional=True, value_range=(0.1, None),
          widget="num", widget_opts={"unit": "fps"}, tier="tuning"),
    Field(("insect_tracking", "dl_unverified_interval"), int, 1, "Detector rate for unverified tracks",
          "While tracks exist that the AI detector has not yet confirmed, the detector normally "
          "runs on every frame to try to confirm them. With this above 1 it runs only every Nth "
          "frame for that reason alone (it still runs whenever motion detection finds something "
          "unexplained or loses a track, in wind mode, and on the periodic sweep). Cuts detector "
          "cost on busy footage; confirmation takes proportionally longer.",
          SEC_INSECT, "Detection & tracking", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "slow_frame_warn_seconds"), float, 20.0, "Slow-frame warning",
          "Writes a warning to the log, with a breakdown by stage, for any frame that takes longer "
          "than this many seconds, so a stalled video shows up while it is still running. "
          "0 turns it off.",
          SEC_INSECT, "Detection & tracking", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}, tier="expert"),
    Field(("insect_tracking", "lowconf_fill"), bool, False, "Use weak detections to fill gaps",
          "When neither detector confidently sees a tracked insect for a frame, accept a weak "
          "AI-detector box (between the confidence floor and the detection confidence) right "
          "beside where the insect should be as its position that frame. Rows made this way are "
          "recorded as 'dl_low'; they never start tracks and never count as confirmed detections.",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),
    Field(("insect_tracking", "lowconf_fill_gate_scale"), float, 0.6, "Weak-detection distance",
          "How close a weak box must be to the expected position, as a fraction of the normal "
          "detector search distance (which still widens with the insect's speed). Lower = safer, "
          "fills fewer gaps.",
          SEC_INSECT, "Detection & tracking", value_range=(0.1, 3.0), widget="num", tier="expert"),
    Field(("insect_tracking", "lowconf_fill_max_frames"), int, 15, "Weak-detection limit",
          "The most consecutive frames a track may be carried by weak detections alone, so a "
          "string of false boxes cannot keep a lost track alive.",
          SEC_INSECT, "Detection & tracking", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "trim_trailing_missing"), bool, False, "Trim empty rows at a track's end",
          "Drops the empty rows a saved track carries after its last detection (the occlusion "
          "allowance, about a third of all rows in a typical run). Track length, distance and "
          "verification are unchanged.",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),
    Field(("insect_tracking", "patch_flow"), bool, False, "Follow through missed detections",
          "When neither detector sees a tracked insect for a frame, follow the pixels inside "
          "its last box to the next frame and keep the track alive from them. Rows made this "
          "way are recorded as 'flow' and never count towards verifying a track.",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),
    Field(("insect_tracking", "patch_flow_max_frames"), int, 5, "Follow limit",
          "The most consecutive frames a track may be kept alive by following pixels alone.",
          SEC_INSECT, "Detection & tracking", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "track_appearance"), bool, False, "Record track appearance",
          "Saves a small colour signature for each track (appearance.npz) so that the "
          "stitching step can avoid joining a dark insect to a pale one, or an insect to a "
          "leaf. Cheap: one small histogram every few frames per tracked insect.",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),
    Field(("insect_tracking", "min_track_length"), int, 10, "Min track length",
          "Throw away any track shorter than this. Raise it to clear out brief flickers of "
          "noise; lower it if you need to record very short visits.", SEC_INSECT, "Detection & tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "online_relink_frames"), int, 0, "Rejoin window",
          "Hold each finished track for this many frames before saving it. If a new track "
          "starts close to where it ended (same species), the two are joined into one path "
          "instead of being saved as separate fragments. 0 saves tracks immediately, as "
          "before. Costs a short delay before tracks are written; an insect that really "
          "left and another that arrived nearby could be wrongly joined, so start small "
          "(30 frames).",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "max_occlusions"), int, 60, "Max occlusions",
          "How long an insect may vanish - behind a leaf, or simply undetected - before "
          "Polytrack gives up and ends the track. Higher = follows insects through longer "
          "hidden stretches, at the risk of joining two different insects into one track.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("insect_tracking", "max_occlusions_on_flower"), int, 150, "Max occlusions on flower",
          "The same allowance, but for an insect last seen on a flower, where it is "
          "probably feeding and partly hidden. Usually set higher than the general "
          "allowance.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None),
          widget="num", widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "new_track_distance_thresh"), int, 5, "New-track distance",
          "Stops a second track being started right on top of one that already exists. "
          "Raise it if single insects are being tracked twice.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "min_blob_area"), int, 5, "Min blob area",
          "The smallest a patch of movement may be, in pixels, to be considered a possible "
          "insect. Anything smaller is treated as sensor noise.", SEC_INSECT, "Detection & tracking",
          value_range=(0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "max_blob_area"), int, 8000, "Max blob area",
          "The largest a patch of movement may be, in pixels, to be considered a possible "
          "insect. Anything larger is treated as a swaying branch or a shadow.", SEC_INSECT, "Detection & tracking",
          value_range=(0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "insect_boundary_extension"), float, 2.5, "Boundary extension",
          "How much room to leave around an insect when cutting out its picture. 2.5 means "
          "the saved snapshot is 2.5 times the detected box, so wings and legs are not "
          "clipped.",
          SEC_INSECT, "Detection & tracking", value_range=(1.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "overlap_use_boxes"), bool, False, "Compare real boxes",
          "When deciding whether a detection is just a second sighting of an insect already "
          "being followed, compare the actual detected boxes instead of enlarged circles. "
          "The default test treats any overlap of enlarged circles as the same insect, which "
          "can swallow a second insect resting right beside the first on one flower. A "
          "detection is dropped only when its box overlaps by more than the IoU threshold "
          "below (at least 0.2).",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),
    Field(("insect_tracking", "iou_threshold"), float, 0, "IoU threshold",
          "How much two detection boxes must overlap before they are treated as the same "
          "insect. 0 switches this check off, which is the default and suits most setups.",
          SEC_INSECT, "Detection & tracking", value_range=(0.0, 1.0), widget="num", tier="expert"),
    Field(("insect_tracking", "jump_distance", 0), int, 50, "Jump distance (DL)",
          "The furthest an insect is expected to travel between two frames, in pixels, when "
          "the AI detector found it. This is the starting size of the search area; it "
          "widens automatically for fast-moving insects. Too small and fast insects are "
          "lost, too large and nearby insects get confused with each other.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None), widget="num_index",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "jump_distance", 1), int, 50, "Jump distance (FGBG)",
          "The same distance budget, but for insects found by motion detection rather than "
          "by the AI detector.",
          SEC_INSECT, "Detection & tracking", value_range=(0, None),
          widget="num_index", widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "record_yolo_bbox"), bool, False, "Record YOLO bbox",
          "Adds the raw detection box coordinates to the insect spreadsheet, in the format "
          "used for training models. Turn on if you plan to reuse these results as training "
          "data.",
          SEC_INSECT, "Detection & tracking", widget="bool", tier="expert"),

    Field(("insect_tracking", "verified_confidence_ratio_threshold"), float, 0.25,
          "Verified confidence ratio",
          "How sure we must be that a track is a real insect. Each track is a mix of "
          "sightings by the AI detector and sightings by motion detection alone; this is "
          "the share that must come from the AI detector before the track is marked "
          "verified in your results. Higher = fewer, cleaner tracks. Raise it if your "
          "output is full of false insects; lower it if real visits are being left "
          "unverified.",
          SEC_INSECT, "Which tracks get saved", value_range=(0.0, 1.0), widget="num"),
    Field(("insect_tracking", "stationary_verified_max_displacement"), float, 6.0,
          "Stationary verified limit",
          "Rejects “insects” that never moved. A track the AI detector was completely "
          "confident about, but which travelled less than this many pixels from start to "
          "finish, is almost always a leaf or a mark on the lens - it is saved, but not "
          "marked verified.",
          SEC_INSECT, "Which tracks get saved", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}),
    Field(("insect_tracking", "stationary_verified_min_spread"), float, 0.0,
          "Static track limit",
          "Rejects “insects” that stay in one place, such as a spent flower the AI detector "
          "keeps finding. If a track's positions stay within this many pixels of its centre "
          "(measured as the 90th percentile, so a few stray points do not count) it is saved, "
          "but not marked verified - whatever the AI detector said. 0 turns the rule off. "
          "About 5 px on 1080p footage separated static flowers from every labelled insect "
          "in the site A data; check your own footage before relying on it.",
          SEC_INSECT, "Which tracks get saved", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "stationary_verified_spread_window"), int, 0,
          "Static track window",
          "Makes the static track limit look at stretches of the track instead of the whole "
          "track. A track is static only if its positions stay close together in every "
          "stretch of this many consecutive detections (about 250 is a good start). This "
          "stops a long track that mostly sits still, such as a bee feeding on one flower "
          "and then flying off, from being rejected. 0 uses the whole track.",
          SEC_INSECT, "Which tracks get saved", value_range=(0, None), widget="num",
          tier="expert"),
    Field(("insect_tracking", "trait", "enabled"), bool, False, "Enable TRAIT scoring",
          "Scores every saved track on the shape of its path using TRAIT, a separate "
          "classifier that recognises insect-like movement. The score is recorded alongside "
          "your results for reference and never changes which tracks are kept.",
          SEC_INSECT, "Which tracks get saved", widget="bool"),
    Field(("insect_tracking", "trait", "threshold"), float, 0.53, "TRAIT threshold",
          "The TRAIT score at or above which a path's shape is called insect-like. The "
          "default matches the value TRAIT's own authors tuned.",
          SEC_INSECT, "Which tracks get saved", value_range=(0.0, 1.0), widget="num", tier="expert"),
    Field(("insect_tracking", "trait", "model_path"), str, None, "TRAIT model path",
          "Use a different TRAIT scoring model instead of the one bundled with Polytrack. "
          "Leave blank unless you have trained your own.",
          SEC_INSECT, "Which tracks get saved", optional=True, widget="path",
          widget_opts={"kind": "file"}, tier="expert"),

    Field(("insect_tracking", "verifier_model"), str, None, "Track verifier model",
          "A track verifier you trained on your own labels (tools/train_verifier.py). Every "
          "saved track is then given a probability of being a real insect and a band "
          "(accept, review or reject) in the verification info. Recorded for your reference "
          "only; it never changes which tracks are kept. Leave blank to skip.",
          SEC_INSECT, "Which tracks get saved", optional=True, widget="path",
          widget_opts={"kind": "file"}, tier="expert"),

    Field(("insect_tracking", "missing_jump_scale"), float, 1.5, "Missing rescue scale",
          "How far to widen the search when an insect disappears for a frame. When a track "
          "goes missing, Polytrack looks again over a larger area before giving up. 1.5 "
          "means “look 50% further than normal”. Higher = better at following insects "
          "through brief occlusions, more likely to jump onto the wrong target.",
          SEC_INSECT, "Following an insect through a gap", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "gate_speed_multiplier"), float, 2.0, "Speed multiplier",
          "Extra search area given to fast-moving insects. At the default of 2, a bee "
          "travelling 10 pixels per frame gets a search area 20 pixels wider than a "
          "stationary one. Higher = keeps up with fast fliers, more risk of swapping "
          "identities in a crowd.",
          SEC_INSECT, "Following an insect through a gap", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "gate_missing_growth_px"), float, 5.0, "Missing-frame growth",
          "How much wider the search area gets for each frame an insect stays missing. Lets "
          "a track survive a short disappearance without the search area growing without "
          "limit.",
          SEC_INSECT, "Following an insect through a gap", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "gate_missing_growth_cap_frames"), int, 10, "Growth cap",
          "After this many missing frames the search area stops growing, so a long-lost "
          "track cannot eventually match anything on screen.",
          SEC_INSECT, "Following an insect through a gap", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "gate_max_multiplier"), float, 3.0, "Gate ceiling",
          "A hard ceiling on how far the search area may ever grow, as a multiple of Jump "
          "distance. 3 means it can never exceed three times the base distance, however "
          "fast or long-missing the insect.",
          SEC_INSECT, "Following an insect through a gap", value_range=(1.0, None), widget="num", tier="expert"),

    Field(("insect_tracking", "new_track_min_hits_dl"), int, 1, "DL hits required",
          "How many separate sightings are needed before a new insect becomes a real track, "
          "when the AI detector is the one seeing it. The detector's own confidence has "
          "already been checked, so 1 is usually enough.",
          SEC_INSECT, "Starting a new track", value_range=(1, None), widget="num",
          widget_opts={"unit": "hits"}),
    Field(("insect_tracking", "new_track_min_hits_fgbg"), int, 2, "FGBG hits required",
          "How many separate sightings are needed before something becomes a track when the "
          "AI detector never confirmed it - motion alone. Higher = far fewer wind and "
          "debris tracks, but very brief real visits are missed. Raise this first if windy "
          "footage is producing junk.",
          SEC_INSECT, "Starting a new track", value_range=(1, None), widget="num",
          widget_opts={"unit": "hits"}),
    Field(("insect_tracking", "new_track_activity_hit_growth"), float, 3.0, "Activity hit growth",
          "Demands extra sightings when the scene is busier than usual, so a gust of wind "
          "has to work harder to start a track. Higher = stricter in wind, more likely to "
          "miss brief real visits.",
          SEC_INSECT, "Starting a new track", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "new_track_activity_applies_to_dl"), bool, True, "Busy scene delays AI detections",
          "When on, a busy scene raises the sightings needed to start a track even for a confident "
          "AI-detector box. Off lets a detector box start a track on its normal sightings count, so "
          "only motion-only candidates face the busy-scene bar.",
          SEC_INSECT, "Starting a new track", widget="bool", tier="expert"),
    Field(("insect_tracking", "new_track_reversal_max"), float, 0.0, "Direction-reversal limit",
          "Refuses to start a track from motion that keeps doubling back on itself, as a "
          "swaying leaf does and a travelling insect does not. This is the largest share of "
          "its steps that may reverse direction; 0.5 is a reasonable start for windy sites. "
          "0 switches the check off. Only judged once the candidate has been seen at least "
          "four times.",
          SEC_INSECT, "Starting a new track", value_range=(0.0, 1.0), widget="num", tier="expert"),
    Field(("insect_tracking", "new_track_suppress_scale"), float, 0.0, "Duplicate-track radius",
          "Stops a second track starting beside an insect that is already tracked, even "
          "one that missed this frame. The distance is the New-track distance plus this "
          "many body lengths of the tracked insect, so it follows insect size. 0 keeps the "
          "fixed distance only. Try 1.0-1.5 if one insect is being split into several tracks; "
          "too high may stop two insects feeding side by side from being tracked separately.",
          SEC_INSECT, "Starting a new track", value_range=(0.0, 5.0), widget="num", tier="expert"),
    Field(("insect_tracking", "new_track_pending_expiry_frames"), int, 5, "Pending expiry",
          "How long a possible new insect is remembered while waiting to be seen again. If "
          "it is not re-sighted within this many frames it is forgotten.",
          SEC_INSECT, "Starting a new track", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "new_track_pending_match_distance"), float, None,
          "Pending match distance",
          "How far away a new sighting may be and still count as the same possible insect. "
          "Best left unset: it then follows Jump distance (AI detector), which is tuned to "
          "how fast a real insect actually moves. Setting it tighter makes this check "
          "select for things that do not move, which is the opposite of what it is for.",
          SEC_INSECT, "Starting a new track", optional=True, value_range=(0.0, None),
          widget="num", widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "new_track_pending_speed_multiplier"), float, 2.0,
          "Pending speed multiplier",
          "Widens the matching distance above for a possible insect that is itself moving "
          "quickly, so a fast arrival keeps matching its own record instead of spawning "
          "several duplicates.",
          SEC_INSECT, "Starting a new track", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "new_track_pending_max_age_frames"), int, 60,
          "Pending max age",
          "The longest a possible new insect may keep collecting sightings before it is "
          "discarded outright, however recently it was last seen. A backstop against "
          "something slowly accumulating sightings forever.",
          SEC_INSECT, "Starting a new track", optional=True, value_range=(1, None), widget="num", widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "allow_fgbg_new_tracks"), bool, True, "Allow FGBG new tracks",
          "Whether something seen only by motion detection, and never confirmed by the AI "
          "detector, may start a new track at all. Turn off to require AI evidence for "
          "every track: the strongest single defence against wind and debris, at the cost "
          "of missing insects your model does not recognise.",
          SEC_INSECT, "Starting a new track", optional=True, widget="bool"),

    Field(("insect_tracking", "kalman_initial_covariance"), float, None, "Initial covariance",
          "How unsure the motion predictor is about where a brand-new insect is. Higher = "
          "it trusts the first few detections more than its own guess. Only used when "
          "Motion prediction is Kalman or EKF.",
          SEC_INSECT, "Kalman filter", optional=True, value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "kalman_process_noise"), float, None, "Process noise",
          "How much the motion predictor trusts its own guess rather than the camera. Low = "
          "it assumes insects fly smoothly and irons out jitter. High = it follows every "
          "detection closely, including noisy ones. Only used when Motion prediction is "
          "Kalman or EKF.",
          SEC_INSECT, "Kalman filter", optional=True, value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "kalman_observation_noise"), float, None, "Observation noise",
          "How much the motion predictor trusts each new detection. Higher = it treats "
          "detections as noisy and leans on its own smooth prediction instead. Only used "
          "when Motion prediction is Kalman or EKF.",
          SEC_INSECT, "Kalman filter", optional=True, value_range=(0.0, None), widget="num", tier="expert"),

    Field(("insect_tracking", "dl_rescue_require_species_match"), bool, True,
          "DL rescue requires species match",
          "When a missing insect is picked up again by the AI detector at the widened "
          "search area, require the detector to agree it is the same species. Turn off if "
          "your model regularly confuses two of your classes but still follows the same "
          "physical insect correctly.",
          SEC_INSECT, "Starting a new track", optional=True, widget="bool", tier="expert"),
    Field(("insect_tracking", "missing_jump_scale_by_class"), list, None,
          "Missing rescue scale by class",
          "Give individual species their own value for Missing rescue scale, listed in the "
          "same order as your tracked labels. Lets one fast-flying species get a wider "
          "search area without loosening it for everything else. Leave blank to use the "
          "same value for all.",
          SEC_INSECT, "Starting a new track", optional=True, widget="text", tier="expert"),

    Field(("insect_tracking", "edge_analysis", "edge_pixels"), int, 40, "Edge pixels",
          "How close to the edge of the frame an insect must be, in pixels, to be treated "
          "as a border case. Insects near the edge are handled more carefully because they "
          "may be about to leave the scene.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None),
          widget="num", widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "edge_analysis", "max_edge_occlusions"), int, 32,
          "Max edge occlusions", "How long an insect near the frame edge may go missing "
                                 "before its track is ended. Usually shorter than the "
                                 "general allowance, because an insect at the edge has "
                                 "probably flown out of shot.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None),
          widget="num", widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "edge_analysis", "continious_analysis"), bool, False,
          "Continuous edge analysis", "Keeps re-examining insects near the frame edge on "
                                      "every frame, rather than only when they are first "
                                      "noticed there.",
          SEC_INSECT, "Edge / compressed video", widget="bool", tier="expert"),
    Field(("insect_tracking", "edge_analysis", "compressed_video_time_jump"), int, 100,
          "Edge compressed time jump",
          "For compressed video: how big a jump in recording time must be before insects "
          "near the frame edge are re-examined. Compressed video can skip long still "
          "periods, during which an insect at the edge has almost certainly gone.",
          SEC_INSECT, "Edge / compressed video", value_range=(0, None),
          widget="num", tier="expert"),

    Field(("insect_tracking", "spatial_filtering", "use_include_zone"), bool, False,
          "Restrict tracking to a region", "Only track insects inside a rectangle you "
                                           "choose, ignoring everything outside it. Use it "
                                           "to exclude a busy background such as a path or "
                                           "a neighbouring plot.",
          SEC_INSECT, "Spatial filtering", widget="bool"),
    Field(("insect_tracking", "spatial_filtering", "include_zone_coord"), list, [0, 0, 0, 0],
          "Include zone", "The rectangle to track inside, as two corners in source-video "
                          "pixels: left, top, then right, bottom.",
          SEC_INSECT, "Spatial filtering", widget="zone"),
    Field(("insect_tracking", "spatial_filtering", "use_exclude_zone"), bool, False,
          "Exclude a region", "Ignore insects inside a rectangle you choose. Use it to "
                              "blank out a single trouble spot - a rustling hedge, a moving "
                              "shadow - while still tracking everywhere else.",
          SEC_INSECT, "Spatial filtering", widget="bool"),
    Field(("insect_tracking", "spatial_filtering", "exclude_zone_coord"), list, [0, 0, 0, 0],
          "Exclude zone", "The rectangle to ignore, as two corners in source-video pixels: "
                          "left, top, then right, bottom.",
          SEC_INSECT, "Spatial filtering", widget="zone"),

    # -------------------------------------------------- Detection Models (insect)
    Field(("insect_tracking", "detector_properties", "dl_detection", "model"), str,
          "REPLACE_WITH_INSECT_MODEL_PATH.pt", "Model file",
          "The trained AI model file that finds your insects. YOLO models end in .pt, .onnx "
          "or .engine; RF-DETR models end in .pth.", SEC_MODELS, "Primary detector", widget="path",
          widget_opts={"kind": "file"}, tier="essential"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "architecture"), str,
          "auto", "Architecture", "Which kind of AI detector the model file is. “auto” "
                                  "works this out from the file extension and is almost "
                                  "always right.",
          SEC_MODELS, "Primary detector", choices=("auto", "yolo", "rfdetr"), widget="seg"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "detection_confidence"),
          list, [0.2], "Detection confidence", "How sure the AI detector must be before it "
                                               "reports an insect, from 0 to 1. Lower = "
                                               "finds more insects but more false ones. "
                                               "This is the single biggest lever on your "
                                               "results, and the right value differs for "
                                               "every model.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), widget="num_list", tier="essential"),
    Field(("insect_tracking", "detector_properties", "dl_detection",
           "detection_confidence_floor"), list, [0.05], "Confidence floor",
          "The weakest detection Polytrack will even look at; anything below this is thrown "
          "away. Kept lower than Detection confidence so that faint repeat sightings can "
          "still support a track that has already been confirmed once.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), widget="num_list"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "image_size", 0), int,
          1024, "Image width", "Width each frame is resized to before the AI detector sees "
                               "it. Should match what the model was trained at, or "
                               "detections will be poor.", SEC_MODELS, "Primary detector",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("insect_tracking", "detector_properties", "dl_detection", "image_size", 1), int,
          1024, "Image height", "Height each frame is resized to before the AI detector "
                                "sees it. Should match what the model was trained at.", SEC_MODELS, "Primary detector",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "use_fp16"), bool, False,
          "Use FP16", "Runs the AI detector at half precision, which is faster and uses "
                      "less memory on an NVIDIA graphics card. Has no effect on a CPU or an "
                      "Apple GPU.",
          SEC_MODELS, "Primary detector", widget="bool"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "motion_input"), bool, False,
          "Motion-aware input",
          "Feeds the AI detector the current frame together with how much it changed over "
          "the last two frames, instead of the plain colour picture. ONLY turn this on for a "
          "model that was trained on such images (see tools/export_motion_dataset.py); an "
          "ordinary model will give nonsense. Pair with steady-camera correction.",
          SEC_MODELS, "Primary detector", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "native_crops"), bool, False,
          "Native-resolution crops",
          "Also runs the AI detector on full-resolution windows around moving objects and "
          "tracked insects, then merges the results. Helps find small or distant insects "
          "that shrink to a few pixels when the whole frame is resized for the model. "
          "Costs extra detector calls on frames larger than the model's image size; has no "
          "effect on smaller frames.",
          SEC_MODELS, "Primary detector", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "native_crop_size"), int, 640,
          "Crop size", "Width and height of each full-resolution window.",
          SEC_MODELS, "Primary detector", value_range=(64, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "native_crop_max"), int, 6,
          "Max crops per frame", "The most windows examined on one frame. Lower = faster.",
          SEC_MODELS, "Primary detector", value_range=(1, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "iou_threshold"), float, 0,
          "NMS IoU threshold", "How much two overlapping boxes from the AI detector must "
                               "overlap before the weaker one is dropped as a duplicate. "
                               "0 drops any box that touches a stronger one, so two insects "
                               "side by side can be merged into one; 0.45-0.7 is typical. "
                               "Applies to YOLO models only - RF-DETR removes its own "
                               "duplicates and ignores this.",
          SEC_MODELS, "Primary detector", value_range=(0.0, 1.0), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "optimize_for_inference"),
          bool, False, "Optimize for inference",
          "Compiles an RF-DETR model once when it loads, making every later frame faster at "
          "the cost of a slower start. Ignored by YOLO models.", SEC_MODELS, "Primary detector", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "rfdetr_variant"), str,
          None, "RF-DETR variant",
          "The size of RF-DETR model this file holds. Only needed if loading fails with "
          "“Could not infer model class”, which means the file does not record its own "
          "size.", SEC_MODELS, "Primary detector", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text", tier="expert"),
    Field(("insect_tracking", "detector_properties", "dl_detection", "class_id_offset"), int,
          0, "Class ID offset",
          "Shifts every class number the model reports by this amount. Some exported models "
          "number their classes one higher than expected; set this to 1 if all your "
          "detections are being read as the wrong species.",
          SEC_MODELS, "Primary detector", optional=True, widget="num", tier="expert"),

    Field(("insect_tracking", "detectors"), list, ["dl_detection", "fgbg_detection"],
          "Enable secondary verification",
          "Which detection methods run. The AI detector recognises the species you trained "
          "it on; motion detection finds anything that moves, which is cheap but easily "
          "fooled by wind; second-opinion verification re-checks each new detection with a "
          "second model before accepting it. At least one must stay switched on.",
          SEC_MODELS, "Secondary verification",
          choices=("dl_detection", "fgbg_detection", "secondary_verification"),
          widget="list_membership", widget_opts={"value": "secondary_verification"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "model"), str,
          "", "Model file",
          "The second AI model used to double-check new detections before they are "
          "accepted. Slower, but cuts down on false insects.",
          SEC_MODELS, "Secondary verification", widget="path", widget_opts={"kind": "file"}),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "architecture"),
          str, "auto", "Architecture", "Which kind of AI detector the second model file is. "
                                       "“auto” works it out from the file extension.",
          SEC_MODELS, "Secondary verification", choices=("auto", "yolo", "rfdetr"), widget="seg", tier="expert"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "detection_confidence"), list, [0.5], "Detection confidence",
          "How sure the second model must be to confirm a detection, from 0 to 1.", SEC_MODELS, "Secondary verification",
          value_range=(0.0, 1.0), widget="num_list"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "black_pixel_threshold"), float, 0.5, "Black pixel threshold",
          "Discards cut-outs that are mostly empty black. When an insect is right at the "
          "edge of the frame its cut-out is padded with black; above this fraction the "
          "second model refuses to judge it. 0.5 rejects anything more than half black.",
          SEC_MODELS, "Secondary verification", value_range=(0.0, 1.0),
          widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "image_size", 0),
          int, 640, "Image width", "Width each cut-out is resized to before the second "
                                   "model sees it. Should match what that model was trained "
                                   "at.", SEC_MODELS,
          "Secondary verification", value_range=(64, None), widget="num_index",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "image_size", 1),
          int, 640, "Image height", "Height each cut-out is resized to before the second "
                                    "model sees it. Should match what that model was "
                                    "trained at.", SEC_MODELS,
          "Secondary verification", value_range=(64, None), widget="num_index",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "secondary_verification", "rfdetr_variant"),
          str, None, "RF-DETR variant", "The size of RF-DETR model the second model file "
                                        "holds. Only needed if loading fails.",
          SEC_MODELS, "Secondary verification", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text", tier="expert"),
    Field(("insect_tracking", "detector_properties", "secondary_verification",
           "class_id_offset"), int, 0, "Class ID offset",
          "Shifts every class number the second model reports, exactly as for the main "
          "detector.",
          SEC_MODELS, "Secondary verification", optional=True, widget="num", tier="expert"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "model"), list,
          ["MOG2"], "Method", "How motion detection separates moving things from the still "
                              "background. MOG2 learns the background over time and copes "
                              "with gradual light changes; FrameDifference simply compares "
                              "consecutive frames, which is faster but noisier.",
          SEC_MODELS, "Motion detection", choices=("MOG2", "FrameDifference"),
          widget="seg_list", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "movement_threshold"),
          int, 80, "Movement threshold",
          "How much a pixel's brightness must change to count as movement, from 0 to 255. "
          "Lower = notices fainter movement, including more noise. Keep it below 127.",
          SEC_MODELS, "Motion detection", value_range=(0, 255), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "mog2_history"),
          int, 100, "MOG2 history",
          "How many recent frames the background model remembers. Longer = slower to absorb "
          "an insect that stops moving into the background, but slower to adapt when "
          "lighting changes. Only used by the MOG2 model.",
          SEC_MODELS, "Motion detection", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "mog2_var_threshold"),
          float, 100.0, "MOG2 variance threshold",
          "How far a pixel must differ from the learned background, in squared grey levels, "
          "before the background model calls it movement. Lower = more sensitive to faint "
          "or low-contrast insects and to noise; higher = steadier in wind and flicker. "
          "This is the setting that actually controls sensitivity for the MOG2 model - the "
          "Movement threshold above acts on an already-binary result.",
          SEC_MODELS, "Motion detection", value_range=(1, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "dilate_kernel_size"),
          int, 4, "Dilate kernel size", "Grows each patch of movement by this many pixels, "
                                        "so an insect broken into fragments is joined back "
                                        "into one patch.",
          SEC_MODELS, "Motion detection", value_range=(0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "warmup_frames"), int,
          5, "Warmup frames", "How many frames motion detection watches before it starts "
                              "reporting anything, so that it has learned what the still "
                              "background looks like.",
          SEC_MODELS, "Motion detection", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "downscale_factor"),
          (int, str), 1, "Downscale factor",
          "How much to shrink the frame before looking for movement. Higher = faster, but "
          "needs a bigger minimum blob size below to still catch anything - see the Min/max "
          "blob area setting. Set to Auto to have Polytrack work out the largest shrink that "
          "still finds something as small as your minimum blob size, recalibrated whenever "
          "your source resolution or that minimum changes. 1 means no shrinking.",
          SEC_MODELS, "Motion detection", value_range=(1, None), choices=("auto",),
          widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "downscale_max"), int,
          3, "Downscale ceiling (Auto)",
          "The largest shrink factor Auto is allowed to pick. Higher = lets Auto go faster "
          "on footage that can support it; lower = keeps Auto conservative. Rarely worth "
          "raising past 3 - a bigger shrink saves little further processing time and starts "
          "missing more insects.",
          SEC_MODELS, "Motion detection", value_range=(1, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "downscale_min_height"),
          int, 360, "Minimum processing height (Auto)",
          "Auto will never shrink the frame below this many rows, whatever shrink factor the "
          "minimum blob size would otherwise allow. Higher = keeps more detail on footage "
          "with very small insects, at some cost to speed; lower = allows a more aggressive "
          "shrink on tall source video.",
          SEC_MODELS, "Motion detection", value_range=(1, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "downscale_area_tolerance"), float, 1.0, "Detection floor tolerance (Auto)",
          "How exactly Auto must still be able to see your minimum blob size after "
          "shrinking, as a multiple of it. Higher = Auto accepts some loss of detection "
          "sharpness in exchange for extra speed; 1.0 = the shrunk frame must still resolve "
          "the minimum blob size exactly.",
          SEC_MODELS, "Motion detection", value_range=(1.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "refine_candidates_full_res"), bool, True, "Double-check at full resolution",
          "Re-measures every shrunk-frame detection against the original full-resolution "
          "picture before accepting it. Keeps positions and sizes accurate however much the "
          "frame was shrunk; turning it off is a little faster but reintroduces the size and "
          "position blur shrinking causes. Has no effect when Downscale factor is 1.",
          SEC_MODELS, "Motion detection", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "refine_roi_padding"),
          int, 16, "Double-check margin",
          "How much full-resolution margin is kept around each detection during that "
          "double-check, in pixels. Higher = more tolerant of a detection landing slightly "
          "off during the shrunk-frame pass, at a small extra cost; lower = faster but may "
          "clip a detection whose true position sits near the edge of the margin.",
          SEC_MODELS, "Motion detection", value_range=(0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "detect_shadows"), bool,
          False, "Detect shadows",
          "Asks the background model to label shadows separately. This only has any effect "
          "when Movement threshold is 127 or above; below that, shadow pixels already count "
          "as movement either way. MOG2 only.",
          SEC_MODELS, "Motion detection", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "show"), bool, False,
          "Show FGBG debug window", "Opens a window showing the raw motion-detection mask. "
                                    "A diagnostic view for working out why wind or shadows "
                                    "are being picked up. Needs a display, so it will fail "
                                    "or hang on a computing cluster.",
          SEC_MODELS, "Motion detection", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "clean_detections"),
          bool, False, "Clean detections",
          "Discards patches of movement that stay in the same place and stay the same size "
          "frame after frame - almost always a mark on the lens or a still object, not an "
          "insect.",
          SEC_MODELS, "Motion detection", widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "clean_distance_thresh"),
          float, 3.0, "Clean distance threshold",
          "How far a patch may drift between frames and still be judged the same still "
          "object, in pixels.",
          SEC_MODELS, "Motion detection", value_range=(0.0, None),
          widget="num", widget_opts={"unit": "px"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "clean_area_ratio_thresh"), float, 0.25, "Clean area ratio threshold",
          "How much a patch may change size between frames and still be judged the same "
          "still object, as a fraction of its area.",
          SEC_MODELS, "Motion detection", value_range=(0.0, None),
          widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "max_fgbg_candidates"),
          int, 500, "Max FGBG candidates",
          "Above this many patches of movement in a single frame, Polytrack starts dropping "
          "the least insect-like rather than trying to consider them all.",
          SEC_MODELS, "Motion detection", value_range=(1, None),
          widget="num", tier="expert"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_ema_alpha"),
          float, 0.05, "Baseline adaptation rate",
          "How fast Polytrack re-learns what a calm scene looks like. It keeps a running "
          "sense of normal background movement so it can spot a gust. Higher = adapts "
          "within seconds, so a long steady breeze becomes the new “calm”. Lower = "
          "remembers the calm baseline for minutes.", SEC_MODELS, "Windy footage - automatic handling", value_range=(0.001, 1.0),
          widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_gain"), float,
          40.0, "Activity gain",
          "How strongly extra movement in the scene tightens the checks for starting a new "
          "track. Higher = reacts sharply to a gust; lower = barely reacts at all.",
          SEC_MODELS, "Windy footage - automatic handling", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "activity_scale_cap"),
          float, 4.0, "Activity scale ceiling", "A ceiling on how strict that wind reaction "
                                                "may become, however violent the gust.",
          SEC_MODELS, "Windy footage - automatic handling", value_range=(1.0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "candidate_thin_growth"),
          float, 1.5, "Thinning growth",
          "When there are too many patches of movement, how quickly the minimum size is "
          "raised on each pass to thin them out. Higher = thins more aggressively per pass.",
          SEC_MODELS, "Windy footage - automatic handling", value_range=(1.01, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "candidate_thin_max_steps"), int, 5, "Thinning max steps",
          "How many thinning passes to try before simply keeping the largest patches and "
          "discarding the rest.",
          SEC_MODELS, "Windy footage - automatic handling", value_range=(1, None), widget="num", tier="expert"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_yolo_only"), bool,
          False, "Enable wind mode",
          "In frames that look wind-blown, let the AI detector decide first and accept "
          "motion detection only where it closely agrees. Turn on for footage with moving "
          "foliage.", SEC_MODELS, "Windy footage - strict mode",
          widget="bool"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_excess_blob_margin"),
          int, 5, "Excess blob margin",
          "How many more patches of movement than tracked insects a frame must contain "
          "before it is even considered windy.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(0, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_dispersion_grid"),
          int, 8, "Dispersion grid size",
          "The frame is divided into this many squares across and down to measure how "
          "spread out the movement is. A finer grid picks up smaller clumps.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(2, None), widget="num", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_min_cell_fraction"),
          float, 0.2, "Wind sensitivity (scene-wide)",
          "How widely movement must be spread across the whole frame before it is called "
          "wind. Higher setting = calls it wind sooner. This is the check for scene-wide "
          "sway.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(0.0, 1.0), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "wind_cluster_blob_threshold"), int, 6, "Wind sensitivity (local clump)",
          "How densely movement must pack into one part of the frame before it is called "
          "wind. Higher setting = calls it wind sooner. This is the check for a single "
          "rustling bush.", SEC_MODELS, "Windy footage - strict mode",
          value_range=(1, None), widget="num"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection",
           "wind_fallback_gate_scale"), float, 0.5, "FGBG rescue leniency",
          "In wind mode, how close a patch of movement must land to where an insect was "
          "expected before it is trusted, as a fraction of the normal search area. Higher = "
          "more insects kept through gusts, more risk of following blowing foliage. Lower = "
          "safer, but loses more tracks.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(0.0, None), widget="num", tier="expert"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_hold_frames"),
          int, 10, "Wind hold",
          "Once a frame is called windy, keep treating the next frames as windy for this "
          "many frames. Gusts flicker on and off; without a hold, tracking flips between "
          "strict and normal mode every few frames and lets blowing foliage in during the "
          "gaps. 0 = no hold.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(0, None), widget="num", widget_opts={"unit": "frames"}, tier="expert"),

    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_baseline_frames"),
          int, 300, "Wind baseline window",
          "How many recent frames are used to learn what a calm frame looks like at this "
          "site. Wind is only called when the excess movement is above that calm level plus "
          "the margin, so a site with constant background shimmer is not stuck in wind mode. "
          "0 = use the margin alone.",
          SEC_MODELS, "Windy footage - strict mode",
          value_range=(0, None), widget="num", widget_opts={"unit": "frames"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_size_check"), bool, True,
          "Wind size check",
          "In wind mode, do not let a patch of movement start a new track if its size is far "
          "from that of insects the AI detector has confirmed here (under a quarter or over "
          "four times the typical size). Takes effect once 30 insects have been confirmed.",
          SEC_MODELS, "Windy footage - strict mode", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_local"), bool, False,
          "Wind: calm areas keep tracking",
          "In wind mode, movement in parts of the picture away from the windy patches can still "
          "start a new track (it still faces the size check and the sightings requirement). "
          "Off keeps the whole picture AI-detector-only while wind mode is on.",
          SEC_MODELS, "Windy footage - strict mode", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "wind_local_cell_blobs"), int, 3,
          "Wind: blobs that make an area windy",
          "With 'Wind: calm areas keep tracking' on, a grid cell holding this many movement "
          "blobs (or sitting beside one that does) counts as a windy patch.",
          SEC_MODELS, "Windy footage - strict mode", value_range=(1, None), widget="num",
          widget_opts={"unit": "blobs"}, tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "local_activity"), bool, False,
          "Measure activity per area",
          "Judges how busy the scene is separately for each part of the picture, so a gust in "
          "one corner raises the sightings needed to start a track there and nowhere else. "
          "Off uses one figure for the whole frame.",
          SEC_MODELS, "Windy footage - strict mode", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "stabilise"), bool, False,
          "Steady a shaking camera",
          "Measures how far the whole picture has shifted since the first frame and shifts "
          "it back before looking for movement, so a camera knocked by wind or a tripod "
          "that wobbles does not make every edge look like an insect. Corrects sideways and "
          "up-down shifts only.",
          SEC_MODELS, "Motion detection", widget="bool", tier="expert"),
    Field(("insect_tracking", "detector_properties", "fgbg_detection", "normalise_illumination"), bool, False,
          "Even out brightness steps",
          "Scales each frame so its overall brightness stays steady, which stops a cloud "
          "passing over or a camera exposure change from lighting up the whole frame as "
          "movement. Slow daylight changes are still handled by the background model.",
          SEC_MODELS, "Motion detection", widget="bool", tier="expert"),

    # ============================================================= Flower Tracking
    Field(("flower_tracking", "track"), bool, False, "Track flowers",
          "Find flowers as well as insects, and record which flowers each insect visits. "
          "Needs either its own trained flower model or a folder of flower positions you "
          "marked by hand. Costs a second model in graphics memory, but it runs rarely, "
          "so it adds little to processing time.", SEC_FLOWER, "Tracking", widget="bool", tier="essential"),
    Field(("flower_tracking", "labels"), list, ["flower"], "Flower species",
          "The names of the flower types you want to find, for example “strawberry”. Each "
          "gets its own colour in the output video when there is more than one.",
          SEC_FLOWER, "Tracking", widget="tags", tier="essential"),
    Field(("flower_tracking", "classes"), list, [0], "Flower class IDs",
          "The number your flower model uses internally for each name above, in the same "
          "order.",
          SEC_FLOWER, "Tracking", widget="tags", tier="essential"),
    Field(("flower_tracking", "position_source"), str, "detection", "Position source",
          "Where flower positions come from. “detection” runs a trained flower model on the "
          "video; “annotation” reads positions you marked by hand.",
          SEC_FLOWER, "Tracking", choices=("detection", "annotation"), widget="seg"),
    Field(("flower_tracking", "annotation_directory"), str, "", "Annotation directory",
          "The folder of hand-marked flower position files, used when Position source is "
          "set to annotation.",
          SEC_FLOWER, "Tracking", widget="path", widget_opts={"kind": "dir"}),
    Field(("flower_tracking", "detector_properties", "model"), str,
          "REPLACE_WITH_FLOWER_MODEL_PATH.pt", "Model file",
          "The trained AI model file that finds your flowers. YOLO models end in .pt, .onnx "
          "or .engine; RF-DETR models end in .pth.", SEC_FLOWER, "Tracking", widget="path",
          widget_opts={"kind": "file"}, tier="essential"),
    Field(("flower_tracking", "detector_properties", "architecture"), str, "auto",
          "Architecture", "Which kind of AI detector the flower model file is. “auto” works "
                          "it out from the file extension.",
          SEC_FLOWER, "Tracking", choices=("auto", "yolo", "rfdetr"), widget="seg"),
    Field(("flower_tracking", "detector_properties", "rfdetr_variant"), str, None,
          "RF-DETR variant", "The size of RF-DETR model the flower model file holds. Only "
                             "needed if loading fails.",
          SEC_FLOWER, "Tracking", optional=True,
          choices=("nano", "small", "medium", "base", "large"), widget="text", tier="expert"),
    Field(("flower_tracking", "detector_properties", "class_id_offset"), int, 0,
          "Class ID offset", "Shifts every class number the flower model reports, exactly "
                             "as for the insect detector.",
          SEC_FLOWER, "Tracking", optional=True, widget="num", tier="expert"),
    Field(("flower_tracking", "detector_properties", "detection_confidence"), float, 0.1,
          "Detection confidence", "How sure the flower detector must be before it reports a "
                                  "flower, from 0 to 1.",
          SEC_FLOWER, "Tracking", value_range=(0.0, 1.0), widget="num"),
    Field(("flower_tracking", "detection_interval"), int, 4000, "Detection interval",
          "How often to look for flowers again. Flowers barely move, so this can be far "
          "less frequent than insect detection - the default is roughly every couple of "
          "minutes of footage.", SEC_FLOWER, "Tracking",
          value_range=(1, None), widget="num", widget_opts={"unit": "frames"}),
    Field(("flower_tracking", "detector_properties", "image_size", 0), int, 1024,
          "Image width", "Width each frame is resized to before the flower detector sees "
                         "it. Should match what the model was trained at.", SEC_FLOWER, "Tracking",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}),
    Field(("flower_tracking", "detector_properties", "image_size", 1), int, 1024,
          "Image height", "Height each frame is resized to before the flower detector sees "
                          "it. Should match what the model was trained at.", SEC_FLOWER, "Tracking",
          value_range=(64, None), widget="num_index", widget_opts={"unit": "px"}, tier="expert"),
    Field(("flower_tracking", "detector_properties", "use_fp16"), bool, False, "Use FP16",
          "Runs the flower detector at half precision, which is faster on an NVIDIA "
          "graphics card. Has no effect on a CPU or an Apple GPU.",
          SEC_FLOWER, "Tracking", widget="bool", tier="expert"),
    Field(("flower_tracking", "detector_properties", "iou_threshold"), float, 0.95,
          "NMS IoU threshold",
          "How much two overlapping flower boxes must overlap before the weaker one is "
          "dropped as a duplicate. Applies to YOLO models only.",
          SEC_FLOWER, "Tracking", value_range=(0.0, 1.0), widget="num", tier="expert"),
    Field(("flower_tracking", "detector_properties", "optimize_for_inference"), bool, False,
          "Optimize for inference",
          "Compiles an RF-DETR flower model once when it loads, making later frames faster. "
          "Ignored by YOLO models.",
          SEC_FLOWER, "Tracking", widget="bool", tier="expert"),
    Field(("flower_tracking", "prediction_method"), str, "ConstantVelocity",
          "Prediction method", "How a flower's position is carried forward between "
                               "detections. Flowers barely move, so there is only one "
                               "option.",
          SEC_FLOWER, "Tracking", choices=("ConstantVelocity",), widget="seg", tier="expert"),

    Field(("flower_tracking", "flower_smoothing_half_life_seconds"), float, 60.0,
          "Smoothing half-life",
          "How quickly a flower's recorded position follows a new detection. After this "
          "many seconds the stored position has moved half way towards the new one. Higher "
          "= steadier in wind, slower to follow a flower that really has moved.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}, tier="expert"),
    Field(("flower_tracking", "match_distance"), float, 40.0, "Match distance floor",
          "How far a new detection may be from a known flower and still count as the same "
          "flower, for a flower whose size is not yet known.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("flower_tracking", "match_radius_scale"), float, 2.0, "Match radius scale",
          "Lets the matching distance above grow with the flower's own size, so large "
          "flowers get more room than small ones.",
          SEC_FLOWER, "Position smoothing", value_range=(0.0, None), widget="num", tier="expert"),

    Field(("flower_tracking", "visit_dwell_open_seconds"), float, 0.3, "Visit open dwell",
          "How long an insect must stay within a flower's area before it counts as a visit. "
          "Stops an insect that merely passes overhead being recorded as visiting.",
          SEC_FLOWER, "Visit detection", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}),
    Field(("flower_tracking", "visit_dwell_close_seconds"), float, 0.5, "Visit close dwell",
          "How long an insect must stay away before a visit is recorded as over. Stops one "
          "visit being split in two when tracking flickers.",
          SEC_FLOWER, "Visit detection", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "s"}),

    Field(("flower_tracking", "output_shape"), str, "Circle", "Output shape",
          "Whether flowers are shaded as circles or as rectangles in the output video.", SEC_FLOWER, "Shading",
          choices=("Circle", "Box"), widget="seg"),
    Field(("flower_tracking", "border_extension"), float, 2.5, "Border extension",
          "Enlarges each flower's area by this multiple when deciding whether an insect is "
          "on it. At 2.5, an insect within 2.5 times the flower's own radius counts as "
          "visiting.", SEC_FLOWER, "Shading",
          value_range=(0.1, None), widget="num"),
    Field(("flower_tracking", "mark_insects_on_flower"), bool, True,
          "Mark insects on flower", "Highlights insects in the output video while they are "
                                    "on a flower, so visits are easy to pick out when "
                                    "reviewing.",
          SEC_FLOWER, "Shading", widget="bool"),
    Field(("flower_tracking", "show_border_extension"), bool, True, "Show border extension",
          "Draws the enlarged visit area in the output video, not just the flower itself. "
          "Useful for checking whether Border extension is set sensibly.",
          SEC_FLOWER, "Shading", widget="bool", tier="expert"),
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
          "After tracking finishes, automatically run the track-joining step that "
          "reconnects fragments of the same insect's path. Desktop app only - when running "
          "from the command line, run tools/stitch_tracks.py yourself.",
          SEC_STITCH, "General", widget="bool"),
    Field(("stitching", "max_gap_frames"), int, 60, "Max gap frames",
          "The longest break between two track fragments that is worth trying to bridge. "
          "Longer gaps are left as separate tracks.",
          SEC_STITCH, "General", value_range=(1, None), widget="num",
          widget_opts={"unit": "frames"}),
    Field(("stitching", "jump_distance"), float, 35, "Jump distance",
          "How far apart two track fragments may be, in pixels, to be joined when there is "
          "no gap between them. The allowance grows with the length of the gap and the "
          "insect's speed.",
          SEC_STITCH, "General", value_range=(0.0, None), widget="num", widget_opts={"unit": "px"}),
    Field(("stitching", "species_strict"), bool, True, "Species strict",
          "Refuse to join two fragments the AI detector identified as different species. "
          "Turn off only if your model regularly confuses two of your classes.",
          SEC_STITCH, "General", widget="bool"),

    Field(("stitching", "gate_speed_multiplier"), float, 2.0, "Speed multiplier",
          "Extra joining distance allowed per pixel-per-frame of the first fragment's exit "
          "speed, so a fast-moving insect can be joined across a wider gap.",
          SEC_STITCH, "Adaptive gate", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("stitching", "gate_missing_growth_px"), float, 5.0, "Missing-frame growth",
          "Extra joining distance allowed for each frame of the gap being bridged.",
          SEC_STITCH, "Adaptive gate", value_range=(0.0, None), widget="num",
          widget_opts={"unit": "px"}, tier="expert"),
    Field(("stitching", "gate_missing_growth_cap_frames"), int, 10, "Growth cap",
          "Once the gap is this long, the joining distance stops growing with it.",
          SEC_STITCH, "Adaptive gate", value_range=(0, None), widget="num",
          widget_opts={"unit": "frames"}, tier="expert"),
    Field(("stitching", "gate_max_multiplier"), float, 3.0, "Gate ceiling",
          "A hard ceiling on the joining distance, as a multiple of Jump distance.",
          SEC_STITCH, "Adaptive gate", value_range=(1.0, None), widget="num", tier="expert"),

    Field(("stitching", "heading_max_deg"), float, 150, "Heading hard cutoff",
          "How sharp a turn an insect is allowed to make across a gap. When joining two "
          "fragments, the second must not sit more than this many degrees off the direction "
          "the first was travelling. 150° allows almost any turn including a near-reversal; "
          "90° allows only forward-ish continuations.", SEC_STITCH, "Plausibility ranking",
          value_range=(0.0, 180.0), widget="num", widget_opts={"unit": "deg"}, tier="expert"),
    Field(("stitching", "w_heading"), float, 2.0, "Heading cost weight",
          "How strongly a change of direction counts against joining two fragments. This is "
          "the main signal used to choose between competing joins. Higher = strongly "
          "prefers joins that carry straight on.",
          SEC_STITCH, "Plausibility ranking", value_range=(0.0, None), widget="num", tier="expert"),
    Field(("stitching", "w_appearance"), float, 0.0, "Appearance cost weight",
          "How strongly the two fragments needing to look alike counts towards joining "
          "them. 0 switches the appearance check off, which is the default.",
          SEC_STITCH, "Plausibility ranking", value_range=(0.0, None),
          widget="num", tier="expert"),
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


# One short, plain-language note per Setup-screen group, explaining what
# the group is FOR before the user meets its individual fields. Keyed by
# the exact title the Setup screen passes to _group() - a few UI groups
# split one schema group in two (spatial filtering's include/exclude
# boxes), so this is keyed by the on-screen heading rather than by
# Field.group. A group with no entry here simply renders no note.
GROUP_NOTES: dict[str, str] = {
    "Which tracks get saved":
        "Every saved track is a mix of sightings by the AI detector and sightings "
        "by motion detection alone. A track is marked verified once enough of that "
        "evidence came from the AI detector; below the bar it is saved as "
        "unverified, and with no AI evidence at all as motion-only. Nothing here "
        "deletes tracks - it decides how they are labelled.",
    "Following an insect through a gap":
        "When an insect is missed for a frame or two, Polytrack widens the area it "
        "searches rather than ending the track. These settings control how much "
        "wider, and for how long.",
    "Starting a new track":
        "Something newly seen does not become a track straight away - it has to be "
        "seen again a few times first. This is the main defence against a single "
        "wind-blown leaf turning into an insect.",
    "Kalman filter":
        "Only used when Motion prediction above is set to Kalman or EKF.",
    "Motion detection":
        "Motion detection compares each frame against the still background. It is "
        "far cheaper than the AI detector and catches insects your model was never "
        "trained on, but on its own it cannot tell an insect from a blowing leaf.",
    "Secondary verification":
        "An optional second model that re-checks each new detection before it is "
        "accepted. Slower, but it removes false insects that the main detector was "
        "confident about.",
    "Windy footage - automatic handling":
        "Polytrack watches how much of the scene is moving and quietly gets "
        "stricter about starting new tracks during a gust, instead of throwing away "
        "every motion detection in the frame.",
    "Windy footage - strict mode":
        "When a frame's movement looks like wind-blown foliage - either the whole "
        "scene swaying, or many patches packed into one spot such as a single "
        "rustling bush - the AI detector gets first say on every tracked insect. An "
        "insect the AI detector misses can still be rescued by motion detection, "
        "but only very close to where it was expected; looser matches are dropped "
        "rather than allowed to invent tracks.",
    "Spatial filtering - include zone":
        "Restrict tracking to one rectangle of the frame. Everything outside it is "
        "ignored completely.",
    "Spatial filtering - exclude zone":
        "Blank out one rectangle of the frame - a rustling hedge, a moving shadow - "
        "while still tracking everywhere else.",
    "Edge / compressed video":
        "Insects near the edge of the frame are handled separately, because they "
        "may be about to leave the scene entirely.",
    "Position smoothing":
        "Flowers drift between re-detections as they move in the wind or turn "
        "towards the sun, so a flower's recorded position eases towards each new "
        "detection instead of jumping straight to it.",
    "Visit detection":
        "A visit is only confirmed after the insect has stayed a moment, and only "
        "ends after it has been away a moment, so a flicker in tracking cannot "
        "invent a visit or split one in two.",
    "Adaptive gate":
        "How far apart two fragments may be and still be joined. The allowance "
        "grows with the length of the gap and with how fast the insect was "
        "travelling.",
    "Plausibility ranking":
        "When several joins are possible, these decide which is most believable - "
        "mainly by how sharply the insect would have had to turn.",
}


# Some Setup-screen rows present two schema fields as one control (a
# width x height pair, a min -> max range). Neither field's own help
# describes the combined row, so the composite text lives here, keyed by
# the shared parent path - ("insect_tracking", "blob_area_range") is
# synthetic (min_blob_area/max_blob_area are two independent keys, not a
# list) and exists only as a lookup handle for that row.
COMPOSITE_HELP: dict[tuple, str] = {
    ("output", "resolution"):
        "Size of the annotated output video, in pixels. Larger = more detail "
        "and a much bigger file. Leave this matching your source video unless "
        "you need smaller files.",
    ("insect_tracking", "blob_area_range"):
        "The smallest and largest a patch of movement may be, in pixels, to be "
        "considered a possible insect. Anything smaller is treated as sensor "
        "noise, anything larger as a swaying branch or a shadow. Set these from "
        "how big your insects actually look on screen.",
    ("insect_tracking", "detector_properties", "dl_detection", "image_size"):
        "Size each frame is resized to before the AI detector sees it. Should match "
        "what the model was trained at, or detections will be poor. Give two numbers "
        "(width, height) to fix both, or write a single number in the config file "
        "(image_size: 1280) to set only the longer side and keep the picture's shape.",
    ("insect_tracking", "detector_properties", "secondary_verification", "image_size"):
        "Size each cutout is resized to before the second-opinion detector sees "
        "it. Should match what that model was trained at.",
    ("flower_tracking", "detector_properties", "image_size"):
        "Size each frame is resized to before the flower detector sees it. "
        "Should match what the model was trained at.",
}


# Path -> help, for the UI to render as a field's subtitle. Before this,
# every Setup-screen _add() call carried its own hand-written `desc`
# string independent of the same field's Field.help here, and the two had
# already drifted apart (iou_threshold, activity_scale_cap and
# wind_min_cell_fraction each said materially different things in the two
# places). The UI now renders Field.help, so there is one string per field
# and docs/configuration.md cannot disagree with the screen.
_HELP_BY_PATH: dict[tuple, str] = {f.path: f.help for f in SCHEMA}


_UNIT_BY_PATH: dict[tuple, str] = {
    f.path: f.widget_opts.get("unit", "") for f in SCHEMA}


def unit_for(path) -> str:
    """The declared unit of a field ("frames", "px", "s"), or "".

    Read from the schema rather than off the widget: Stepper renders its
    unit into a QLabel without keeping it as an attribute, so there is
    nothing to interrogate on the control itself."""
    key = tuple(path)
    if key in _UNIT_BY_PATH:
        return _UNIT_BY_PATH[key]
    if key and isinstance(key[-1], int) and key[:-1] in _UNIT_BY_PATH:
        return _UNIT_BY_PATH[key[:-1]]
    return ""


def help_for(path) -> str:
    """Field.help for a dotted-path tuple/list, or "" if undeclared.

    A composite row bound to one element of a list field (e.g. a zone
    grid's four Steppers, a WxH pair) falls back to the list's own path
    with the trailing index dropped, matching _is_advanced_path()."""
    key = tuple(path)
    if key in COMPOSITE_HELP:
        return COMPOSITE_HELP[key]
    if key in _HELP_BY_PATH:
        return _HELP_BY_PATH[key]
    if key and isinstance(key[-1], int) and key[:-1] in _HELP_BY_PATH:
        return _HELP_BY_PATH[key[:-1]]
    return ""
