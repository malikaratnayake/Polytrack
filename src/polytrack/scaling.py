"""
scaling.py
==========
Rescale pixel-, area- and frame-valued settings to the video being processed
(report item 10).

Without this, every pixel setting (jump distance, blob areas, kernels, edge
margins) and every frame setting (occlusion budgets, pending expiry) silently
assumes the resolution and frame rate it was tuned at, and has to be retuned
for each camera. With `insect_tracking.reference_width` (and optionally
`reference_fps`) set, a config tuned once is converted at run time:

    k       = video_width / reference_width        (pixels)
    k_fps   = video_fps   / reference_fps          (frames)

    pixel distances           x k
    areas                     x k^2
    pixel-per-frame speeds    x k / k_fps          (jump distance, gate growth)
    frame counts              x k_fps

Both keys default to unset, which leaves every value untouched. The scaled
values are recorded in run_summary.json so a run is reproducible from its
own output.

Not rescaled on purpose: detector image sizes (set by the model, not the
camera), downscale_min_height (already a processing-resolution rule), and
anything already in seconds.
"""

from __future__ import annotations

import copy

# Paths are relative to the insect_tracking section.
PIXELS = (
    ("new_track_distance_thresh",),
    ("new_track_pending_match_distance",),
    ("stationary_verified_max_displacement",),
    ("stationary_verified_min_spread",),
    ("edge_analysis", "edge_pixels"),
    ("detector_properties", "fgbg_detection", "dilate_kernel_size"),
    ("detector_properties", "fgbg_detection", "refine_roi_padding"),
    ("detector_properties", "fgbg_detection", "clean_distance_thresh"),
)
AREAS = (
    ("min_blob_area",),
    ("max_blob_area",),
)
SPEEDS = (   # pixels per frame
    ("jump_distance",),            # a list: every entry is a distance per frame
    ("gate_missing_growth_px",),
)
FRAMES = (
    ("detection_interval",),
    ("min_track_length",),
    ("max_occlusions",),
    ("max_occlusions_on_flower",),
    ("gate_missing_growth_cap_frames",),
    ("new_track_pending_expiry_frames",),
    ("lowconf_fill_max_frames",),
    ("online_relink_frames",),
    ("new_track_pending_max_age_frames",),
    ("edge_analysis", "max_edge_occlusions"),
    ("detector_properties", "fgbg_detection", "mog2_history"),
    ("detector_properties", "fgbg_detection", "warmup_frames"),
)
FLOWER_PIXELS = (("match_distance",),)

_SENTINEL = object()


def _get(d: dict, path: tuple):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return _SENTINEL
        cur = cur[key]
    return cur


def _set(d: dict, path: tuple, value) -> None:
    cur = d
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = value


def _scale_value(value, factor: float, as_int: bool, minimum: float):
    if isinstance(value, (list, tuple)):
        return [_scale_value(v, factor, as_int, minimum) for v in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    scaled = value * factor
    if as_int:
        return max(int(minimum), int(round(scaled)))
    return scaled


def scale_factors(video_width: int, video_fps: float,
                  reference_width: float | None, reference_fps: float | None) -> tuple[float, float]:
    """(pixel factor k, frame-rate factor k_fps); either is 1.0 when its
    reference is unset."""
    k = float(video_width) / float(reference_width) if reference_width else 1.0
    k_fps = float(video_fps) / float(reference_fps) if reference_fps else 1.0
    return k, k_fps


def rescale_config(insect: dict, flower: dict | None, video_width: int, video_fps: float) -> tuple[dict, dict | None, dict]:
    """Return (insect, flower, report) with scaled copies. `report` lists
    every changed value as {dotted.path: [before, after]} plus the factors,
    and is empty when no reference is configured."""
    ref_w = insect.get("reference_width")
    ref_fps = insect.get("reference_fps")
    k, k_fps = scale_factors(video_width, video_fps, ref_w, ref_fps)
    if k == 1.0 and k_fps == 1.0:
        return insect, flower, {}

    insect = copy.deepcopy(insect)
    flower = copy.deepcopy(flower) if flower is not None else None
    changes: dict[str, list] = {}

    def apply(section: dict, prefix: str, paths, factor: float, as_int: bool, minimum: float = 1):
        for path in paths:
            before = _get(section, path)
            if before is _SENTINEL or before is None:
                continue
            after = _scale_value(before, factor, as_int, minimum)
            if after != before:
                _set(section, path, after)
                changes[prefix + ".".join(path)] = [before, after]

    apply(insect, "insect_tracking.", PIXELS, k, as_int=False)
    apply(insect, "insect_tracking.", AREAS, k * k, as_int=False)
    apply(insect, "insect_tracking.", SPEEDS, k / k_fps, as_int=False)
    apply(insect, "insect_tracking.", FRAMES, k_fps, as_int=True)
    if flower is not None:
        apply(flower, "flower_tracking.", FLOWER_PIXELS, k, as_int=False)

    # Integer-valued pixel settings stay integers.
    for path in (("detector_properties", "fgbg_detection", "dilate_kernel_size"),
                 ("detector_properties", "fgbg_detection", "refine_roi_padding"),
                 ("edge_analysis", "edge_pixels")):
        value = _get(insect, path)
        if value is not _SENTINEL and isinstance(value, float):
            _set(insect, path, max(1, int(round(value))))
            changes["insect_tracking." + ".".join(path)][1] = _get(insect, path)

    # The FGBG majority-filter window is a pixel size too (21 px at the
    # reference). It is derived here rather than exposed as a setting: a
    # fixed 21 px window erases any insect smaller than about 15 px across,
    # which is every insect in a low-resolution video.
    if k != 1.0:
        fgbg = insect.setdefault("detector_properties", {}).setdefault("fgbg_detection", {})
        ksize = max(3, int(round(21 * k)))
        ksize += 1 - ksize % 2
        fgbg["base_majority_ksize"] = ksize
        changes["insect_tracking.detector_properties.fgbg_detection.base_majority_ksize"] = [21, ksize]

    report = {"pixel_factor": k, "frame_factor": k_fps, "reference_width": ref_w,
              "reference_fps": ref_fps, "video_width": video_width, "video_fps": video_fps,
              "changes": changes}
    return insect, flower, report
