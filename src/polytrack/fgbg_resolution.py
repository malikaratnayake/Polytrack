"""
fgbg_resolution.py
===================
Pure calibration and parameter-derivation helpers for FGBG's downscale
factor. Extracted from insect_tracker.py's FGBG_Detector so the resolution
policy can be unit-tested without a video, an OpenCV window, or a
constructed detector - see docs/low-res-fgbg-plan.md.

Nothing here holds state (no MOG2 model, no per-instance kernels) or reads
a Polytrack Config object - every function takes and returns plain
Python/numpy values, which is what makes select_downscale() safe to call
from FGBG_Detector's __init__ (or lazily, on the first real frame) without
constructing anything else first.

Two things this module intentionally does NOT do:
  - It never rescales association gates, jump_distance, or anything else
    downstream of blob detection. process_foreground_blobs already
    rescales every blob's centroid/box back to full-resolution coordinates
    before anything else sees it (see insect_tracker.py) - this module
    only concerns itself with the FGBG stage's own internal parameters
    (dilation kernel, majority-filter window) and with picking a downscale
    factor in the first place. See docs/low-res-fgbg-plan.md §1.1/§4.
  - It never claims to model a real foreground mask exactly. The synthetic
    probe below is a solid square - a deliberate idealisation (real masks
    are ragged) that establishes ordering and mechanism ("does factor 3
    still resolve an insect this small"), not an exact detection floor.
    Validate any chosen factor against real footage
    (tools/fgbg_keyimage.py --sweep-downscale) before trusting it blindly.
"""

from __future__ import annotations

import cv2
import numpy as np

# The majority-filter window FGBG_Detector.detect_foreground_blobs has
# always used at downscale_factor == 1 (a pixel survives only if the
# majority of a 21x21 neighbourhood around it is foreground). Scaling the
# dilation kernel alone (the old downscale_factor path's only adjustment)
# without also scaling this window is what let a downscaled frame's
# minimum detectable insect balloon silently - see docs/low-res-fgbg-plan.md
# §1.2/§1.3 for the measurements behind this module's existence.
BASE_MAJORITY_KSIZE = 21


def derive_stage_params(downscale_factor: int, dilate_kernel_size: int,
                         base_majority_ksize: int = BASE_MAJORITY_KSIZE) -> tuple[int, int]:
    """
    Scale the dilation kernel size and the post-dilate majority-filter
    window together for a given downscale_factor, both expressed in
    processing-resolution pixels (i.e. after the frame itself has already
    been shrunk by downscale_factor).

    The dilation kernel uses round() with a floor of 1, replacing the old
    int(dilate_kernel_size / downscale_factor), which silently degenerates
    to a 1x1 no-op at downscale_factor 3-4 and an empty kernel (silently
    substituted by OpenCV's own 3x3 default) at downscale_factor >= 5.

    The majority window is kept odd (cv2.boxFilter's anchor assumes a
    centred, odd-sized window) and at least 3, or the "more than half the
    window" majority threshold in detect_foreground_blobs degenerates too.
    """
    if downscale_factor < 1:
        raise ValueError(f"downscale_factor must be >= 1, got {downscale_factor}")

    dilate_s = max(1, round(dilate_kernel_size / downscale_factor))

    ksize_s = max(3, round(base_majority_ksize / downscale_factor))
    if ksize_s % 2 == 0:
        ksize_s += 1

    return dilate_s, ksize_s


def _run_post_diff_stage(mask: np.ndarray, dilate_size: int, ksize: int,
                          movement_threshold: int) -> np.ndarray:
    """
    Replays FGBG_Detector.detect_foreground_blobs's post-diff stage
    (dilate -> threshold -> dilate -> majority filter) on an already-built
    diff mask, at whatever resolution `mask` itself is. Kept in exact
    lockstep with that method - see its own comments for why each step
    exists (the majority filter in particular is a performance-motivated
    rewrite of cv2.medianBlur that is bit-identical to it on a binary mask).
    """
    kernel = np.ones((dilate_size, dilate_size), dtype=np.uint8)
    dilated = cv2.dilate(mask, kernel=kernel)
    _, threshed = cv2.threshold(dilated, thresh=movement_threshold, maxval=255, type=cv2.THRESH_BINARY)
    dilated_mask = cv2.dilate(threshed, kernel=kernel)
    window_sum = cv2.boxFilter(dilated_mask, cv2.CV_32S, (ksize, ksize),
                                normalize=False, borderType=cv2.BORDER_REPLICATE)
    return cv2.compare(window_sum, (ksize * ksize // 2 + 1) * 255, cv2.CMP_GE)


def _synthetic_square_mask(full_res_side: float, downscale_factor: int, pad: int = 60) -> np.ndarray:
    """
    An idealised solid square standing in for a moving insect
    full_res_side px across, downscaled the same way preprocess_frame
    would shrink the grey frame it was measured on (INTER_AREA, matching
    a real diff mask's own resize path once that fix lands - see
    docs/low-res-fgbg-plan.md §4).
    """
    side = max(1, int(round(full_res_side)))
    canvas = pad * 2 + side
    full = np.zeros((canvas, canvas), dtype=np.uint8)
    full[pad:pad + side, pad:pad + side] = 255

    if downscale_factor == 1:
        return full

    scaled = cv2.resize(full, dsize=None, fx=1.0 / downscale_factor, fy=1.0 / downscale_factor,
                         interpolation=cv2.INTER_AREA)
    # The mask _run_post_diff_stage consumes must be strictly {0, 255} (as
    # a real MOG2/FrameDifference diff already is after its own threshold
    # step), not INTER_AREA's blended greys at the square's edge.
    _, scaled = cv2.threshold(scaled, 127, 255, cv2.THRESH_BINARY)
    return scaled


def reported_full_res_area(full_res_side: float, downscale_factor: int,
                            dilate_kernel_size: int, movement_threshold: int = 80,
                            base_majority_ksize: int = BASE_MAJORITY_KSIZE) -> float:
    """
    The full-resolution area process_foreground_blobs would report for a
    solid full_res_side x full_res_side moving insect, processed at
    downscale_factor. Mirrors process_foreground_blobs's own rescale (each
    minAreaRect dimension x downscale_factor before multiplying) - see
    insect_tracker.py.
    """
    dilate_s, ksize_s = derive_stage_params(downscale_factor, dilate_kernel_size, base_majority_ksize)
    mask = _synthetic_square_mask(full_res_side, downscale_factor)
    frame_mask = _run_post_diff_stage(mask, dilate_s, ksize_s, movement_threshold)

    contours, _ = cv2.findContours(frame_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    best_area = 0.0
    for c in contours:
        _, (w, h), _ = cv2.minAreaRect(c)
        area = (w * downscale_factor) * (h * downscale_factor)
        best_area = max(best_area, area)
    return best_area


# Full-res blob sizes (px, one side of a square) swept when probing a
# downscale factor's detection floor - fine enough near the floor (which
# measured evidence puts around 10-40px depending on the factor) to not
# overshoot the smallest still-detectable size by more than a couple of px.
_PROBE_SIDES = tuple(range(4, 81))


def probe_detection_floor(downscale_factor: int, dilate_kernel_size: int,
                           movement_threshold: int = 80,
                           base_majority_ksize: int = BASE_MAJORITY_KSIZE) -> float:
    """
    Smallest full-res blob area detect_foreground_blobs's own gate can
    resolve at all at this downscale_factor - 0.0 if nothing in
    _PROBE_SIDES survives (the factor is unusably coarse for this
    dilate_kernel_size).

    Scans _PROBE_SIDES in increasing order and stops at the first side
    that survives: reported area is monotonically non-decreasing in blob
    side for a fixed downscale_factor (a bigger solid square can only
    occupy more of the majority-filter window, never less), so the first
    survivor is also the smallest.
    """
    for side in _PROBE_SIDES:
        area = reported_full_res_area(side, downscale_factor, dilate_kernel_size, movement_threshold,
                                      base_majority_ksize)
        if area > 0:
            return area
    return 0.0


def select_downscale(resolution: tuple[int, int], min_blob_area: float,
                      dilate_kernel_size: int, downscale_max: int = 3,
                      downscale_min_height: int = 360,
                      downscale_area_tolerance: float = 1.0,
                      movement_threshold: int = 80,
                      base_majority_ksize: int = BASE_MAJORITY_KSIZE) -> tuple[int, list[dict]]:
    """
    Pick the largest downscale factor in [1, downscale_max] whose own
    detection floor (probe_detection_floor) still resolves min_blob_area
    (within downscale_area_tolerance), without processing below
    downscale_min_height rows. Deterministic and video-free - see
    docs/low-res-fgbg-plan.md §3.

    Every factor up to the height floor is evaluated (not just up to the
    first failure): the interaction of dilate/majority-window rounding is
    not strictly monotonic in the factor (a bigger shrink can occasionally
    resolve a size a smaller one just misses), so "largest factor that
    still resolves" is not the same as "first factor that fails".

    Returns (chosen_factor, calibration_table) - the table is one dict per
    factor considered, meant for an INFO-level log line so a run's chosen
    factor is always reconstructable after the fact.
    """
    frame_h = resolution[1]
    table: list[dict] = []
    chosen = 1

    for s in range(1, max(1, int(downscale_max)) + 1):
        processing_height = frame_h / s
        if processing_height < downscale_min_height:
            table.append({
                "downscale_factor": s,
                "processing_height": processing_height,
                "skipped": "below downscale_min_height",
            })
            break  # larger s only shrinks processing_height further

        floor_area = probe_detection_floor(s, dilate_kernel_size, movement_threshold,
                                           base_majority_ksize)
        resolves = floor_area > 0 and floor_area <= min_blob_area * downscale_area_tolerance
        table.append({
            "downscale_factor": s,
            "detection_floor_area": floor_area,
            "processing_height": processing_height,
            "resolves_min_blob_area": resolves,
        })
        if resolves:
            chosen = s

    return chosen, table
