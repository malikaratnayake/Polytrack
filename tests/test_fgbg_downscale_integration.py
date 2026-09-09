"""
End-to-end tests for FGBG_Detector's downscale_factor "auto" mode and
Tier-1 full-resolution refinement (docs/low-res-fgbg-plan.md), pushing
synthetic frames through the real run_fgbg_detector()/preprocess_frame()/
detect_foreground_blobs() pipeline rather than mocking any of it.
"""

from __future__ import annotations

import numpy as np
import pytest

from polytrack.insect_tracker import FGBG_Detector


def _make_detector(**overrides) -> FGBG_Detector:
    kwargs = dict(
        model=["MOG2"],
        min_blob_area=5,
        max_blob_area=8000,
        downscale_factor=1,
        dilate_kernel_size=4,
        movement_threshold=80,
        warmup_frames=1,
        compressed_video=False,
        video_filepath="",
        info_filename="",
        prediction_method=["ConstantVelocity"],
        show_fgbg_frame=False,
    )
    kwargs.update(overrides)
    return FGBG_Detector(**kwargs)


def _blank_frame(w=640, h=480) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(90, 100, (h, w, 3), dtype=np.uint8)


def _frame_with_square(base: np.ndarray, cx: int, cy: int, side: int, value=220) -> np.ndarray:
    frame = base.copy()
    half = side // 2
    frame[cy - half:cy + half, cx - half:cx + half] = value
    return frame


def _warm_up(detector: FGBG_Detector, base: np.ndarray, n: int, nframe_start=1) -> int:
    nframe = nframe_start
    for _ in range(n):
        detector.run_fgbg_detector(base, nframe)
        nframe += 1
    return nframe


# ---------------------------------------------------------------------------
# "auto" resolution
# ---------------------------------------------------------------------------

def test_auto_resolves_to_a_concrete_int_on_first_frame():
    detector = _make_detector(downscale_factor="auto", min_blob_area=5)
    assert detector._downscale_resolved is False
    base = _blank_frame()
    detector.run_fgbg_detector(base, 1)
    assert detector._downscale_resolved is True
    assert isinstance(detector.downscale_factor, int)
    assert detector.downscale_factor >= 1


def test_auto_stays_at_1_when_min_blob_area_is_below_the_detection_floor():
    """Self-limiting property from docs/low-res-fgbg-plan.md §3: the
    shipped default min_blob_area=5 sits below the s=1 detection floor, so
    "auto" must be a no-op until min_blob_area is raised."""
    detector = _make_detector(downscale_factor="auto", min_blob_area=5)
    detector.run_fgbg_detector(_blank_frame(), 1)
    assert detector.downscale_factor == 1


def test_auto_picks_a_larger_factor_once_min_blob_area_allows_it():
    # Tall enough that downscale_min_height (default 360) doesn't itself
    # block factor 2/3 regardless of what min_blob_area allows.
    detector = _make_detector(downscale_factor="auto", min_blob_area=2000, downscale_max=3)
    detector.run_fgbg_detector(_blank_frame(1920, 1080), 1)
    assert detector.downscale_factor > 1


def test_manual_int_factor_resolves_eagerly_without_a_frame():
    detector = _make_detector(downscale_factor=2)
    assert detector._downscale_resolved is True
    assert detector.downscale_factor == 2


# ---------------------------------------------------------------------------
# Dilation kernel / majority window never degenerate (docs/low-res-fgbg-plan.md §1.3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factor", [1, 2, 3, 4, 5, 8])
def test_dilation_kernel_never_collapses_regardless_of_factor(factor):
    detector = _make_detector(downscale_factor=factor, dilate_kernel_size=4)
    assert detector.dilation_kernel.shape[0] >= 1
    assert detector._majority_ksize >= 3
    assert detector._majority_ksize % 2 == 1


# ---------------------------------------------------------------------------
# Tier-1 refinement restores full-resolution accuracy
# ---------------------------------------------------------------------------

def test_refinement_recovers_the_area_the_same_detector_reports_at_scale_1():
    """The claim refinement makes isn't "equals the idealised geometric
    area" (dilation naturally grows every reported box a bit, at ANY
    scale, including 1 - that's the pipeline's own long-standing
    definition of "area", not something refinement should undo). It's
    "matches what running the exact same detector at downscale_factor 1
    would report" - i.e. downscale_factor stops changing what area a
    given insect is measured at. See docs/low-res-fgbg-plan.md §2.2."""
    base = _blank_frame(960, 720)
    side = 60

    def run(factor, refine: bool):
        detector = _make_detector(
            downscale_factor=factor, min_blob_area=5, max_blob_area=50000,
            refine_candidates_full_res=refine,
        )
        nframe = _warm_up(detector, base, 3)
        moved = _frame_with_square(base, 480, 360, side)
        # The base->moved transition itself: Tier-1's previous full-res
        # frame (the last warmup base frame, square-free) and current
        # full-res frame (moved, square present) genuinely differ, same as
        # MOG2's own coarse-stage diff on this same call.
        return detector.run_fgbg_detector(moved, nframe)

    reference = run(1, refine=False)  # downscale_factor=1: refine is a no-op either way
    refined = run(3, refine=True)
    unrefined = run(3, refine=False)

    assert len(reference) > 0
    assert len(refined) > 0
    assert len(unrefined) > 0

    reference_area = float(reference[0][2])
    refined_area = float(refined[0][2])
    unrefined_area = float(unrefined[0][2])

    # Refinement's area at downscale_factor=3 should land much closer to
    # the scale-1 reference than the coarse stage's own rescaled estimate.
    assert abs(refined_area - reference_area) < abs(unrefined_area - reference_area)


def test_refinement_is_a_noop_at_downscale_factor_1():
    detector = _make_detector(downscale_factor=1, refine_candidates_full_res=True)
    base = _blank_frame()
    _warm_up(detector, base, 3)
    moved = _frame_with_square(base, 320, 240, 40)
    detector.run_fgbg_detector(moved, 4)
    with_refine = detector.run_fgbg_detector(moved, 5)

    detector2 = _make_detector(downscale_factor=1, refine_candidates_full_res=False)
    _warm_up(detector2, base, 3)
    detector2.run_fgbg_detector(moved, 4)
    without_refine = detector2.run_fgbg_detector(moved, 5)

    assert len(with_refine) == len(without_refine)
    if len(with_refine) > 0:
        assert with_refine[0][2] == without_refine[0][2]


def test_refinement_drops_a_candidate_that_fails_the_full_res_area_gate():
    """A candidate whose coarse box UNDER-estimates its true area (the
    normal direction of error at downscale_factor > 1 - see
    docs/low-res-fgbg-plan.md §1.2's area-gain table) must be dropped once
    refinement re-measures it at full resolution, if that accurate area
    fails max_blob_area even though the coarse estimate did not - the
    scale-invariance property from §2.2. max_blob_area here is set between
    the coarse stage's own (empirically ~3249) and refinement's own
    (~4225) area for this 60x60 test blob at downscale_factor 3."""
    base = _blank_frame(960, 720)
    side = 60
    max_blob_area = 3600  # coarse estimate clears it; refined measurement doesn't

    coarse_only = _make_detector(
        downscale_factor=3, min_blob_area=5, max_blob_area=max_blob_area,
        refine_candidates_full_res=False,
    )
    nframe = _warm_up(coarse_only, base, 3)
    moved = _frame_with_square(base, 480, 360, side)
    coarse_detections = coarse_only.run_fgbg_detector(moved, nframe)
    assert len(coarse_detections) > 0, "test's own premise: coarse stage must find the blob first"

    refined_detector = _make_detector(
        downscale_factor=3, min_blob_area=5, max_blob_area=max_blob_area,
        refine_candidates_full_res=True,
    )
    nframe = _warm_up(refined_detector, base, 3)
    refined_detections = refined_detector.run_fgbg_detector(moved, nframe)
    assert len(refined_detections) == 0
