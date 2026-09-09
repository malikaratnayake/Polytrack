"""
Tests for polytrack.fgbg_resolution - the calibration/parameter-derivation
helpers behind FGBG's downscale_factor: "auto" mode (docs/low-res-fgbg-plan.md).

These are deterministic and video-free by design (see that module's own
docstring), so they run against synthetic masks only.
"""

from __future__ import annotations

import pytest

from polytrack.fgbg_resolution import (
    derive_stage_params,
    probe_detection_floor,
    reported_full_res_area,
    select_downscale,
)


# ---------------------------------------------------------------------------
# derive_stage_params
# ---------------------------------------------------------------------------

def test_derive_stage_params_is_identity_at_scale_1():
    dilate_s, ksize_s = derive_stage_params(1, dilate_kernel_size=4)
    assert dilate_s == 4
    assert ksize_s == 21


def test_derive_stage_params_dilation_kernel_never_collapses_to_a_noop():
    """The old int(k/s) path silently became a 1x1 no-op at s=3/4 and an
    empty kernel at s>=5 (docs/low-res-fgbg-plan.md §1.3). round()+floor-of-1
    must never repeat that for any factor this module could plausibly be
    asked to try."""
    for s in range(1, 9):
        dilate_s, _ = derive_stage_params(s, dilate_kernel_size=4)
        assert dilate_s >= 1


def test_derive_stage_params_majority_window_stays_odd_and_at_least_3():
    for s in range(1, 9):
        _, ksize_s = derive_stage_params(s, dilate_kernel_size=4)
        assert ksize_s >= 3
        assert ksize_s % 2 == 1


def test_derive_stage_params_majority_window_shrinks_with_scale():
    _, ksize_2 = derive_stage_params(2, dilate_kernel_size=4)
    _, ksize_4 = derive_stage_params(4, dilate_kernel_size=4)
    assert ksize_2 < 21
    assert ksize_4 < ksize_2


def test_derive_stage_params_rejects_sub_1_factor():
    with pytest.raises(ValueError):
        derive_stage_params(0, dilate_kernel_size=4)


# ---------------------------------------------------------------------------
# reported_full_res_area / probe_detection_floor
# ---------------------------------------------------------------------------

def test_reported_area_is_zero_for_a_blob_too_small_to_survive():
    # An 8x8 blob at scale 1 (shipped defaults) doesn't clear the majority
    # filter at all - see docs/low-res-fgbg-plan.md §1.2's measured table.
    assert reported_full_res_area(8, downscale_factor=1, dilate_kernel_size=4) == 0.0


def test_reported_area_is_positive_once_a_blob_is_big_enough():
    assert reported_full_res_area(40, downscale_factor=1, dilate_kernel_size=4) > 0.0


def test_reported_area_grows_with_blob_size_at_fixed_scale():
    small = reported_full_res_area(20, downscale_factor=1, dilate_kernel_size=4)
    large = reported_full_res_area(50, downscale_factor=1, dilate_kernel_size=4)
    assert large > small


def test_probe_detection_floor_matches_scale_1_measured_value():
    """Regression pin for the §1.2 table: a solid blob needs to be roughly
    9-10px across (area in the 30-100 range) before it survives at all at
    downscale_factor 1 with the shipped dilate_kernel_size of 4 - anything
    smaller (an 8x8 blob, area 64) doesn't clear the majority filter."""
    floor = probe_detection_floor(1, dilate_kernel_size=4)
    assert 30 <= floor <= 100


def test_probe_detection_floor_returns_zero_when_nothing_in_range_survives():
    # An enormous downscale factor relative to a tiny dilate kernel leaves
    # the majority window far too coarse for anything in the probe range.
    floor = probe_detection_floor(50, dilate_kernel_size=4)
    assert floor == 0.0


def test_probe_detection_floor_does_not_improve_with_unscaled_ksize():
    """The bug this whole module exists to fix (§1.2/§1.3): scaling ONLY
    the dilation kernel (not the majority window) makes the detection floor
    at downscale_factor=2 dramatically worse than at 1, not merely
    different. With both scaled together, factor 2's floor stays within a
    reasonable multiple of factor 1's."""
    floor_1 = probe_detection_floor(1, dilate_kernel_size=4)
    floor_2 = probe_detection_floor(2, dilate_kernel_size=4)
    assert floor_2 > 0.0
    assert floor_2 <= floor_1 * 6  # generous bound; the unscaled-ksize bug made it >16x worse


# ---------------------------------------------------------------------------
# select_downscale
# ---------------------------------------------------------------------------

def test_select_downscale_stays_at_1_when_min_blob_area_is_below_the_floor():
    """The self-limiting property docs/low-res-fgbg-plan.md §3 relies on:
    the shipped default min_blob_area=5 is far below the s=1 detection
    floor (~81), so "auto" must be a no-op until min_blob_area is raised."""
    chosen, table = select_downscale(
        resolution=(1920, 1080), min_blob_area=5, dilate_kernel_size=4,
    )
    assert chosen == 1
    assert table[0]["downscale_factor"] == 1


def test_select_downscale_picks_a_larger_factor_once_min_blob_area_allows_it():
    chosen, table = select_downscale(
        resolution=(1920, 1080), min_blob_area=2000, dilate_kernel_size=4,
        downscale_max=3,
    )
    assert chosen > 1
    assert chosen <= 3
    # The chosen factor must actually appear in the table as resolving.
    row = next(r for r in table if r["downscale_factor"] == chosen)
    assert row["resolves_min_blob_area"] is True


def test_select_downscale_never_exceeds_downscale_max():
    chosen, _ = select_downscale(
        resolution=(1920, 1080), min_blob_area=100000, dilate_kernel_size=4,
        downscale_max=3,
    )
    assert chosen <= 3


def test_select_downscale_respects_min_processing_height():
    """A very small min_blob_area alone might otherwise "resolve" at a huge
    factor - downscale_min_height caps how far height can shrink regardless
    of what the area floor allows."""
    chosen, table = select_downscale(
        resolution=(1920, 480), min_blob_area=100000, dilate_kernel_size=4,
        downscale_max=8, downscale_min_height=360,
    )
    considered = [row["downscale_factor"] for row in table if "skipped" not in row]
    for s in considered:
        assert 480 / s >= 360
    assert chosen <= max(considered, default=1)


def test_select_downscale_is_deterministic():
    a = select_downscale(resolution=(1920, 1080), min_blob_area=2000, dilate_kernel_size=4)
    b = select_downscale(resolution=(1920, 1080), min_blob_area=2000, dilate_kernel_size=4)
    assert a == b


def test_select_downscale_table_has_one_row_per_factor_considered():
    _, table = select_downscale(
        resolution=(1920, 1080), min_blob_area=2000, dilate_kernel_size=4,
        downscale_max=3,
    )
    assert [row["downscale_factor"] for row in table] == [1, 2, 3]
