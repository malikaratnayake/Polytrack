import pytest

from polytrack.scaling import rescale_config, scale_factors


def _insect(**kw):
    d = {"jump_distance": [50, 50], "min_blob_area": 100, "max_blob_area": 8000,
         "max_occlusions": 60, "new_track_distance_thresh": 5,
         "detector_properties": {"fgbg_detection": {"dilate_kernel_size": 4}}}
    d.update(kw)
    return d


def test_nothing_changes_without_references():
    insect = _insect()
    out, _, report = rescale_config(insect, {}, 960, 30.0)
    assert out is insect and report == {}


def test_half_width_scales_pixels_linearly_and_areas_quadratically():
    out, flower, report = rescale_config(_insect(reference_width=1920), {"match_distance": 40.0}, 960, 30.0)
    assert out["jump_distance"] == [25.0, 25.0]
    assert out["min_blob_area"] == pytest.approx(25.0) and out["max_blob_area"] == pytest.approx(2000.0)
    assert out["new_track_distance_thresh"] == pytest.approx(2.5)
    assert out["detector_properties"]["fgbg_detection"]["dilate_kernel_size"] == 2
    assert flower["match_distance"] == pytest.approx(20.0)
    assert out["max_occlusions"] == 60            # frame counts untouched
    assert report["pixel_factor"] == 0.5


def test_frame_rate_scales_counts_up_and_per_frame_speed_down():
    out, _, _ = rescale_config(_insect(reference_fps=30), None, 1920, 60.0)
    assert out["max_occlusions"] == 120
    assert out["jump_distance"] == [25.0, 25.0]   # half the distance per (twice as many) frames


def test_original_dict_is_not_mutated():
    insect = _insect(reference_width=1920)
    rescale_config(insect, None, 960, 30.0)
    assert insect["jump_distance"] == [50, 50]


def test_scale_factors_default_to_one():
    assert scale_factors(1280, 25.0, None, None) == (1.0, 1.0)
