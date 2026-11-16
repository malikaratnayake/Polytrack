import cv2
import numpy as np
import pytest

from polytrack.mask_geometry import mask_geometry


def _ellipse(major, minor, angle, size=200):
    m = np.zeros((size, size), np.uint8)
    cv2.ellipse(m, (100, 100), (int(major / 2), int(minor / 2)), angle, 0, 360, 255, -1)
    return m


@pytest.mark.parametrize("angle", [0, 30, 90, 150])
def test_length_width_and_angle_are_recovered(angle):
    g = mask_geometry(_ellipse(80, 30, angle))
    assert g["length_px"] == pytest.approx(80, abs=3) and g["width_px"] == pytest.approx(30, abs=3)
    assert min(abs(g["angle_deg"] - angle), 180 - abs(g["angle_deg"] - angle)) < 4
    assert g["centroid"] == pytest.approx((100, 100), abs=1.5)


def test_area_matches_the_pixel_count_and_empty_masks_give_none():
    m = _ellipse(60, 40, 0)
    assert mask_geometry(m)["area_px"] == pytest.approx(np.count_nonzero(m), rel=0.03)
    assert mask_geometry(np.zeros((50, 50), np.uint8)) is None


def test_only_the_largest_blob_counts():
    m = _ellipse(70, 30, 0)
    m[5:9, 5:9] = 255
    assert mask_geometry(m)["length_px"] == pytest.approx(70, abs=3)
