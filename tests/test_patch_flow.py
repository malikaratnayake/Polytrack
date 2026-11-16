import cv2
import numpy as np

from polytrack.patch_flow import flow_step


def _scene(shift=(0, 0)):
    rng = np.random.default_rng(2)
    bg = cv2.GaussianBlur(rng.normal(120, 10, (200, 300)).clip(0, 255).astype(np.uint8), (0, 0), 1.5)
    img = bg.copy()
    # an insect-like textured patch
    patch = (rng.random((24, 24)) * 255).astype(np.uint8)
    x, y = 150 + shift[0], 100 + shift[1]
    img[y - 12:y + 12, x - 12:x + 12] = cv2.GaussianBlur(patch, (0, 0), 1)
    return img


def test_follows_a_moving_patch_to_within_a_pixel():
    a, b = _scene(), _scene((5, -3))
    out = flow_step(a, b, (150, 100), half_size=18)
    assert out is not None
    (x, y), n = out
    assert abs(x - 155) < 1.0 and abs(y - 97) < 1.0 and n >= 4


def test_returns_none_without_texture_or_for_an_implausible_jump():
    flat = np.full((200, 300), 100, np.uint8)
    assert flow_step(flat, flat, (150, 100), 18) is None
    a, b = _scene(), _scene((5, -3))
    assert flow_step(a, b, (150, 100), 18, max_shift=2.0) is None


def _bgr(gray):
    return np.dstack([gray] * 3)


def test_tracker_keeps_a_missed_track_alive_by_flow_and_caps_the_run():
    from polytrack.insect_tracker import InsectTracker
    t = InsectTracker.__new__(InsectTracker)
    t.patch_flow, t.patch_flow_max_frames, t.max_interframe_travel = True, 2, [50, 50]
    row = np.array([[7, 150.0, 100.0, 576.0, 0, 0.9, 24.0, 24.0]])
    missing, fgbg = t._apply_patch_flow(_bgr(_scene()), [], row, np.zeros((0, 8)))      # frame 1: detected
    assert missing == [] and t.flow_ids == set()
    pos = []
    for k, shift in enumerate([(3, 0), (6, 1), (9, 2)], start=1):                       # frames 2-4: both detectors miss
        missing, fgbg = t._apply_patch_flow(_bgr(_scene(shift)), [7], np.zeros((0, 8)), np.zeros((0, 8)))
        if k <= 2:
            assert missing == [] and t.flow_ids == {7}
            pos.append(fgbg[0][1:3].tolist())
        else:
            assert missing == [7] and t.flow_ids == set()                               # cap of 2 reached
    assert abs(pos[0][0] - 153) < 1.5 and abs(pos[1][0] - 156) < 1.5


def test_flow_is_off_by_default():
    from polytrack.insect_tracker import InsectTracker
    t = InsectTracker.__new__(InsectTracker)
    missing, fgbg = t._apply_patch_flow(_bgr(_scene()), [7], np.zeros((0, 8)), np.zeros((0, 8)))
    assert missing == [7] and t.flow_ids == set()
