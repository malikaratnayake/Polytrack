import numpy as np

from polytrack.insect_tracker import InsectTracker
from polytrack.roi_detection import merge_detections, offset_boxes, plan_crops


def test_crops_are_clamped_inside_the_frame():
    crops = plan_crops([(5, 5), (1915, 1075)], (1080, 1920, 3), 640, 6)
    assert crops[0] == (0, 0, 640, 640)
    assert crops[1] == (1280, 440, 1920, 1080)


def test_point_inside_an_existing_crop_gets_no_crop_of_its_own():
    crops = plan_crops([(1000, 500), (1010, 510), (1900, 100)], (1080, 1920, 3), 640, 6)
    assert len(crops) == 2


def test_max_crops_is_respected():
    pts = [(x, 100) for x in range(100, 1900, 300)]
    assert len(plan_crops(pts, (1080, 1920, 3), 200, 3)) == 3


def test_offset_and_merge_keeps_the_stronger_duplicate():
    full = np.array([[100, 100, 120, 120, 0, 0.5]])
    crop = offset_boxes(np.array([[2, 2, 22, 22, 0, 0.9]]), 99, 99)     # same insect
    other_class = np.array([[100, 100, 120, 120, 1, 0.4]])
    merged = merge_detections(np.vstack([full, crop, other_class]), 0.3)
    assert len(merged) == 2
    assert merged[0][5] == 0.9 and merged[1][4] == 1


class _FakeDetector:
    """Sees a tiny insect only when it is given the native-resolution crop."""
    def __init__(self):
        self.calls = []

    def predict(self, frame, **kw):
        self.calls.append(frame.shape[:2])
        if frame.shape[:2] == (640, 640):
            return np.array([[300.0, 300.0, 312.0, 312.0, 0, 0.8]])
        return np.zeros((0, 6))


def test_tracker_adds_crop_detections_for_large_frames():
    t = InsectTracker.__new__(InsectTracker)
    t.insect_detector = _FakeDetector()
    t.min_detector_confidence, t.tracking_insect_classes = 0.1, [0]
    t.insect_iou_threshold, t.dl_image_size = 0.5, [1024, 1024]
    t.native_crops, t.native_crop_size, t.native_crop_max = True, 640, 6
    t.predictions = np.zeros((0, 3))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = t._add_native_crop_detections(frame, np.zeros((0, 6)), np.array([[1000.0, 500.0]]))
    assert len(out) == 1
    x1, y1 = out[0][0], out[0][1]
    assert (x1, y1) == (300.0 + 680, 300.0 + 180)        # crop origin (680, 180)


def test_small_frames_are_left_alone():
    t = InsectTracker.__new__(InsectTracker)
    t.insect_detector = _FakeDetector()
    t.native_crop_size, t.dl_image_size = 640, [1024, 1024]
    base = np.zeros((0, 6))
    assert t._add_native_crop_detections(np.zeros((720, 1000, 3), np.uint8), base, None) is base
    assert t.insect_detector.calls == []


class _BatchingDetector(_FakeDetector):
    """Same behaviour as _FakeDetector, plus a batched entry point."""
    def __init__(self):
        super().__init__()
        self.batches = []

    def predict_batch(self, frames, **kw):
        self.batches.append(len(frames))
        return [self.predict(f, **kw) for f in frames]


def _tracker_with(detector):
    t = InsectTracker.__new__(InsectTracker)
    t.insect_detector = detector
    t.min_detector_confidence, t.tracking_insect_classes = 0.1, [0]
    t.insect_iou_threshold, t.dl_image_size = 0.5, [1024, 1024]
    t.native_crops, t.native_crop_size, t.native_crop_max = True, 640, 6
    t.predictions = np.zeros((0, 3))
    return t


def test_crops_go_through_the_detector_in_one_batch_with_the_same_result():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    motion = np.array([[300.0, 200.0], [1000.0, 500.0], [1700.0, 900.0]])
    one_by_one = _tracker_with(_FakeDetector())._add_native_crop_detections(frame, np.zeros((0, 6)), motion)
    batching = _BatchingDetector()
    batched = _tracker_with(batching)._add_native_crop_detections(frame, np.zeros((0, 6)), motion)
    assert batching.batches == [3]
    np.testing.assert_array_equal(batched, one_by_one)
    assert len(batched) == 3
