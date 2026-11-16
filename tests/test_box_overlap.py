import numpy as np

from polytrack.insect_tracker import InsectTracker


def _tracker(use_boxes):
    t = InsectTracker.__new__(InsectTracker)
    t.iou_threshold, t.insect_boundary_extension, t.overlap_use_boxes = 0.0, 2.5, use_boxes
    return t


# detection rows: x, y, area, species, conf, box_w, box_h
# associated rows: id, x, y, area, species, conf, box_w, box_h
ASSOC = np.array([[1, 100.0, 100.0, 400.0, 0, 0.9, 20.0, 20.0]])
NEIGHBOUR = np.array([[135.0, 100.0, 400.0, 0, 0.9, 20.0, 20.0]])        # 15 px gap between boxes
SAME = np.array([[102.0, 101.0, 400.0, 0, 0.8, 20.0, 20.0]])


def test_default_test_swallows_a_neighbouring_insect():
    assert len(_tracker(False).remove_associated_detections(NEIGHBOUR, ASSOC)) == 0


def test_real_boxes_keep_the_neighbour_but_still_drop_a_duplicate():
    t = _tracker(True)
    assert len(t.remove_associated_detections(NEIGHBOUR, ASSOC)) == 1
    assert len(t.remove_associated_detections(SAME, ASSOC)) == 0


def test_real_boxes_fall_back_when_rows_have_no_box_sizes():
    t = _tracker(True)
    bare = NEIGHBOUR[:, :5]
    assert len(t.remove_associated_detections(bare, ASSOC[:, :6])) == 0
