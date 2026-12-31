import numpy as np
import pytest

from polytrack.flower_tracker import load_yolo_annotations, DL_Flower_Detector


@pytest.fixture
def detector():
    # position_source="annotation" skips loading a YOLO model entirely.
    return DL_Flower_Detector(
        flower_detector="",
        flower_iou_threshold=0.95,
        flower_detection_confidence=0.1,
        flower_classes=[0],
        flower_image_size=None,
        device="cpu",
        use_fp16=False,
        position_source="annotation",
        annotation_file=None,
    )


def test_valid_row_denormalizes_to_expected_pixel_box(tmp_path):
    ann_file = tmp_path / "video001.txt"
    ann_file.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    detections = load_yolo_annotations(str(ann_file), frame_width=1000, frame_height=500)

    assert detections.shape == (1, 6)
    xmin, ymin, xmax, ymax, cls, conf = detections[0]
    assert xmin == pytest.approx(400)
    assert xmax == pytest.approx(600)
    assert ymin == pytest.approx(150)
    assert ymax == pytest.approx(350)
    assert cls == 0
    assert conf == pytest.approx(1.0)


def test_row_with_trailing_confidence_is_accepted(tmp_path):
    ann_file = tmp_path / "video001.txt"
    ann_file.write_text("1 0.5 0.5 0.1 0.1 0.87\n", encoding="utf-8")

    detections = load_yolo_annotations(str(ann_file), frame_width=100, frame_height=100)

    assert detections.shape == (1, 6)
    assert detections[0][4] == 1
    assert detections[0][5] == pytest.approx(0.87)


def test_blank_and_malformed_lines_are_skipped(tmp_path):
    ann_file = tmp_path / "video001.txt"
    ann_file.write_text(
        "\n"
        "0 0.5 0.5 0.1 0.1\n"
        "garbage line\n"
        "0 0.5 0.5 0.1\n"          # wrong token count
        "0 abc 0.5 0.1 0.1\n"      # non-numeric
        "0 1.5 0.5 0.1 0.1\n"      # cx out of [0,1]
        "0 0.5 0.5 -0.1 0.1\n"     # non-positive width
    , encoding="utf-8")

    detections = load_yolo_annotations(str(ann_file), frame_width=100, frame_height=100)

    assert detections.shape == (1, 6)


def test_empty_file_returns_empty_array(tmp_path):
    ann_file = tmp_path / "video001.txt"
    ann_file.write_text("", encoding="utf-8")

    detections = load_yolo_annotations(str(ann_file), frame_width=100, frame_height=100)

    assert detections.shape == (0, 6)


def test_missing_file_returns_empty_array(tmp_path):
    missing_file = tmp_path / "does_not_exist.txt"

    detections = load_yolo_annotations(str(missing_file), frame_width=100, frame_height=100)

    assert detections.shape == (0, 6)


def test_all_class_ids_are_imported_without_filtering(tmp_path):
    ann_file = tmp_path / "video001.txt"
    ann_file.write_text(
        "0 0.2 0.2 0.05 0.05\n"
        "5 0.8 0.8 0.05 0.05\n"
    , encoding="utf-8")

    detections = load_yolo_annotations(str(ann_file), frame_width=100, frame_height=100)

    assert detections.shape == (2, 6)
    assert set(detections[:, 4].tolist()) == {0.0, 5.0}


def test_annotation_source_produces_circle_representation(detector):
    # (N,5) [cx, cy, radius, class, confidence] contract, same as YOLO path.
    boxes = np.array([
        [400.0, 150.0, 600.0, 250.0, 0.0, 1.0],
    ])
    circles = detector._calculate_cog(boxes)

    assert circles.shape == (1, 5)
    cx, cy, radius, species, confidence = circles[0]
    assert cx == pytest.approx(500)
    assert cy == pytest.approx(200)
    assert radius == pytest.approx(np.sqrt(100**2 + 50**2) / 2)
    assert species == 0
    assert confidence == pytest.approx(1.0)


def test_calculate_cog_merges_overlapping_boxes_by_default(detector):
    # Default behaviour (used by the YOLO detection path) merges overlapping
    # boxes via non-max-suppression-style logic.
    boxes = np.array([
        [100.0, 100.0, 200.0, 200.0, 0.0, 1.0],
        [110.0, 110.0, 210.0, 210.0, 0.0, 1.0],
    ])
    circles = detector._calculate_cog(boxes)

    assert circles.shape == (1, 5)


def test_annotation_source_does_not_merge_overlapping_flowers(tmp_path):
    ann_file = tmp_path / "video001.txt"
    # Two overlapping, but distinct, manually annotated flowers.
    ann_file.write_text(
        "0 0.3 0.3 0.3 0.3\n"
        "0 0.35 0.35 0.3 0.3\n"
    , encoding="utf-8")

    detector = DL_Flower_Detector(
        flower_detector="",
        flower_iou_threshold=0.95,
        flower_detection_confidence=0.1,
        flower_classes=[0],
        flower_image_size=None,
        device="cpu",
        use_fp16=False,
        position_source="annotation",
        annotation_file=str(ann_file),
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    circles = detector.run_flower_detector(frame)

    assert circles.shape == (2, 5)
