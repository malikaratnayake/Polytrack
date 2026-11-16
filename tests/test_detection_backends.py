import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from polytrack.detection_backends import (
    UnsupportedArchitectureError,
    normalize_architecture,
    resolve_backend,
    _decode_ultralytics_results,
    _decode_rfdetr_detections,
    _sniff_pt_checkpoint,
)


# ---- normalize_architecture ----

def test_normalize_defaults_to_auto_when_unset():
    assert normalize_architecture(None) == "auto"
    assert normalize_architecture("") == "auto"


@pytest.mark.parametrize("raw,expected", [
    ("yolo", "yolo"),
    ("YOLO", "yolo"),
    ("ultralytics", "yolo"),
    ("yolov8", "yolo"),
    ("yolo26", "yolo"),
    ("rfdetr", "rfdetr"),
    ("RF-DETR", "rfdetr"),
    ("rf_detr", "rfdetr"),
    ("detr", "rfdetr"),
    ("Auto", "auto"),
])
def test_normalize_accepts_known_aliases(raw, expected):
    assert normalize_architecture(raw) == expected


def test_normalize_rejects_unknown_name():
    with pytest.raises(UnsupportedArchitectureError):
        normalize_architecture("tensorflow")


# ---- resolve_backend ----

@pytest.mark.parametrize("path,expected", [
    ("model.pt", "yolo"),
    ("model.onnx", "yolo"),
    ("model.engine", "yolo"),
    ("model.torchscript", "yolo"),
    ("checkpoint_best_total.pth", "rfdetr"),
])
def test_auto_infers_backend_from_extension(path, expected):
    assert resolve_backend("auto", path) == expected


def test_auto_raises_on_unrecognised_extension():
    with pytest.raises(UnsupportedArchitectureError):
        resolve_backend("auto", "model.weights")


def test_explicit_architecture_overrides_extension_guess():
    # A .pt file forced to rfdetr (or vice versa) is respected - the
    # extension only matters for "auto".
    assert resolve_backend("rfdetr", "model.pt") == "rfdetr"
    assert resolve_backend("yolo", "checkpoint.pth") == "yolo"


def test_unknown_explicit_architecture_still_raises():
    with pytest.raises(UnsupportedArchitectureError):
        resolve_backend("caffe", "model.pt")


# ---- .pt disambiguation (RF-DETR checkpoints are often renamed to .pt) ----
#
# torch.load is mocked rather than using real torch/torch.save: importing
# real torch into this same pytest process crashes with a native-library
# segfault when it later shares the process with xgboost's own native
# library (see test_trait_classifier.py) - a known conflict on this
# platform, unrelated to the sniffing logic under test here. Since
# _sniff_pt_checkpoint does its `import torch` lazily inside the function
# body, patching sys.modules["torch"] before calling it is enough: that
# import resolves to the mock without ever touching the real package.

def _mock_torch(monkeypatch, return_value=None, side_effect=None):
    fake = MagicMock()
    if side_effect is not None:
        fake.load.side_effect = side_effect
    else:
        fake.load.return_value = return_value
    monkeypatch.setitem(sys.modules, "torch", fake)


def test_sniff_identifies_rfdetr_checkpoint_saved_as_dot_pt(monkeypatch, tmp_path):
    ckpt_path = tmp_path / "rfdetr_renamed.pt"
    ckpt_path.write_bytes(b"stub")  # content is never really read; torch.load is mocked
    _mock_torch(monkeypatch, return_value={
        "args": {"pretrain_weights": "none"}, "model": {"class_embed.weight": "tensor-stub"},
    })
    _sniff_pt_checkpoint.cache_clear()
    assert _sniff_pt_checkpoint(str(ckpt_path)) == "rfdetr"


class _FakeYoloModule:
    """Stand-in for the nn.Module an Ultralytics checkpoint stores under its
    "model" key - unlike an RF-DETR checkpoint, which stores a bare weights
    dict there."""


def test_sniff_identifies_ultralytics_checkpoint(monkeypatch, tmp_path):
    ckpt_path = tmp_path / "yolo.pt"
    ckpt_path.write_bytes(b"stub")
    _mock_torch(monkeypatch, return_value={"model": _FakeYoloModule(), "train_args": {}})
    _sniff_pt_checkpoint.cache_clear()
    assert _sniff_pt_checkpoint(str(ckpt_path)) == "yolo"


def test_sniff_returns_none_for_unreadable_or_ambiguous_file(monkeypatch, tmp_path):
    bogus = tmp_path / "garbage.pt"
    bogus.write_bytes(b"not a real checkpoint")
    _mock_torch(monkeypatch, side_effect=RuntimeError("bad pickle"))
    _sniff_pt_checkpoint.cache_clear()
    assert _sniff_pt_checkpoint(str(bogus)) is None


def test_auto_resolves_dot_pt_rfdetr_checkpoint_via_content_sniff(monkeypatch, tmp_path):
    ckpt_path = tmp_path / "blueberryflowers-rfdetrL.pt"
    ckpt_path.write_bytes(b"stub")
    _mock_torch(monkeypatch, return_value={"args": {}, "model": {"class_embed.weight": "tensor-stub"}})
    _sniff_pt_checkpoint.cache_clear()
    assert resolve_backend("auto", str(ckpt_path)) == "rfdetr"


def test_auto_falls_back_to_yolo_when_dot_pt_cannot_be_sniffed(monkeypatch, tmp_path):
    bogus = tmp_path / "garbage.pt"
    bogus.write_bytes(b"not a real checkpoint")
    _mock_torch(monkeypatch, side_effect=RuntimeError("bad pickle"))
    _sniff_pt_checkpoint.cache_clear()
    assert resolve_backend("auto", str(bogus)) == "yolo"


# ---- decode helpers ----

class _FakeBoxes:
    def __init__(self, cls, conf, xyxy):
        self.cls = np.array(cls, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.xyxy = np.array(xyxy, dtype=float)

    def cpu(self):
        return self


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


def test_decode_ultralytics_results_shapes_rows_correctly():
    result = _FakeResult(_FakeBoxes(
        cls=[0, 1],
        conf=[0.9, 0.4],
        xyxy=[[1, 2, 3, 4], [5, 6, 7, 8]],
    ))
    decoded = _decode_ultralytics_results([result])
    assert decoded.shape == (2, 6)
    np.testing.assert_allclose(decoded[0], [1, 2, 3, 4, 0, 0.9])
    np.testing.assert_allclose(decoded[1], [5, 6, 7, 8, 1, 0.4])


def test_decode_ultralytics_results_empty():
    decoded = _decode_ultralytics_results([])
    assert decoded.shape == (0, 6)


class _FakeDetections:
    def __init__(self, xyxy, class_id, confidence):
        self.xyxy = np.array(xyxy, dtype=float)
        self.class_id = np.array(class_id, dtype=float) if class_id is not None else None
        self.confidence = np.array(confidence, dtype=float) if confidence is not None else None


def test_decode_rfdetr_detections_shapes_rows_correctly():
    dets = _FakeDetections(
        xyxy=[[1, 2, 3, 4], [5, 6, 7, 8]],
        class_id=[0, 1],
        confidence=[0.9, 0.4],
    )
    decoded = _decode_rfdetr_detections(dets, classes=None)
    assert decoded.shape == (2, 6)
    np.testing.assert_allclose(decoded[0], [1, 2, 3, 4, 0, 0.9])
    np.testing.assert_allclose(decoded[1], [5, 6, 7, 8, 1, 0.4])


def test_decode_rfdetr_detections_filters_by_class():
    dets = _FakeDetections(
        xyxy=[[1, 2, 3, 4], [5, 6, 7, 8]],
        class_id=[0, 1],
        confidence=[0.9, 0.4],
    )
    decoded = _decode_rfdetr_detections(dets, classes=[1])
    assert decoded.shape == (1, 6)
    np.testing.assert_allclose(decoded[0], [5, 6, 7, 8, 1, 0.4])


def test_decode_rfdetr_detections_empty():
    dets = _FakeDetections(xyxy=[], class_id=None, confidence=None)
    decoded = _decode_rfdetr_detections(dets, classes=None)
    assert decoded.shape == (0, 6)


# --- image_size: one number or both (v6.0) ---------------------------------

import pytest

from polytrack.detection_backends import RFDETRBackend, UltralyticsBackend, parse_image_size


@pytest.mark.parametrize("value,expected", [
    (None, None), ([], None), (1280, (1280, None)), ("1280", (1280, None)), ([1280], (1280, None)),
    ([1280, 736], (1280, 736)), ((640, 640), (640, 640)), ([1280, None], (1280, None)),
])
def test_parse_image_size_accepts_one_number_or_both(value, expected):
    assert parse_image_size(value) == expected


@pytest.mark.parametrize("bad", [[8], "wide", [1280, "x"], [16, 16]])
def test_parse_image_size_rejects_nonsense_loudly(bad):
    with pytest.raises(ValueError):
        parse_image_size(bad)


class _FakeYolo:
    def __init__(self):
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return []


def _yolo_backend():
    backend = UltralyticsBackend.__new__(UltralyticsBackend)
    backend.model, backend.device, backend.use_fp16 = _FakeYolo(), "cpu", False
    return backend


@pytest.mark.parametrize("image_size,imgsz", [
    ([1280, 736], (736, 1280)),       # both: width, height -> Ultralytics (height, width)
    (1280, 1280),                     # one number: long side
    ([1280], 1280),
])
def test_yolo_receives_the_requested_size(image_size, imgsz):
    backend = _yolo_backend()
    backend.predict(np.zeros((100, 200, 3), np.uint8), 0.3, image_size=image_size)
    assert backend.model.kwargs["imgsz"] == imgsz


def test_yolo_without_a_size_leaves_the_model_default():
    backend = _yolo_backend()
    backend.predict(np.zeros((100, 200, 3), np.uint8), 0.3, image_size=None)
    assert "imgsz" not in backend.model.kwargs


def test_rfdetr_one_number_means_a_square_of_that_side():
    backend = RFDETRBackend.__new__(RFDETRBackend)
    backend._resolution_divisor, backend._warned_shapes = 1, set()
    backend._snap = lambda v: v
    assert backend._resolve_shape([640]) == (640, 640)
    assert backend._resolve_shape([1280, 736]) == (736, 1280)
    assert backend._resolve_shape(None) is None
