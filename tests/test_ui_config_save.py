import yaml
import pytest

PySide6 = pytest.importorskip("PySide6")

from polytrack.polytrack_ui import _normalise_yaml_save_path, _write_yaml_atomic


def test_normalise_yaml_save_path_adds_yaml_suffix(tmp_path):
    path = _normalise_yaml_save_path(str(tmp_path / "saved_config"))

    assert path.endswith("saved_config.yaml")


def test_write_yaml_atomic_writes_readable_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    data = {"output": {"save": False}, "insect_tracking": {"prediction_method": ["KalmanFilter"]}}

    _write_yaml_atomic(str(path), data)

    with open(path, "r", encoding="utf-8") as fh:
        assert yaml.safe_load(fh) == data
