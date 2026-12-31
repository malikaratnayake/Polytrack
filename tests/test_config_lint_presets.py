import pytest
import yaml
from pathlib import Path

from polytrack.config.lint import lint
from polytrack.config.loader import validate_schema
from polytrack.config.presets import PRESET_DIR, apply_presets, deep_merge

REPO = Path(__file__).resolve().parents[1]


def _base():
    return yaml.safe_load((REPO / "config" / "default.yaml").read_text(encoding="utf-8"))


def _paths(findings, level=None):
    return {p for lv, p, _ in findings if level in (None, lv)}


def test_default_config_has_no_warnings():
    assert _paths(lint(_base()), "warn") == set()


def test_inert_and_contradictory_settings_are_flagged():
    cfg = _base()
    fg = cfg["insect_tracking"]["detector_properties"]["fgbg_detection"]
    fg["wind_yolo_only"] = True
    cfg["insect_tracking"]["detectors"] = ["fgbg_detection"]
    cfg["insect_tracking"]["min_blob_area"] = 9000
    cfg["insect_tracking"]["jump_distance"] = [80, 30]
    found = _paths(lint(cfg), "warn")
    assert "insect_tracking.detector_properties.fgbg_detection.wind_yolo_only" in found
    assert "insect_tracking.max_blob_area" in found
    assert "insect_tracking.jump_distance" in found
    assert "insect_tracking.detector_properties.fgbg_detection.movement_threshold" in _paths(lint(cfg), "info")


def test_floor_above_confidence_is_a_warning():
    cfg = _base()
    dl = cfg["insect_tracking"]["detector_properties"]["dl_detection"]
    dl["detection_confidence"] = [0.3]
    dl["detection_confidence_floor"] = [0.5]
    assert any("floor" in m for lv, _, m in lint(cfg) if lv == "warn")


def test_deep_merge_replaces_lists_and_keeps_siblings():
    merged = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1}, {"a": {"y": [9]}})
    assert merged == {"a": {"x": 1, "y": [9]}, "b": 1}


@pytest.mark.parametrize("name", sorted(p.stem for p in PRESET_DIR.glob("*.yaml")))
def test_every_shipped_preset_applies_and_stays_schema_valid(name):
    cfg = apply_presets(_base(), [name])
    assert validate_schema(cfg) == []


def test_unknown_preset_names_the_alternatives():
    with pytest.raises(SystemExit) as exc:
        apply_presets(_base(), ["nope"])
    assert "windy_site" in str(exc.value)
