import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polytrack.insect_recorder import Recorder
from polytrack.trait_classifier import TraitClassifier

try:
    import xgboost  # noqa: F401
except Exception as error:
    if sys.platform != "darwin" or "libomp" not in str(error):
        raise
    # Polytrack then leaves the optional score blank (Recorder._build_trait_classifier).
    pytest.skip("xgboost does not find OpenMP on this Mac", allow_module_level=True)

MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "trait" / "xgboost_prauc.ubj")


def _circular_track(n_points: int = 40, radius: float = 30.0, start_frame: int = 1) -> list:
    """A smooth, wide, oscillating trajectory - shaped like flight, not noise."""
    track = []
    for i in range(n_points):
        angle = i * 0.4
        x = 200 + radius * np.cos(angle) + i * 0.5
        y = 200 + radius * np.sin(angle)
        track.append([start_frame + i, x, y, None, 50, "dl", 0.9])
    return track


def test_trait_classifier_scores_a_plausible_track():
    classifier = TraitClassifier(MODEL_PATH)
    probability, label = classifier.score_track(_circular_track(), fps=30.0)

    assert probability is not None
    assert 0.0 <= probability <= 1.0
    assert label in ("insect", "not_insect")
    assert label == ("insect" if probability >= classifier.threshold else "not_insect")


def test_trait_classifier_returns_none_for_short_track():
    classifier = TraitClassifier(MODEL_PATH)
    short_track = _circular_track(n_points=3)

    probability, label = classifier.score_track(short_track, fps=30.0)

    assert probability is None
    assert label is None


def _make_recorder(tmp_path, insect_config_overrides: dict | None = None) -> Recorder:
    insect_config = SimpleNamespace(
        edge_analysis=SimpleNamespace(
            edge_pixels=40,
            max_edge_occlusions=32,
            continious_analysis=False,
            compressed_video_time_jump=100,
        ),
        max_occlusions=60,
        max_occlusions_on_flower=150,
        labels=["bee"],
        min_track_length=1,
        spatial_filtering=SimpleNamespace(
            use_include_zone=False,
            use_exclude_zone=False,
            include_zone_coord=[0, 0, 0, 0],
            exclude_zone_coord=[0, 0, 0, 0],
        ),
        new_track_distance_thresh=5,
        record_yolo_bbox=False,
        **(insect_config_overrides or {}),
    )
    output_config = SimpleNamespace(
        resolution=[100, 100],
        show=False,
        save=False,
        codec="mp4v",
        compressed_time_as_filename=False,
        save_insect_snapshots=False,
        log_level="INFO",
    )
    source_config = SimpleNamespace(compressed_video=False)
    directory_config = SimpleNamespace(source="fake_source.mp4", output=str(tmp_path))

    recorder = Recorder(
        output_config=output_config,
        insect_config=insect_config,
        source_config=source_config,
        flower_config=None,
        video_resolution=[100, 100],
        framerate=30,
        directory_config=directory_config,
    )
    recorder.active_tracks = []
    recorder.missing_tracks = []
    return recorder


def _verification_info_rows(recorder: Recorder) -> list[dict]:
    matches = sorted(Path(recorder.output_directory).glob("*_verification_Info.csv"))
    if not matches:
        return []
    with open(matches[0], "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_verification_info_has_blank_trait_columns_when_disabled(tmp_path):
    recorder = _make_recorder(tmp_path)
    assert recorder.trait_classifier is None

    insect_num = 12345
    recorder.insect_tracks.append([insect_num, 1, "bee", [[1, 10, 10, None, 5, "dl", 0.9]]])
    recorder.track_index[insect_num] = 0
    position = recorder._find_track_position(insect_num)
    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert rows[0]["trait_score"] == ""
    assert rows[0]["trait_label"] == ""


def test_verification_info_has_trait_score_when_enabled(tmp_path):
    recorder = _make_recorder(
        tmp_path, {"trait": SimpleNamespace(enabled=True, model_path=MODEL_PATH, threshold=0.53)}
    )
    assert recorder.trait_classifier is not None

    insect_num = 6789
    recorder.insect_tracks.append([insect_num, 1, "bee", _circular_track()])
    recorder.track_index[insect_num] = 0
    position = recorder._find_track_position(insect_num)
    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert rows[0]["trait_label"] in ("insect", "not_insect")
    assert 0.0 <= float(rows[0]["trait_score"]) <= 1.0
