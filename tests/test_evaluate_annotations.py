import pytest
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from evaluate_annotations import (  # noqa: E402
    _confusion,
    _norm_path,
    best_threshold_for_min_recall,
    evaluate,
    threshold_sweep,
)


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _build_sample_run(tmp_path: Path) -> Path:
    """
    Four saved tracks: two real insects (well-tracked by DL, high
    trait_score) and two false positives (FGBG-only, low trait_score).
    """
    tracks_dir = tmp_path / "tracks"
    output_dir = tracks_dir / "sample_video"
    output_dir.mkdir(parents=True)

    _write(
        output_dir / "sample_video_verification_Info.csv",
        "filename,verification,confidence,track_length,detected_frames,distance,displacement,"
        "dl_confirmed_ratio,trait_score,trait_label\n"
        "bee_1.csv,True,0.9,50,50,120.5,80.0,0.9,0.85,insect\n"
        "bee_2.csv,True,0.8,40,40,100.0,70.0,0.8,0.70,insect\n"
        "bee_3.csv,False,,5,5,10.0,8.0,0.0,0.10,not_insect\n"
        "bee_4.csv,False,,4,4,8.0,6.0,0.0,0.20,not_insect\n",
    )

    for name in ("bee_1.csv", "bee_2.csv", "bee_3.csv", "bee_4.csv"):
        _write(
            output_dir / name,
            "nframe, x, y, flower, insect_area, detection_method, confidence\n"
            "1,10,10,,50,dl,0.9\n",
        )

    labels_path = tracks_dir / "tracks-annotations.csv"
    _write(
        labels_path,
        "file,label\n"
        f"{_norm_path(str(output_dir / 'bee_1.csv'))},insect\n"
        f"{_norm_path(str(output_dir / 'bee_2.csv'))},insect\n"
        f"{_norm_path(str(output_dir / 'bee_3.csv'))},not_insect\n"
        # bee_4 is deliberately left unlabelled.
    )

    return tracks_dir


def test_confusion_matrix_basic():
    predicted = [True, True, False, False]
    actual = [True, False, True, False]
    metrics = _confusion(predicted, actual)
    intervals = {key: metrics.pop(key) for key in ("precision_ci", "recall_ci")}
    assert metrics == {
        "n": 4, "tp": 1, "fp": 1, "tn": 1, "fn": 1,
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "accuracy": 0.5,
    }
    # Wilson 95% interval for 1 of 2.
    for low, high in intervals.values():
        assert low == pytest.approx(0.095, abs=0.002) and high == pytest.approx(0.905, abs=0.002)


def test_evaluate_joins_labels_and_reports_coverage(tmp_path):
    tracks_dir = _build_sample_run(tmp_path)
    result = evaluate(tracks_dir, annotations_path=None, min_recall=0.99)

    assert result["total_tracks"] == 4
    assert result["labeled_tracks"] == 3  # bee_4 was left unlabelled
    assert result["labeled_insect"] == 2
    assert result["labeled_not_insect"] == 1
    assert result["coverage"] == 3 / 4


def test_verified_flag_perfectly_separates_this_sample(tmp_path):
    tracks_dir = _build_sample_run(tmp_path)
    result = evaluate(tracks_dir, annotations_path=None, min_recall=0.99)

    verified_metrics = result["verified_flag"]
    assert verified_metrics["tp"] == 2
    assert verified_metrics["fp"] == 0
    assert verified_metrics["tn"] == 1
    assert verified_metrics["fn"] == 0
    assert verified_metrics["precision"] == 1.0
    assert verified_metrics["recall"] == 1.0


def test_threshold_sweep_finds_separating_trait_score_threshold(tmp_path):
    tracks_dir = _build_sample_run(tmp_path)
    result = evaluate(tracks_dir, annotations_path=None, min_recall=0.99)

    sweep = result["trait_score_sweep"]
    assert len(sweep) > 0

    best = result["trait_score_sweep_best_at_min_recall"]
    assert best is not None
    # trait_score for the 2 labelled insects is {0.85, 0.70}; the labelled
    # not_insect is 0.10. A threshold at or below 0.70 achieves recall=1.0
    # for this sample and is the only case min-recall=0.99 can be met.
    assert best["threshold"] <= 0.70
    assert best["recall"] == 1.0
    assert best["precision"] == 1.0


def test_best_threshold_returns_none_when_recall_unreachable():
    sweep = [
        {"threshold": 0.0, "precision": 0.5, "recall": 0.5, "f1": 0.5},
        {"threshold": 1.0, "precision": 1.0, "recall": 0.2, "f1": 0.33},
    ]
    assert best_threshold_for_min_recall(sweep, min_recall=0.99) is None


def test_threshold_sweep_skips_rows_with_missing_score(tmp_path):
    tracks_dir = _build_sample_run(tmp_path)
    output_dir = tracks_dir / "sample_video"

    # A fifth track with no trait_score (TRAIT disabled for that run) must
    # not appear in the trait_score sweep, but should still be counted in
    # total/labelled tracks.
    _write(
        output_dir / "sample_video_verification_Info.csv",
        "filename,verification,confidence,track_length,detected_frames,distance,displacement,"
        "dl_confirmed_ratio,trait_score,trait_label\n"
        "bee_1.csv,True,0.9,50,50,120.5,80.0,0.9,0.85,insect\n"
        "bee_2.csv,True,0.8,40,40,100.0,70.0,0.8,0.70,insect\n"
        "bee_3.csv,False,,5,5,10.0,8.0,0.0,0.10,not_insect\n"
        "bee_4.csv,False,,4,4,8.0,6.0,0.0,0.20,not_insect\n"
        "bee_5.csv,False,,4,4,8.0,6.0,,,\n",
    )
    _write(
        output_dir / "bee_5.csv",
        "nframe, x, y, flower, insect_area, detection_method, confidence\n"
        "1,10,10,,50,fgbg,\n",
    )
    labels_path = tracks_dir / "tracks-annotations.csv"
    existing = labels_path.read_text(encoding="utf-8")
    _write(labels_path, existing + f"{_norm_path(str(output_dir / 'bee_5.csv'))},not_insect\n")

    result = evaluate(tracks_dir, annotations_path=None, min_recall=0.99)
    assert result["labeled_tracks"] == 4
    for row in result["trait_score_sweep"]:
        assert row["n"] == 3  # bee_5 excluded from every threshold


def test_evaluate_reports_error_when_nothing_labelled(tmp_path):
    tracks_dir = tmp_path / "tracks"
    output_dir = tracks_dir / "sample_video"
    output_dir.mkdir(parents=True)
    _write(
        output_dir / "sample_video_verification_Info.csv",
        "filename,verification,confidence,track_length,detected_frames,distance,displacement\n"
        "bee_1.csv,True,0.9,50,50,120.5,80.0\n",
    )
    _write(output_dir / "bee_1.csv", "nframe, x, y, flower, insect_area, detection_method, confidence\n")

    result = evaluate(tracks_dir, annotations_path=None, min_recall=0.99)
    assert result["labeled_tracks"] == 0
    assert "error" in result


def test_threshold_sweep_empty_when_no_scores_present():
    assert threshold_sweep([{"trait_score": None, "human_positive": True}], "trait_score") == []
