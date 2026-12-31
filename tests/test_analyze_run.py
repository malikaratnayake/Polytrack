import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from analyze_run import analyze, _percentile  # noqa: E402


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _build_sample_run(tmp_path: Path) -> Path:
    output_dir = tmp_path / "sample_video"
    output_dir.mkdir()

    _write(
        output_dir / "sample_video_verification_Info.csv",
        "filename,verification,confidence,track_length,detected_frames,distance,displacement\n"
        "bee_1.csv,True,0.9,50,50,120.5,80.0\n"
        "bee_2.csv,False,,5,5,10.0,8.0\n"
        "bee_3.csv,False,0.1,3,3,5.0,4.0\n",
    )

    # bee_1 visits flower 0 for 10 frames (a real, sustained visit) then
    # flickers onto flower 1 for 2 frames (a fragment below the default
    # short-visit-segment threshold of 3).
    bee_1_rows = ["nframe, x, y, flower, insect_area, detection_method, confidence"]
    for frame in range(1, 11):
        bee_1_rows.append(f"{frame},{100+frame},{200},0,50,dl,0.9")
    for frame in range(11, 13):
        bee_1_rows.append(f"{frame},{100+frame},{200},1,50,dl,0.9")
    _write(output_dir / "bee_1.csv", "\n".join(bee_1_rows) + "\n")

    _write(
        output_dir / "bee_2.csv",
        "nframe, x, y, flower, insect_area, detection_method, confidence\n"
        "1,10,10,,50,fgbg,\n"
        "2,11,11,,50,fgbg,\n",
    )
    _write(
        output_dir / "bee_3.csv",
        "nframe, x, y, flower, insect_area, detection_method, confidence\n"
        "1,20,20,,50,fgbg,\n",
    )

    return output_dir


def test_analyze_summarizes_fragmentation_and_visit_proxies(tmp_path):
    output_dir = _build_sample_run(tmp_path)

    metrics = analyze(output_dir, short_track_frames=20, short_visit_frames=3)

    assert metrics["total_tracks"] == 3
    assert metrics["verified_tracks"] == 1
    assert metrics["verified_ratio"] == 1 / 3

    # track_length values [50, 5, 3] -> median 5
    assert metrics["track_length_median"] == 5

    # tracks with length < 20: bee_2 (5) and bee_3 (3)
    assert metrics["short_lived_tracks"] == 2
    assert metrics["short_lived_ratio"] == 2 / 3

    # both short-lived tracks are also unverified -> false-positive proxy
    assert metrics["short_lived_unverified_tracks"] == 2

    # bee_1 produces two visit segments: flower "0" for 10 frames (not
    # short) and flower "1" for 2 frames (short, threshold=3)
    assert metrics["visit_segments"] == 2
    assert metrics["short_visit_segments"] == 1
    assert metrics["short_visit_segment_ratio"] == 0.5
    assert metrics["unique_flowers_visited"] == 2
    assert metrics["tracks_with_visits"] == 1


def test_analyze_reports_error_when_verification_info_missing(tmp_path):
    empty_dir = tmp_path / "no_output_yet"
    empty_dir.mkdir()

    metrics = analyze(empty_dir, short_track_frames=20, short_visit_frames=3)

    assert "error" in metrics


def test_percentile_linear_interpolation():
    values = [3, 5, 50]
    assert _percentile(values, 0.10) == 3.4
    assert _percentile(values, 0.90) == 41.0
    assert _percentile([], 0.5) is None
