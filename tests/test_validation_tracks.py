from pathlib import Path

import pandas as pd

from polytrack.validation.tracks import (
    compute_crop_rect,
    compute_track_key,
    find_video_for_csv,
    load_track_csv,
    looks_like_track_csv,
    track_points_by_frame,
)


def _write_track_csv(path: Path, rows: list[tuple]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("nframe,x,y,flower,insect_area,detection_method,confidence\n")
        for row in rows:
            f.write(",".join("" if v is None else str(v) for v in row) + "\n")


def test_compute_track_key_same_first_position_same_key(tmp_path):
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    _write_track_csv(csv_a, [(10, 100.0, 200.0, None, 50, "dl", 0.9), (11, 101.0, 201.0, None, 50, "dl", 0.9)])
    # Same physical detection, jittered by a couple of frames/pixels - well
    # within the default 5-frame / 20-px buckets.
    _write_track_csv(csv_b, [(12, 103.0, 198.0, None, 50, "dl", 0.9), (13, 104.0, 199.0, None, 50, "dl", 0.9)])

    key_a = compute_track_key(csv_a, station="station1")
    key_b = compute_track_key(csv_b, station="station1")
    assert key_a is not None
    assert key_a == key_b


def test_compute_track_key_different_station_different_key(tmp_path):
    csv_a = tmp_path / "a.csv"
    _write_track_csv(csv_a, [(10, 100.0, 200.0, None, 50, "dl", 0.9)])

    key_1 = compute_track_key(csv_a, station="station1")
    key_2 = compute_track_key(csv_a, station="station2")
    assert key_1 != key_2


def test_compute_track_key_different_position_different_key(tmp_path):
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    _write_track_csv(csv_a, [(10, 100.0, 200.0, None, 50, "dl", 0.9)])
    _write_track_csv(csv_b, [(10, 500.0, 600.0, None, 50, "dl", 0.9)])

    key_a = compute_track_key(csv_a, station="station1")
    key_b = compute_track_key(csv_b, station="station1")
    assert key_a != key_b


def test_compute_track_key_empty_track_returns_none(tmp_path):
    csv_empty = tmp_path / "empty.csv"
    _write_track_csv(csv_empty, [(10, None, None, None, None, "fgbg", None)])

    assert compute_track_key(csv_empty, station="station1") is None


def test_load_track_csv_normalises_leading_space_columns(tmp_path):
    csv_path = tmp_path / "legacy.csv"
    csv_path.write_text("nframe, x, y\n1,10,20\n2,11,21\n", encoding="utf-8")

    df = load_track_csv(csv_path)
    assert list(df.columns[:3]) == ["nframe", "x", "y"]
    assert df.iloc[0]["x"] == 10


def test_looks_like_track_csv_true_for_track_false_for_other(tmp_path):
    track_csv = tmp_path / "track.csv"
    track_csv.write_text("nframe,x,y\n1,1,1\n", encoding="utf-8")
    other_csv = tmp_path / "other.csv"
    other_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")

    assert looks_like_track_csv(track_csv) is True
    assert looks_like_track_csv(other_csv) is False


def test_track_points_by_frame_drops_occlusions_and_averages_duplicates():
    df = pd.DataFrame({
        "nframe": [1, 1, 2, 3],
        "x": [10.0, 12.0, 20.0, None],
        "y": [10.0, 14.0, 20.0, None],
    })
    points = track_points_by_frame(df)
    assert len(points) == 2  # frame 3 dropped (occlusion)
    frame1 = points[points["nframe"] == 1].iloc[0]
    assert frame1["x"] == 11.0  # averaged 10 and 12
    assert frame1["y"] == 12.0


def test_compute_crop_rect_pads_and_clamps_to_frame():
    points = pd.DataFrame({"x": [50.0, 100.0], "y": [50.0, 100.0]})
    x0, y0, x1, y1 = compute_crop_rect(width=200, height=200, points=points, pad=20)
    assert (x0, y0, x1, y1) == (30, 30, 120, 120)


def test_compute_crop_rect_clamps_at_frame_edges():
    points = pd.DataFrame({"x": [5.0], "y": [5.0]})
    x0, y0, x1, y1 = compute_crop_rect(width=100, height=100, points=points, pad=80)
    assert x0 == 0 and y0 == 0


def test_compute_crop_rect_empty_points_returns_full_frame():
    empty = pd.DataFrame(columns=["x", "y"])
    assert compute_crop_rect(width=640, height=480, points=empty) == (0, 0, 640, 480)


def test_find_video_for_csv_matches_by_parent_folder_name(tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_path = videos_dir / "clip1.mp4"
    video_path.write_bytes(b"")

    output_dir = tmp_path / "clip1"
    output_dir.mkdir()
    csv_path = output_dir / "clip1_bee_1.csv"
    csv_path.write_text("nframe,x,y\n", encoding="utf-8")

    found = find_video_for_csv(str(csv_path), videos_dir)
    assert found == video_path


def test_find_video_for_csv_returns_none_when_no_match(tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    output_dir = tmp_path / "no_match"
    output_dir.mkdir()
    csv_path = output_dir / "no_match_bee_1.csv"
    csv_path.write_text("nframe,x,y\n", encoding="utf-8")

    assert find_video_for_csv(str(csv_path), videos_dir) is None
