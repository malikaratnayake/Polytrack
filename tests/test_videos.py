"""Which files count as videos, and what their output folders are called."""
from pathlib import Path

from polytrack.validation.tracks import find_video_for_csv
from polytrack.videos import find_result_files, find_videos, is_video, output_names


def _touch(path: Path, text="") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_the_case_of_the_extension_does_not_matter():
    assert all(is_video(n) for n in ("a.MP4", "a.mp4", "a.MOV", "a.mkv", "a.MTS", "a.mts", "a.h264"))
    assert not any(is_video(n) for n in ("a.txt", "a", "._a.mp4", ".a.mp4"))


def test_a_folder_gives_its_own_videos_and_counts_the_rest(tmp_path):
    a, b = _touch(tmp_path / "a.MP4"), _touch(tmp_path / "b.mov")
    _touch(tmp_path / "sub" / "c.mp4")
    found = find_videos(tmp_path)
    assert found.videos == [str(a), str(b)] and found.ignored_in_subfolders == 1


def test_sub_folders_are_searched_when_the_folder_itself_has_no_videos(tmp_path):
    c = _touch(tmp_path / "N1" / "c.MKV")
    assert find_videos(tmp_path).videos == [str(c)]


def test_polytracks_own_output_is_never_searched(tmp_path):
    _touch(tmp_path / "Polytrack" / "a" / "config_copy.yaml")
    _touch(tmp_path / "Polytrack" / "a" / "a_out.mp4")
    _touch(tmp_path / "Polytrack" / "_previous" / "a" / "a_out.mp4")
    assert find_videos(tmp_path).videos == []


def test_a_missing_folder_has_no_videos(tmp_path):
    assert find_videos(tmp_path / "nowhere").videos == []


def test_videos_that_differ_only_in_extension_get_separate_folders():
    names = output_names(["/v/clip.avi", "/v/clip.MP4", "/v/other.mp4", "/w/clip.mp4"])
    assert names == {"/v/clip.avi": "clip_avi", "/v/clip.MP4": "clip_MP4",
                     "/v/other.mp4": "other", "/w/clip.mp4": "clip"}


def test_no_output_folder_is_shared_or_inside_another():
    names = output_names(["/v/day1.mp4", "/v/day1/clip.mp4", "/v/x.avi", "/v/x.mp4", "/v/x_mp4.avi"])
    assert names["/v/day1.mp4"] == "day1_mp4" and names["/v/day1/clip.mp4"] == "clip"
    assert names["/v/x_mp4.avi"] == "x_mp4"
    assert len({str(Path(v).parent / n) for v, n in names.items()}) == 5


def test_a_clip_of_another_recording_is_not_shown(tmp_path):
    video = _touch(tmp_path / "in" / "siteA" / "GX1.mp4", "other recording")
    track = _touch(tmp_path / "out" / "siteB" / "GX1" / "GX1_bee_1.csv")
    _touch(track.parent / "run_summary.json", '{"video": {"name": "GX1.mp4", "size_bytes": 3}}')
    assert find_video_for_csv(str(track), tmp_path / "in") is None
    video.write_text("abc", encoding="utf-8")
    assert find_video_for_csv(str(track), tmp_path / "in") == video


def test_kept_earlier_results_are_left_out_of_scans(tmp_path):
    now = _touch(tmp_path / "clip" / "clip_bee_1.csv")
    _touch(tmp_path / "_previous" / "clip" / "clip_bee_1.csv")
    assert find_result_files(tmp_path, "*.csv") == [now]
    old = tmp_path / "_previous" / "clip"
    assert len(find_result_files(old, "*.csv")) == 1       # unless asked for directly


def test_the_original_video_is_shown_not_the_annotated_copy(tmp_path):
    video = _touch(tmp_path / "in" / "clip.MKV")
    track = _touch(tmp_path / "out" / "Polytrack" / "clip" / "unverified" / "clip_x_1.csv")
    annotated = _touch(tmp_path / "out" / "Polytrack" / "clip" / "clip_out.mp4")
    assert find_video_for_csv(str(track), tmp_path / "in") == video
    video.unlink()
    assert find_video_for_csv(str(track), tmp_path / "in") == annotated


def test_videos_of_one_name_are_told_apart_by_their_folder(tmp_path):
    for site in ("N1", "N2"):
        _touch(tmp_path / "in" / site / "clip.mp4")
    track = _touch(tmp_path / "out" / "Polytrack" / "N2" / "clip" / "clip_bee_1.csv")
    assert find_video_for_csv(str(track), tmp_path / "in") == tmp_path / "in" / "N2" / "clip.mp4"
    flat = _touch(tmp_path / "out" / "Polytrack" / "clip" / "clip_bee_1.csv")
    assert find_video_for_csv(str(flat), tmp_path / "in") is None      # a tie: never guess
