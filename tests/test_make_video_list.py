import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import make_video_list as mvl  # noqa: E402


def _touch(root: Path, *names: str) -> None:
    for n in names:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_extensions_are_case_insensitive_and_nested_folders_are_searched(tmp_path):
    _touch(tmp_path, "a/DAY1/N01_1.MP4", "a/DAY1/N01_2.mov", "a/DAY1/notes.txt", "top.mkv")
    videos, _ = mvl.collect_videos([tmp_path])
    assert [v.name for v in videos] == ["N01_1.MP4", "N01_2.mov", "top.mkv"]


def test_annotated_outputs_and_hidden_files_are_left_out(tmp_path):
    _touch(tmp_path, "d/N01_1.mp4", "d/N01_1_out.mp4", "d/._N01_1.mp4", ".trash/N01_9.mp4")
    videos, skipped = mvl.collect_videos([tmp_path])
    assert [v.name for v in videos] == ["N01_1.mp4"]
    assert skipped == {"excluded file name": 2, "inside a hidden folder": 1}


def test_excluded_folders_match_by_name_part_not_by_the_root_path(tmp_path):
    _touch(tmp_path / "ERROR VIDEOS root", "25-04_ERROR VIDEOS/N01_1.mp4", "26-04_DAY1/N01_2.mp4")
    videos, skipped = mvl.collect_videos([tmp_path / "ERROR VIDEOS root"], exclude_dirs=["error videos"])
    assert [v.name for v in videos] == ["N01_2.mp4"]       # the root's own name is not tested
    assert skipped == {"inside an excluded folder": 1}


def test_duplicate_names_are_found_and_first_is_kept_on_request(tmp_path):
    _touch(tmp_path, "cam/N06_1.mp4", "cam/DAY1/N06_1.mp4", "cam/DAY1/N06_2.mp4")
    videos, _ = mvl.collect_videos([tmp_path])
    dups = mvl.find_duplicates(videos)
    assert list(dups) == ["N06_1"] and len(dups["N06_1"]) == 2
    kept = mvl.drop_duplicates(videos)
    assert [v.stem for v in kept] == ["N06_1", "N06_2"]


def test_main_refuses_duplicates_by_default_and_writes_the_list_otherwise(tmp_path, capsys):
    _touch(tmp_path, "a/N06_1.mp4", "b/N06_1.mp4", "b/N06_2.mp4")
    out = tmp_path / "list.txt"
    assert mvl.main([str(tmp_path), "--out", str(out)]) == 2
    assert not out.exists()
    assert mvl.main([str(tmp_path), "--out", str(out), "--duplicates", "first", "--per-task", "2"]) == 0
    lines = out.read_text().split()
    assert [Path(p).name for p in lines] == ["N06_1.mp4", "N06_2.mp4"]
    assert "--array=0-0" in capsys.readouterr().out


def test_done_in_leaves_out_finished_videos(tmp_path):
    videos_dir, out_root = tmp_path / "v", tmp_path / "out"
    _touch(videos_dir, "N01_1.mp4", "N01_2.mp4", "N01_3.mp4")
    _touch(out_root, "Polytrack/N01_1/run_summary.json", "Polytrack/N01_2/N01_2.log")   # 2 started, not finished
    out = tmp_path / "list.txt"
    assert mvl.main([str(videos_dir), "--out", str(out), "--done-in", str(out_root)]) == 0
    assert [Path(p).name for p in out.read_text().split()] == ["N01_2.mp4", "N01_3.mp4"]


def test_no_videos_is_an_error(tmp_path):
    assert mvl.main([str(tmp_path), "--out", str(tmp_path / "x.txt")]) == 1
