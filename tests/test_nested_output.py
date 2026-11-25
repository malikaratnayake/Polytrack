"""A folder of videos in sub-folders gives an output with the same sub-folders."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from polytrack.main import relative_output_dirs
from polytrack.validation import summary_compare, transfer

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---- the mapping --------------------------------------------------------------------------

def test_a_flat_input_gives_a_flat_output(tmp_path):
    vids = [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")]
    assert relative_output_dirs(vids, tmp_path) == {v: "" for v in vids}


def test_sub_folders_are_kept_and_top_level_videos_stay_flat(tmp_path):
    vids = [str(tmp_path / "top.mp4"), str(tmp_path / "N01" / "day1" / "a.mp4"), str(tmp_path / "N02" / "a.mp4")]
    assert relative_output_dirs(vids, tmp_path) == {vids[0]: "", vids[1]: "N01/day1", vids[2]: "N02"}


def test_a_single_video_file_is_flat(tmp_path):
    v = str(tmp_path / "N01" / "a.mp4")
    assert relative_output_dirs([v], None) == {v: ""}


def test_a_video_outside_the_input_folder_is_kept_flat(tmp_path):
    other = tmp_path / "elsewhere" / "a.mp4"
    root = tmp_path / "input"
    root.mkdir()
    assert relative_output_dirs([str(other)], root) == {str(other): ""}


# ---- end to end --------------------------------------------------------------------------

def _clip(path: Path, n=60):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.normal(120, 6, (270, 480)).clip(0, 255).astype(np.uint8), (0, 0), 2)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 270), True)
    for i in range(n):
        f = bg.copy()
        if i >= 10:
            cv2.circle(f, (60 + 3 * i, 135), 9, 30, -1)
        w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    w.release()


def _run(tmp_path, source, output, *extra):
    cfg = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text())
    cfg["directories"] = {"source": str(source), "output": str(output)}
    cfg["insect_tracking"]["detectors"] = ["fgbg_detection"]
    cfg["output"].update(save=False, save_insect_snapshots=False, resolution=[480, 270])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, "-m", "polytrack.main", "--config", str(cfg_path), *extra],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_the_output_has_the_same_folders_as_the_input(tmp_path):
    src = tmp_path / "in"
    _clip(src / "N01" / "day1" / "clip.mp4")
    _clip(src / "N02" / "clip.mp4")                  # the same name in another folder
    out = tmp_path / "out"
    _run(tmp_path, src, out)
    root = out / "Polytrack"
    assert (root / "N01" / "day1" / "clip" / "run_summary.json").exists()
    assert (root / "N02" / "clip" / "run_summary.json").exists()
    assert not (root / "clip").exists()              # no flat folder, and no collision between the two
    # the readers find both, under distinct keys
    assert len(summary_compare.load_summaries(root)) == 2
    assert set(transfer.load_run(root)) == {"N01/day1/clip", "N02/clip"}


def test_resume_works_on_the_nested_layout(tmp_path):
    src = tmp_path / "in"
    _clip(src / "N01" / "clip.mp4")
    out = tmp_path / "out"
    _run(tmp_path, src, out)
    summary = out / "Polytrack" / "N01" / "clip" / "run_summary.json"
    before = summary.stat().st_mtime_ns
    _run(tmp_path, src, out, "--skip-existing")      # finished: skipped, not redone
    assert summary.stat().st_mtime_ns == before
    summary.unlink()                                  # unfinished: redone
    _run(tmp_path, src, out, "--skip-existing")
    assert json.loads(summary.read_text())["stats"]["frames_read"] == 60


def test_a_flat_input_is_unchanged(tmp_path):
    src = tmp_path / "in"
    _clip(src / "clip.mp4")
    out = tmp_path / "out"
    _run(tmp_path, src, out)
    assert (out / "Polytrack" / "clip" / "run_summary.json").exists()


def test_a_single_video_file_is_unchanged(tmp_path):
    src = tmp_path / "in" / "N01" / "clip.mp4"
    _clip(src)
    out = tmp_path / "out"
    _run(tmp_path, src, out)
    assert (out / "Polytrack" / "clip" / "run_summary.json").exists()
