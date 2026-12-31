"""Project files and the polytrack commands."""
import csv
import os
import subprocess
import sys

import pytest
import yaml
from batch_helpers import REPO_ROOT, environment, make_clip

from polytrack import cli
from polytrack.config import project
from polytrack.config.loader import validate_schema


def _polytrack(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "polytrack", *map(str, args)], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, env=environment(), cwd=cwd, timeout=200)


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_project_holds_only_changes_and_paths_are_relative_to_it(tmp_path):
    path = _write(tmp_path / "p.yaml", {"polytrack_project": 1, "presets": ["windy_site"],
                                        "directories": {"source": "videos", "output": str(tmp_path / "abs")},
                                        "insect_tracking": {"max_occlusions": 7}})
    config = project.load_config(path)
    default = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    preset = yaml.safe_load((REPO_ROOT / "config" / "presets" / "windy_site.yaml").read_text(encoding="utf-8"))
    assert config["directories"] == {"source": str((tmp_path / "videos").resolve()), "output": str(tmp_path / "abs")}
    assert config["insect_tracking"]["max_occlusions"] == 7
    assert config["insect_tracking"]["min_track_length"] == default["insect_tracking"]["min_track_length"]
    assert preset and config != project.expand({"polytrack_project": 1}, tmp_path)
    assert validate_schema(config) == []


def test_a_complete_config_is_read_exactly_as_written(tmp_path):
    full = yaml.safe_load((REPO_ROOT / "config" / "example.yaml").read_text(encoding="utf-8"))
    del full["insect_tracking"]["max_occlusions"]                # nothing may be filled in
    assert project.load_config(_write(tmp_path / "c.yaml", full)) == full


def test_saving_as_a_project_and_loading_gives_the_same_config(tmp_path):
    config = project.expand({"polytrack_project": 1, "insect_tracking": {"classes": [0, 2], "iou_threshold": 0.5}}, tmp_path)
    config["directories"]["source"] = str(tmp_path.resolve() / "videos")
    saved = project.to_project(config, tmp_path)
    assert saved.pop("directories") == {"source": "videos"}
    assert saved == {"polytrack_project": 1, "insect_tracking": {"classes": [0, 2], "iou_threshold": 0.5}}
    assert project.load_config(_write(tmp_path / "p.yaml", {**saved, "directories": {"source": "videos"}})) == config


def test_a_partial_file_without_the_marker_says_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="polytrack_project: 1"):
        project.load_config(_write(tmp_path / "p.yaml", {"directories": {}}))


def test_classes_are_chosen_by_name(monkeypatch):
    monkeypatch.setattr(cli, "model_class_names", lambda _: {0: "honey_bee", 1: "fly", 2: "Red wasp"})
    assert cli._choose_classes("m.pt", "Red Wasp, honey_bee", "insects", False) == (["Red-wasp", "honey-bee"], [2, 0])
    assert cli._choose_classes("m.pt", None, "insects", False)[1] == [0, 1, 2]
    with pytest.raises(SystemExit, match="does not recognise moth"):
        cli._choose_classes("m.pt", "moth", "insects", False)


def test_from_nothing_to_a_spreadsheet(tmp_path):
    make_clip(tmp_path / "my videos" / "day1.MP4")
    make_clip(tmp_path / "my videos" / "day2.mp4", frames=70)
    r = _polytrack("init", "p", "--videos", "my videos", "--motion-only", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    p = tmp_path / "p.yaml"
    assert set(yaml.safe_load(p.read_text(encoding="utf-8"))) == {"polytrack_project", "directories", "insect_tracking"}
    again = _polytrack("init", "p", "--videos", "my videos", "--motion-only", cwd=tmp_path)
    assert again.returncode == 2 and "already exists" in again.stderr

    r = _polytrack("check", p)
    assert r.returncode == 0 and "2 video(s)" in r.stdout and "Ready to run" in r.stdout, r.stdout + r.stderr
    assert "2 not started" in _polytrack("status", p).stdout

    r = _polytrack("run", p)
    assert r.returncode == 0 and "2 done" in r.stdout and "visits.csv" in r.stdout, r.stdout + r.stderr
    root = tmp_path / "my videos_results" / "Polytrack"
    with open(root / "summary.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(row["video"], row["insects_unconfirmed"]) for row in rows] == [("day1", "1"), ("day2", "1")]
    assert "2 skipped" in _polytrack("run", p).stdout            # running again continues
    assert "2 finished" in _polytrack("status", p).stdout

    (root / "visits.csv").unlink()
    assert _polytrack("export", p).returncode == 0 and (root / "visits.csv").exists()
    r = _polytrack("stitch", root)
    assert r.returncode == 0 and "2 tracks became 2" in r.stdout, r.stdout + r.stderr


def test_mistakes_get_plain_messages(tmp_path):
    missing = _polytrack("run", tmp_path / "none.yaml")
    assert missing.returncode == 2 and "Cannot open" in missing.stderr
    unknown = _polytrack("rnu", "x")
    assert unknown.returncode == 2 and "Unknown command" in unknown.stderr
    p = _write(tmp_path / "p.yaml", {"polytrack_project": 1, "directories": {"source": str(tmp_path), "output": ""}})
    check = _polytrack("check", p)
    assert check.returncode == 1 and "model not found" in check.stdout and "No videos found" in check.stdout
    tool = _polytrack("tool", "check_videos", tmp_path)
    assert "0 videos" in tool.stdout
    assert all("Traceback" not in x.stderr for x in (missing, unknown, check, tool))


def test_help_does_not_load_the_detectors():
    code = "import sys; from polytrack import cli; cli.main([]); assert not {'torch','cv2'} & set(sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env=environment(), capture_output=True).returncode == 0


def test_check_finds_what_would_stop_the_run(tmp_path):
    make_clip(tmp_path / "v" / "a.mp4")
    (tmp_path / "file").write_text("", encoding="utf-8")
    (tmp_path / "ann").mkdir()
    (tmp_path / "bad.pt").write_text("not a model", encoding="utf-8")
    good = {"polytrack_project": 1, "directories": {"source": "v", "output": "out"},
            "insect_tracking": {"detectors": ["fgbg_detection"]}}
    detection = {"model": "bad.pt", "architecture": "typo"}
    cases = [({"insect_tracking": {"detector_properties": {"dl_detection": detection}}}, "typo"),
             ({"directories": {"source": "v", "output": "file/out"}}, "cannot be saved"),
             ({"directories": {"source": "v"}}, "Choose where to save"),
             ({"source": {"start_frame": 999}}, "past its end"),
             ({"source": {"start_frame": "abc"}}, "start_frame"),
             ({"flower_tracking": {"track": True, "position_source": "annotation", "annotation_directory": "ann"}},
              "No .txt annotation files"),
             ({"insect_tracking": {"detector_properties": {"dl_detection": {"model": "bad.pt"}}}}, "cannot be read")]
    for change, message in cases:
        r = _polytrack("check", _write(tmp_path / "p.yaml", {**good, **change}))
        assert r.returncode == 1 and message in r.stdout, (message, r.stdout, r.stderr[-500:])
    assert not (tmp_path / "out").exists()
    assert _polytrack("check", _write(tmp_path / "p.yaml", good)).returncode == 0


def test_results_beside_videos_in_several_folders_are_found(tmp_path):
    make_clip(tmp_path / "v" / "s1" / "a.mp4")
    make_clip(tmp_path / "v" / "s2" / "b.mp4", frames=70)
    (tmp_path / "v" / "broken.txt").write_text("", encoding="utf-8")
    p = _write(tmp_path / "p.yaml", {"polytrack_project": 1, "directories": {"source": "v", "output": ""},
                                     "insect_tracking": {"detectors": ["fgbg_detection"]}})
    assert _polytrack("run", p).returncode == 0
    r = _polytrack("export", p)
    assert r.returncode == 0 and r.stdout.count("1 video(s)") == 2, r.stdout + r.stderr


def test_options_before_the_project_are_refused():
    with pytest.raises(SystemExit, match="project file first"):
        cli.run(["--output-dir", "x", "p.yaml"])


def test_check_accepts_an_rfdetr_model_saved_as_pt(tmp_path):
    import torch
    make_clip(tmp_path / "v" / "a.mp4")
    torch.save({"model": {}, "args": {"encoder": "dinov2", "num_classes": 1}}, tmp_path / "rf.pt")
    p = _write(tmp_path / "p.yaml", {"polytrack_project": 1, "directories": {"source": "v", "output": "o"},
               "insect_tracking": {"detector_properties": {"dl_detection": {"model": "rf.pt", "architecture": "rfdetr"}}}})
    assert "cannot be read" not in _polytrack("check", p).stdout
