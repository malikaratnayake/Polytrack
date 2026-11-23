"""run_tracking_array.slurm with a stand-in python: no GPU, no videos needed."""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "run_tracking_array.slurm"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

# Stands in for `python -u -m polytrack.main ...`: logs its arguments and, unless the
# video name contains "bad", writes run_summary.json the way a finished run does.
FAKE_PYTHON = """#!/bin/bash
if [ "$1" = "-c" ] || [ "$1" = "--version" ]; then echo "fake"; exit 0; fi
video=""; out=""
while [ $# -gt 0 ]; do
  case "$1" in --input-dir) video=$2; shift;; --output-dir) out=$2; shift;; esac
  shift
done
stem=$(basename "${video%.*}")
echo "$stem workers=$POLYTRACK_WORKERS" >> "$FAKE_LOG"
rm -rf "$out/Polytrack/$stem"; mkdir -p "$out/Polytrack/$stem"
case "$stem" in *bad*) ;; *) echo '{}' > "$out/Polytrack/$stem/run_summary.json";; esac
"""


@pytest.fixture
def batch(tmp_path):
    fake = tmp_path / "fakepython"
    fake.write_text(FAKE_PYTHON)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    names = ["v1", "v2", "v3", "bad4", "v5"]
    videos = []
    for n in names:
        p = tmp_path / f"{n}.mp4"
        p.write_bytes(b"x")
        videos.append(p)
    listing = tmp_path / "videos.txt"
    listing.write_text("".join(f"{p}\n" for p in videos))
    (tmp_path / "c.yaml").write_text("insect_tracking: {}\n")
    env = dict(os.environ, PYTHON=str(fake), SKIP_ENV="1", REPO_DIR=str(tmp_path), CONFIG_FILE=str(tmp_path / "c.yaml"),
               VIDEO_LIST=str(listing), OUT_ROOT=str(tmp_path / "out"), FAKE_LOG=str(tmp_path / "log.txt"),
               TMPDIR=str(tmp_path), VIDEOS_PER_TASK="2", MIN_SECONDS_LEFT="0")
    return tmp_path, env


def _run(env, **extra):
    return subprocess.run(["bash", str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, timeout=60)


def _processed(tmp_path):
    log = tmp_path / "log.txt"
    return sorted(line.split()[0] for line in log.read_text().splitlines()) if log.exists() else []


def test_each_array_task_takes_its_own_block_of_the_list(batch):
    tmp_path, env = batch
    assert _run(env, SLURM_ARRAY_TASK_ID="1").returncode == 0
    assert _processed(tmp_path) == ["bad4", "v3"]
    assert (tmp_path / "out/Polytrack/v3/run_summary.json").exists()


def test_a_block_past_the_end_of_the_list_does_nothing(batch):
    tmp_path, env = batch
    result = _run(env, SLURM_ARRAY_TASK_ID="9")
    assert result.returncode == 0 and "Nothing to do" in result.stdout
    assert _processed(tmp_path) == []


def test_finished_videos_are_skipped_and_unfinished_ones_redone(batch):
    tmp_path, env = batch
    _run(env, SLURM_ARRAY_TASK_ID="1")                  # v3 finishes, bad4 leaves no summary
    (tmp_path / "log.txt").unlink()
    _run(env, SLURM_ARRAY_TASK_ID="1")
    assert _processed(tmp_path) == ["bad4"]             # v3 skipped, bad4 tried again
    incomplete = (tmp_path / "out/incomplete_videos.txt").read_text().split()
    assert [Path(p).stem for p in incomplete] == ["bad4", "bad4"]


def test_workers_split_a_block_and_share_the_cpus(batch):
    tmp_path, env = batch
    _run(env, SLURM_ARRAY_TASK_ID="0", VIDEOS_PER_TASK="4", WORKERS="2")
    log = (tmp_path / "log.txt").read_text().splitlines()
    assert sorted(l.split()[0] for l in log) == ["bad4", "v1", "v2", "v3"]
    assert all(l.endswith("workers=2") for l in log)


def test_no_new_video_is_started_when_time_is_nearly_up(batch):
    tmp_path, env = batch
    result = _run(env, SLURM_ARRAY_TASK_ID="0", TIME_LIMIT_SECONDS="100", MIN_SECONDS_LEFT="500")
    assert "Not enough time left" in result.stdout
    assert _processed(tmp_path) == []


def test_missing_settings_are_reported(batch):
    tmp_path, env = batch
    env = {k: v for k, v in env.items() if k != "OUT_ROOT"}
    result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "must be set" in result.stderr


def test_a_missing_config_file_stops_the_task_before_any_video(batch):
    tmp_path, env = batch
    result = _run(env, SLURM_ARRAY_TASK_ID="0", CONFIG_FILE=str(tmp_path / "nope.yaml"))
    assert result.returncode == 2 and "CONFIG_FILE not found" in result.stderr
    assert _processed(tmp_path) == []


def test_the_task_log_names_the_code_and_config_it_runs(batch):
    tmp_path, env = batch
    result = _run(env, SLURM_ARRAY_TASK_ID="0")
    assert "Code: " in result.stdout and "Config: " in result.stdout
