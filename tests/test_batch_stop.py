"""Stopping ends the whole batch and keeps the tracks found so far."""
import os
import signal
import subprocess
import sys

import pytest
from batch_helpers import command, environment, make_clip, make_config

from polytrack.run_control import parse_event

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")


@pytest.mark.parametrize("how, workers, code", [
    (signal.SIGINT, 1, 130), (signal.SIGINT, 2, 130), (signal.SIGTERM, 1, 143), (signal.SIGTERM, 2, 143),
    ("file", 1, 130), ("file", 2, 130),
])
def test_stop(tmp_path, how, workers, code):
    src = tmp_path / "in"
    make_clip(src / "a.mp4", frames=3000)
    for name in "bcd":
        os.link(src / "a.mp4", src / f"{name}.mp4")
    control = tmp_path / "control"
    args = ["--events", "--num-workers", workers, "--skip-existing"]
    if how == "file":
        args += ["--control-file", control]
    p = subprocess.Popen(command(make_config(tmp_path, src, tmp_path / "out"), *args),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment(),
                         start_new_session=True)
    events, text = [], []
    try:
        for line in p.stdout:
            text.append(line)
            event = parse_event(line)
            if event:
                events.append(event)
                if event["event"] == "progress" and event["frame"] >= 300 and "sent" not in text:
                    text.append("sent")
                    if how == "file":
                        control.write_text("stop", encoding="utf-8")
                    else:
                        os.killpg(p.pid, how)            # as a terminal or a scheduler does
        p.wait(timeout=60)
    finally:
        p.stdout.close()
        if p.poll() is None:
            p.kill()
    assert p.returncode == code, "".join(text)[-3000:]
    finished = {e["index"]: e["status"] for e in events if e["event"] == "video_finished"}
    assert sorted(finished.values()) == ["not_started"] * (4 - workers) + ["stopped"] * workers
    assert events[-1]["event"] == "run_finished" and events[-1]["exit_code"] == code
    first = tmp_path / "out" / "Polytrack" / "a"
    assert (first / "INTERRUPTED").exists() and not list(first.parent.glob(".*.running"))
    assert list(first.rglob("a_*.csv")) and not (first / "run_summary.json").exists()


def test_stop_before_the_first_frame_and_two_runs_at_once(tmp_path):
    video = make_clip(tmp_path / "in" / "a.mp4", frames=900)
    cfg = make_config(tmp_path, video, tmp_path / "out")
    # The stop is already waiting when tracking begins: patched in after the between-videos check.
    code = ("import sys; from polytrack import main, run_control as rc; real = main._track_video\n"
            "def f(*a, **k): rc.request_stop(); return real(*a, **k)\n"
            "main._track_video = f; main.cli_main()")
    p = subprocess.run([sys.executable, "-c", code, "--config", str(cfg)], capture_output=True, text=True,
                       env=environment(), timeout=100)
    assert p.returncode == 130 and "1 stopped" in p.stdout, p.stdout + p.stderr[-1500:]

    runs = [subprocess.Popen(command(cfg, "--override-output"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env=environment()) for _ in range(2)]
    text = [r.communicate(timeout=100)[0] for r in runs]
    info = tmp_path / "out" / "Polytrack" / "a" / "a_verification_Info.csv"
    rows = info.read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(set(rows)), text                     # never two runs writing one folder
    assert 0 in [r.returncode for r in runs]
