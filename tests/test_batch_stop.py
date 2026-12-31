"""Stopping ends the whole batch and keeps the tracks found so far."""
import os
import signal
import subprocess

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
                        control.write_text("stop")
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
    assert (first / "INTERRUPTED").exists() and not (first / "RUNNING").exists()
    assert list(first.rglob("a_*.csv")) and not (first / "run_summary.json").exists()
