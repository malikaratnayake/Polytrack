"""Events, the control file, and the worker pool."""
import os
import threading
import time

from polytrack import run_control, worker_pool
from polytrack.run_control import DONE, FAILED, NOT_STARTED, STOPPED, RunControl, VideoOutcome, parse_event, send_order


def test_events_round_trip_and_ordinary_text_is_not_an_event(monkeypatch, capsys):
    run_control.emit("progress", frame=1)
    assert capsys.readouterr().out == ""                   # off unless asked for
    monkeypatch.setenv(run_control.ENV_EVENTS, "1")
    run_control.emit("progress", frame=1, name="é\n[x]")
    line = capsys.readouterr().out.strip()
    assert parse_event(line) == {"event": "progress", "frame": 1, "name": "é\n[x]"}
    assert parse_event("clip.mp4 [###] 50%") is None
    assert parse_event("@polytrack {broken") is None


def test_pause_holds_the_run_until_resumed(tmp_path):
    f = tmp_path / "control"
    control = RunControl(f, interval=0.01)
    control.wait_while_paused()                            # no file: carry on
    send_order(f, "pause")
    time.sleep(0.02)
    threading.Timer(0.2, send_order, (f, "run")).start()
    started = time.monotonic()
    control.wait_while_paused()
    assert time.monotonic() - started > 0.1 and control.paused_seconds > 0.1
    send_order(f, "stop")
    time.sleep(0.02)
    assert control.stop_requested()


# ---- worker pool; the target must be importable by the worker processes ----

def _target(item):
    if item == "crash":
        os._exit(9)
    if item == "ends":
        return VideoOutcome(STOPPED, ends_batch=True)
    if item == "slow":
        control = RunControl(interval=0.02)
        for _ in range(500):
            if control.stop_requested():
                return VideoOutcome(STOPPED, detail="saved")
            time.sleep(0.02)
    return VideoOutcome(DONE, detail=item)


def _pool(tmp_path, monkeypatch, items, workers, on_start=lambda i: None):
    f = str(tmp_path / "control")
    monkeypatch.setenv(run_control.ENV_CONTROL, f)
    results = []
    stopped = worker_pool.run_videos(_target, items, workers, f, RunControl(tmp_path / "user", interval=0), on_start,
                                     lambda i, o: results.append((i, o.status)))
    return stopped, results


def test_a_crashed_worker_costs_only_its_own_video(tmp_path, monkeypatch):
    stopped, results = _pool(tmp_path, monkeypatch, ["a", "crash", "b", "c"], 2)
    assert not stopped
    assert sorted(results) == [("a", DONE), ("b", DONE), ("c", DONE), ("crash", FAILED)]


def test_stop_saves_running_videos_and_starts_no_more(tmp_path, monkeypatch):
    def on_start(item):
        if item == "slow":
            send_order(tmp_path / "user", "stop")
    stopped, results = _pool(tmp_path, monkeypatch, ["slow", "x", "y"], 1, on_start)
    assert stopped
    assert sorted(results) == [("slow", STOPPED), ("x", NOT_STARTED), ("y", NOT_STARTED)]


def test_a_worker_that_sees_the_stop_first_still_ends_the_batch(tmp_path, monkeypatch):
    stopped, results = _pool(tmp_path, monkeypatch, ["ends"], 1)
    assert stopped and results == [("ends", STOPPED)]
