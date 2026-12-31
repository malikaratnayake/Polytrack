"""The app's run screen, following real runs."""
import os
import time

import pytest
import yaml
from batch_helpers import REPO_ROOT, make_clip, make_config

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from polytrack import uikit  # noqa: E402
from polytrack.run_process import LineReader  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(uikit, "THEME", uikit.THEME or uikit.ThemeManager(qt))
    from polytrack.polytrack_ui import PolytrackApp
    window = PolytrackApp()
    yield qt, window
    window.processing._run.end_now()
    _until(qt, lambda: not window.processing.busy, 20)
    window.deleteLater()


def _until(qt, condition, seconds=90):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        qt.processEvents()
        time.sleep(0.01)


def _start(window, cfg, **kwargs):
    copy = cfg.with_name("run.yaml")
    copy.write_text(cfg.read_text())                     # the app deletes its copy afterwards
    window._on_continue(str(copy), yaml.safe_load(cfg.read_text()), **kwargs)


def test_rows_show_what_really_happened(tmp_path, app):
    qt, window = app
    src = tmp_path / "in"
    make_clip(src / "a.MP4")
    (src / "b.mp4").write_bytes(b"not a video")
    _start(window, make_config(tmp_path, src, tmp_path / "out"))
    _until(qt, lambda: not window.processing.busy)
    assert [r.state for r in window.processing._rows] == ["done", "failed"]
    assert "cannot be read" in window.processing._rows[1].toolTip()
    assert "1 need attention" in window.header.run_pill.text()


def test_pause_second_run_and_stop(tmp_path, app, monkeypatch):
    qt, window = app
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[1]))
    src = tmp_path / "in"
    make_clip(src / "a.mp4", frames=6000)
    os.link(src / "a.mp4", src / "b.mp4")
    cfg = make_config(tmp_path, src, tmp_path / "out")
    _start(window, cfg)
    screen = window.processing
    _until(qt, lambda: screen._rows[0].ratio > 0.05)

    _start(window, cfg)
    assert said == ["A run is in progress"]

    screen._toggle_pause()
    _until(qt, lambda t=time.monotonic(): time.monotonic() - t > 1)
    held = screen._rows[0].ratio
    _until(qt, lambda t=time.monotonic(): time.monotonic() - t > 1)
    assert screen._rows[0].ratio == held
    screen._toggle_pause()
    _until(qt, lambda: screen._rows[0].ratio > held)

    started = time.monotonic()
    screen._stop()
    assert time.monotonic() - started < 0.5              # the window never freezes
    _until(qt, lambda: not screen.busy)
    assert [r.state for r in screen._rows] == ["stopped", "not_started"]
    assert "stopped" in window.header.run_pill.text()


def test_closing_after_stop_still_saves(tmp_path, app, monkeypatch):
    qt, window = app
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    src = make_clip(tmp_path / "in" / "a.mp4", frames=6000)
    _start(window, make_config(tmp_path, src, tmp_path / "out"))
    codes = []
    window.processing.runFinished.connect(codes.append)
    _until(qt, lambda: window.processing._rows[0].ratio > 0.05)
    window.processing._stop()
    window.close()
    _until(qt, lambda: codes)
    assert codes == [130]


def test_lines_split_across_chunks_are_joined():
    reader = LineReader()
    data = 'x\r@polytrack {"event": "é"}\nlast'.encode()
    lines = [line for i in range(len(data)) for line in reader.feed(data[i:i + 1])]
    assert lines == ["x", '@polytrack {"event": "é"}'] and reader.feed(b"", final=True) == ["last"]


def test_a_project_file_opened_and_saved_in_the_app_stays_small(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from polytrack import polytrack_ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a: None))
    path = tmp_path / "p.yaml"
    text = {"polytrack_project": 1, "directories": {"source": "in", "output": "out"},
            "insect_tracking": {"max_occlusions": 7}}
    path.write_text(yaml.safe_dump(text))
    screen = polytrack_ui.SetupScreen(lambda *a: None)
    screen._load_config(str(path))
    assert screen._config["directories"]["source"] == str(tmp_path.resolve() / "in")
    assert screen._save_config() == str(path)
    assert yaml.safe_load(path.read_text()) == text

    # A file that cannot be opened leaves the open one, and its kind, alone.
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a: None))
    (tmp_path / "bad.yaml").write_text("directories: [")
    screen._load_config(str(tmp_path / "bad.yaml"))
    full = tmp_path / "full.yaml"
    full.write_text((REPO_ROOT / "config" / "example.yaml").read_text())
    screen._load_config(str(full))
    (tmp_path / "bad.yaml").write_text("polytrack_project: 1\npresets: [nope]")
    screen._load_config(str(tmp_path / "bad.yaml"))
    assert not screen._is_project and screen._config_path == str(full)

    # A new project from another one keeps its preset's settings and its folders.
    monkeypatch.setattr(polytrack_ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "n/q.yaml"), "")))
    path.write_text(yaml.safe_dump({**text, "presets": ["windy_site"]}))
    from polytrack.config.project import load_config
    screen._new_config_from(path, "")
    assert screen._is_project and load_config(tmp_path / "n/q.yaml") == load_config(path)
    app.processEvents()
