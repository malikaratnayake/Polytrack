"""The app's Run page, following real runs."""
import os
import time

import yaml
from app_helpers import until, wait, window  # noqa: F401
from batch_helpers import make_clip, make_config
from PySide6.QtWidgets import QMessageBox

from polytrack.run_process import LineReader


def _open(window, cfg):  # noqa: F811
    assert window.open_project(cfg)
    window.go("run")
    until(lambda: not window.run_page._looking)
    return window.run_page


def test_rows_show_what_really_happened(tmp_path, window):  # noqa: F811
    src = tmp_path / "in"
    make_clip(src / "a.MP4")
    (src / "b.mp4").write_bytes(b"not a video")
    page = _open(window, make_config(tmp_path, src, tmp_path / "out"))
    page.start()
    until(lambda: not page.busy)
    assert [v.state for v in page.videos] == ["done", "failed"]
    assert "cannot be read" in page.table.item(1, 2).text()
    assert "1 video needs your attention" in page.lead.text()
    assert page.note() == (True, "1 of 2 done")                 # the other can never be done
    assert page.start_button.isVisibleTo(page)


def test_pause_and_stop(tmp_path, window, monkeypatch):  # noqa: F811
    said = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: said.append(a[1])))
    src = tmp_path / "in"
    make_clip(src / "a.mp4", frames=6000)
    os.link(src / "a.mp4", src / "b.mp4")
    cfg = make_config(tmp_path, src, tmp_path / "out")
    page = _open(window, cfg)
    page.start()
    until(lambda: page.videos[0].share > 0.05)

    other = tmp_path / "other.yaml"
    other.write_text(cfg.read_text(encoding="utf-8"), encoding="utf-8")
    assert not window.open_project(other) and said           # one run at a time
    window.go_home()
    assert window.open_project(cfg) and window.here == "run"    # but always a way back to it

    page._pause()
    wait(1)
    held = page.videos[0].share
    wait(1)
    assert page.videos[0].share == held and page.note() == (False, "Paused, 0 of 2 done")
    page._pause()
    until(lambda: page.videos[0].share > held)

    page._ask_stop()
    assert page.question.isVisibleTo(page) and page.busy
    started = time.monotonic()
    page.yes_button.click()
    assert time.monotonic() - started < 0.5                  # the window never freezes
    until(lambda: not page.busy)
    assert [v.state for v in page.videos] == ["stopped", "not_started"]
    assert not page.note()[0]


def test_closing_while_running_saves_first(tmp_path, window, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    src = make_clip(tmp_path / "in" / "a.mp4", frames=6000)
    page = _open(window, make_config(tmp_path, src, tmp_path / "out"))
    codes = []
    page.finished.connect(codes.append)
    page.start()
    until(lambda: page.videos[0].share > 0.05)
    window.close()
    assert window.isVisible()
    until(lambda: codes)
    assert codes == [130] and not window.isVisible()


def test_lines_split_across_chunks_are_joined():
    reader = LineReader()
    data = 'x\r@polytrack {"event": "é"}\nlast'.encode()
    lines = [line for i in range(len(data)) for line in reader.feed(data[i:i + 1])]
    assert lines == ["x", '@polytrack {"event": "é"}'] and reader.feed(b"", final=True) == ["last"]


def test_videos_tracked_with_other_settings_are_pointed_out(tmp_path, window):  # noqa: F811
    src = make_clip(tmp_path / "in" / "a.mp4")
    cfg = make_config(tmp_path, src, tmp_path / "out")
    page = _open(window, cfg)
    page.start()
    until(lambda: not page.busy)
    until(lambda: not page._looking)
    assert "found" in page.table.item(0, 2).text()           # still there once the folder was read again
    assert page._other_settings == 0                         # the app and the engine agree on what "same" means
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config["insect_tracking"]["max_occlusions"] = 7
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert window.open_project(cfg)
    window.go("run")
    until(lambda: not page._looking)
    assert page._other_settings == 1 and "different settings" in page.lead.text()
