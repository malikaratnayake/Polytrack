"""The app's pages, driven the way a person would, on the sample project."""
import os
from pathlib import Path

import pytest
import yaml
from app_helpers import until, window  # noqa: F401
from batch_helpers import REPO_ROOT, make_clip
from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QInputDialog, QMessageBox, QPushButton

from polytrack.app import home, results
from polytrack.app.project_file import Project
from polytrack.config.project import load_config


def track_files(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*.csv"))}


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    """The sample project, tracked from the command line."""
    import subprocess
    import sys

    from polytrack.app.scene import make_sample
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    path = make_sample(tmp_path_factory.mktemp("tracked") / "sample")
    subprocess.run([sys.executable, "-m", "polytrack.cli", "run", str(path)], check=True, capture_output=True,
                   env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    return path


@pytest.fixture
def project(tracked, tmp_path):
    import shutil
    folder = tmp_path / "sample"
    shutil.copytree(tracked.parent, folder)
    return folder / tracked.name


def test_from_the_sample_to_results_and_the_command_line_agrees(window, tracked):  # noqa: F811
    window.open_sample()
    until(lambda: window.here == "check")
    check = window.check_page
    until(lambda: check.count is not None)
    assert check.count == 3 and not check.note()[0]
    check._answer("false")
    until(lambda: not check.run.running and check.count is not None)
    assert check._wanted() != window.project.config
    check._undo()
    until(lambda: not check.run.running and check.count is not None)
    before = window.project.path.read_text(encoding="utf-8")
    check._accept()
    assert window.here == "run" and check.note()[0]
    assert window.project.path.read_text(encoding="utf-8") == before          # nothing was changed, so nothing is written
    until(lambda: not window.run_page.busy)
    until(lambda: window.review_page.insects)
    assert window.steps["run"].done and not window.steps["review"].done
    window.go("results")
    until(lambda: window.results_page.found)
    app = track_files(Path(window.project.output))
    command_line = track_files(Path(Project(tracked).output))
    assert app and app == command_line


def test_new_project_needs_no_typing(window, tmp_path):  # noqa: F811
    window.new_project()
    page = window.setup_page
    assert not page.done_button.isEnabled()
    make_clip(tmp_path / "Field day" / "a.mp4")
    page.set_videos(str(tmp_path / "Field day"))
    until(lambda: page.info)
    page.by_movement.setChecked(True)
    assert page.done_button.isEnabled() and page.name.text() == "Field day"
    page.finish()
    assert window.here == "check" and window.project.path == (tmp_path / "Field day.yaml").resolve()
    saved = load_config(window.project.path)
    assert saved["insect_tracking"]["detectors"] == ["fgbg_detection"]
    assert not (tmp_path / "Field day" / "Field day.yaml").exists()      # nothing among the videos
    assert home.recent_projects()[0]["path"] == str(window.project.path)


def test_answers_count_in_the_results_at_once(window, project):  # noqa: F811
    assert window.open_project(project) and window.here == "results"
    until(lambda: window.results_page.found and window.review_page.insects)
    numbers = window.results_page.numbers
    assert numbers["insects"][0].text() == "0" and numbers["unsure"][0].text() == "3"

    window.go("review")
    review = window.review_page
    until(lambda: not review._loading)
    first, second, third = review.shown
    review.setFocus()
    QTest.keyClick(review, Qt.Key.Key_J)
    assert review.current is second                           # on to the next
    QTest.keyClick(review, Qt.Key.Key_L)
    assert review.current is third
    QTest.keyClick(review, Qt.Key.Key_K)
    assert review.note() == (True, "Nothing left to look at")

    window.go("results")
    until(lambda: not window.results_page._loading)
    assert numbers["insects"][0].text() == "1" and numbers["insects"][2].text() == "and 1 unsure"
    assert numbers["unsure"][0].text() == "0"
    from polytrack import tables
    kept = tables.collect(window.project.results)["insects"]
    assert sorted(t["answer"] for t in kept) == ["insect", "not_insect", "unsure"]


def test_results_open_the_clips_and_export(window, project, tmp_path):  # noqa: F811
    window.open_project(project)
    page = window.results_page
    until(lambda: page.found and not page._loading)
    assert sum(len(visits) for _flower, visits in page.flower_rows) == 6      # as drawn in the sample
    page._show_flower(0)
    until(lambda: page.clips.player.view._frame is not None)
    page.clips.close()
    page._show_kind("insect")
    assert page.clips.table.rowCount() == 3
    page.clips.close()
    (tmp_path / "export").mkdir()
    page.export_to(str(tmp_path / "export"))
    assert (tmp_path / "export" / "visits.csv").exists() and "saved" in page.lead.text()


def test_settings_are_saved_on_leaving_and_only_what_changed(window, project):  # noqa: F811
    window.open_project(project)
    before, old = project.read_text(encoding="utf-8"), load_config(project)
    window.go("settings")
    window.go("setup")
    assert project.read_text(encoding="utf-8") == before
    window.go("settings")
    editor = window.settings_page.editor
    binding = next(b for b in editor._bindings if tuple(b["path"]) == ("output", "save"))
    was = binding["control"].isChecked()
    binding["control"].setChecked(not was)
    window.settings_page._undo()
    window.go("setup")
    assert project.read_text(encoding="utf-8") == before
    window.go("settings")
    binding["control"].setChecked(not was)
    window.go("setup")
    new = load_config(project)
    assert new["output"].pop("save") is (not old["output"].pop("save"))
    assert new == old
    assert "max_occlusions" not in project.read_text(encoding="utf-8")        # defaults stay out of the file


def test_no_settings_page_is_ever_blank(window, project):  # noqa: F811
    window.open_project(project)
    window.go("settings")
    editor = window.settings_page.editor
    hints = editor._nothing_shown.values()
    rows = [w for g in editor._groups for w in g["widgets"]]
    before = sum(not w.isHidden() for w in rows)
    assert any(not h.isHidden() for h in hints)               # a project that goes by movement alone
    QTest.mouseClick(editor._advanced_toggle, Qt.MouseButton.LeftButton)
    assert all(h.isHidden() for h in hints)
    assert sum(not w.isHidden() for w in rows) > before + 50


def test_a_file_that_is_no_project_leaves_the_open_one_alone(window, project, tmp_path, monkeypatch):  # noqa: F811
    bad = tmp_path / "bad.yaml"
    bad.write_text("directories: [", encoding="utf-8")
    assert not window.open_project(bad)
    assert window.here == "home" and window.home.message.text()
    window.open_project(project)
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[1])))
    for words in ("directories: [", "polytrack_project: 1\npresets: [nope]", "a: 1", ""):
        bad.write_text(words, encoding="utf-8")
        assert not window.open_project(bad)
    assert len(said) == 4 and window.project.path == project.resolve()


def test_the_insect_names_can_be_edited(window, project, monkeypatch):  # noqa: F811
    window.open_project(project)
    window.go("settings")
    given = iter([("bee, fly", True), ("0, 1", True)])
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: next(given)))
    window.settings_page.editor._edit_tags()
    window.go("setup")
    assert load_config(project)["insect_tracking"]["labels"] == ["bee", "fly"]


def test_activity_is_by_hour_only_when_every_time_is_known():
    at = [{"start_time": f"2026-06-12T{h:02}:15:00", "start_s": 5.0} for h in (9, 11, 11)]
    assert results.time_slots(at) == ("Hour of the day", ["9:00", "10:00", "11:00"], [1, 0, 2])
    what, names, values = results.time_slots([*at, {"start_time": "", "start_s": 50.0}])
    assert what.startswith("Time since") and sum(values) == 4 and len(names) == len(values) <= 24
    assert results.time_slots([]) == ("", [], [])


def test_every_control_has_a_name_for_screen_readers(window, project):  # noqa: F811
    from PySide6.QtWidgets import QAbstractButton, QAbstractSlider, QComboBox, QLineEdit, QScrollBar, QSpinBox
    window.open_project(project)
    unnamed = []
    for page in (window.home, *window.pages.values()):
        for kind in (QAbstractButton, QAbstractSlider, QComboBox, QLineEdit, QSpinBox):
            for w in page.findChildren(kind):
                inside = isinstance(w.parent(), (QSpinBox, QComboBox)) or w.objectName().startswith("qt_")
                if isinstance(w, QScrollBar) or inside or w.focusPolicy() == Qt.FocusPolicy.NoFocus:
                    continue
                if not (w.accessibleName() or (isinstance(w, QAbstractButton) and w.text())):
                    unnamed.append((type(page).__name__, type(w).__name__, type(w.parent()).__name__))
    assert not unnamed


def _edit(path, change):
    config = load_config(path)
    change(config)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def test_settings_keep_what_they_cannot_show(window, project):  # noqa: F811
    """One number for two kinds, more decimals, and missing keys, after another project was open."""
    window.open_project(project)
    window.go("settings")
    window.go_home()

    def change(config):
        insects = config["insect_tracking"]
        insects["detectors"] = ["fgbg_detection", "dl_detection"]
        insects["detector_properties"]["dl_detection"]["detection_confidence"] = [0.41234, 0.2]
        for key in ("max_occlusions", "min_track_length", "cost_threshold"):
            insects.pop(key, None)
        config["output"].pop("log_level", None)
        config.pop("polytrack_project", None)
    other = project.with_name("complete.yaml")
    other.write_text(project.read_text(encoding="utf-8"), encoding="utf-8")
    _edit(other, change)
    before = other.read_text(encoding="utf-8")
    assert window.open_project(other)
    window.go("settings")
    editor = window.settings_page.editor
    window.go("run")
    assert other.read_text(encoding="utf-8") == before
    window.go("settings")
    binding = next(b for b in editor._bindings if tuple(b["path"]) == ("insect_tracking", "max_occlusions"))
    binding["control"].set_value(77)
    assert editor.current_config()["insect_tracking"]["max_occlusions"] == 77
    binding["control"].set_value(binding["populated_value"])
    window.go("run")
    assert other.read_text(encoding="utf-8") == before                          # changed, and changed back


def test_setup_shows_and_keeps_what_settings_changed(window, project, tmp_path):  # noqa: F811
    window.open_project(project)
    make_clip(tmp_path / "v2" / "a.mp4")
    config = load_config(project)
    config["directories"]["source"] = str(tmp_path / "v2")
    assert window.save_project(config)
    window.go("setup")
    assert window.setup_page.videos == str(tmp_path / "v2")
    window.go("run")
    assert window.project.source == str(tmp_path / "v2")
    window.go("setup")
    make_clip(tmp_path / "v3" / "a.mp4")
    window.setup_page.set_videos(str(tmp_path / "v3"))
    window.go("run")                                            # before the videos have been looked at
    assert Project(project).source == str(tmp_path / "v3")


def test_flower_visits_off_and_on_again(window, project):  # noqa: F811
    window.open_project(project)
    window.go("setup")
    for button, wanted in ((window.setup_page.flowers_no, False), (window.setup_page.flowers_yes, True)):
        button.setChecked(True)
        window.go("run")
        assert load_config(project)["flower_tracking"]["track"] is wanted
        window.go_home()
        window.open_project(project)
        window.go("setup")


def test_an_unfinished_or_unsaved_change_is_not_dropped_silently(window, project, monkeypatch):  # noqa: F811
    window.open_project(project)
    window.go("setup")
    asked, reply = [], [QMessageBox.StandardButton.Cancel]
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[2]) or reply[0]))
    window.setup_page.by_kind.setChecked(True)                  # and no recognition file
    assert not window.go("run") and window.here == "setup" and "recognition file" in asked[0]
    reply[0] = QMessageBox.StandardButton.Discard
    assert window.go("run")
    window.go("setup")
    assert window.setup_page.by_movement.isChecked()            # what is saved, not what was given up

    def refuse(_config):
        raise OSError("read-only")
    monkeypatch.setattr(window.project, "save", refuse)
    window.setup_page.flowers_no.setChecked(True)
    assert window.go("run") and "cannot be written" in asked[-1]


def test_a_new_kind_gets_the_value_all_kinds_share():
    from polytrack.app.project_file import set_insects
    dl = {"model": "m.pt", "detection_confidence": [0.4], "detection_confidence_floor": [0.1, 0.02]}
    config = {"insect_tracking": {"classes": [1, 0], "labels": ["b", "a"], "detectors": ["dl_detection"],
                                  "detector_properties": {"dl_detection": dl}}}
    set_insects(config, "m.pt", ["a", "b", "c"], [0, 1, 2])
    assert dl["detection_confidence"] == [0.4] * 3 and dl["detection_confidence_floor"] == [0.02, 0.1, 0.05]


def test_the_tools_window_belongs_to_one_project(window, project, tmp_path):  # noqa: F811
    window.open_project(project)
    window.open_review_tools()
    assert window._review_tools is not None
    window.go_home()
    assert window._review_tools is None


def test_check_starts_again_when_settings_change_meanwhile(window, project):  # noqa: F811
    window.open_project(project)
    window.go("check")
    check = window.check_page
    until(lambda: check.run.running)
    window.go("setup")
    config = load_config(project)
    config["insect_tracking"]["max_occlusions"] = 17
    window.save_project(config)
    window.go("check")
    until(lambda: not check.run.running and check.count is not None)
    assert check._shown_for["insect_tracking"]["max_occlusions"] == 17 and check.good_button.isEnabled()
    check._ignore()
    QTest.keyClick(check.player.view, Qt.Key.Key_Escape)
    assert check.ignore_button.text() == "Ignore an area"


def test_enter_and_space_press_buttons_and_a_held_key_answers_once(window, project):  # noqa: F811
    window.open_project(project)
    window.go("review")
    review = window.review_page
    until(lambda: not review._loading and review.shown)
    assert not any(s.autoRepeat() for s in review.findChildren(QShortcut) if s.key().toString() in "JKL")
    first = review.current
    QTest.keyClick(review.list, Qt.Key.Key_J)
    review._back()
    assert review.current.path == first.path
    playing = review.player.view.playing
    QTest.keyClick(review.list, Qt.Key.Key_Space)
    assert review.player.view.playing is not playing
    QTest.keyClick(window.steps["results"], Qt.Key.Key_Return)
    assert window.here == "results"
    window.go("review")
    see = next(b for b in review.findChildren(QPushButton) if b.text() == "See results")
    QTest.keyClick(see, Qt.Key.Key_Space)
    assert window.here == "results"


def test_nothing_is_ticked_before_every_video_is_done(window, project):  # noqa: F811
    source = Path(load_config(project)["directories"]["source"])
    make_clip(source / "second.mp4")
    window.open_project(project)
    until(lambda: window.results_page.found and window.run_page.videos and not window.run_page._looking)
    window.update_steps()
    assert not any(window.steps[k].done for k in ("run", "review", "results"))


def test_results_in_every_sub_folder_need_an_output_folder(window, tmp_path):  # noqa: F811
    make_clip(tmp_path / "v" / "n1" / "a.mp4")
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"polytrack_project": 1, "directories": {"source": str(tmp_path / "v"), "output": ""},
                                    "insect_tracking": {"detectors": ["fgbg_detection"]}}), encoding="utf-8")
    window.open_project(path)
    window.go("run")
    window.run_page.start()
    assert not window.busy and "Setup" in window.run_page.lead.text()


def test_a_click_on_an_answer_leaves_space_for_the_clip(window, project):  # noqa: F811
    window.open_project(project)
    window.go("review")
    review = window.review_page
    until(lambda: not review._loading and review.shown)
    QTest.mouseClick(review.buttons["insect"], Qt.MouseButton.LeftButton)
    assert window.focusWidget() is review.list
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Space)
    assert sum(bool(i.answer) for i in review.insects) == 1


def test_lists_of_numbers_are_saved_whole(window, project):  # noqa: F811
    window.open_project(project)
    window.go("settings")
    editor = window.settings_page.editor
    config = load_config(project)
    config["insect_tracking"].setdefault("spatial_filtering", {}).pop("include_zone_coord", None)
    config["output"].pop("resolution", None)
    dl = config["insect_tracking"].setdefault("detector_properties", {}).setdefault("dl_detection", {})
    dl["image_size"] = 640
    editor.set_config(config)
    assert editor.current_config() == config
    lists = {tuple(b["path"][:-1]) for b in editor._bindings if b["kind"] == "num_index"}
    assert len(lists) >= 3
    for path in lists:
        parts = [b for b in editor._bindings if b["kind"] == "num_index" and tuple(b["path"][:-1]) == path]
        last, was = parts[-1]["control"], parts[-1]["control"].value()
        last.set_value(was + 64)
        value = editor.current_config()
        for key in path:
            value = value[key]
        assert value == [b["control"].value() for b in parts] and None not in value
        last.set_value(was)
        assert editor.current_config() == config
    size = [b["control"].value() for b in editor._bindings if tuple(b["path"][:-1])[-2:] == ("dl_detection", "image_size")]
    assert size == [640, 640]


def test_other_videos_take_the_ticks_away(window, project, tmp_path):  # noqa: F811
    window.open_project(project)
    until(lambda: window.steps["run"].done and window.results_page.found)
    make_clip(tmp_path / "new" / "a.mp4")
    window.go("setup")
    window.setup_page.set_videos(str(tmp_path / "new"))
    window.go("check")
    until(lambda: not window.run_page._looking)
    assert window.run_page.note() == (False, "0 of 1 done")
    assert not any(window.steps[k].done for k in ("check", "run", "review", "results"))
