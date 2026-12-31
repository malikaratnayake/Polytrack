"""Driving the app's window in tests, without a screen."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from polytrack import uikit  # noqa: E402


def until(condition, seconds=90):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


def wait(seconds):
    end = time.monotonic() + seconds
    until(lambda: time.monotonic() > end)


@pytest.fixture
def window(monkeypatch):
    """The app's window. A message box fails the test unless the test expects it."""
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(uikit, "THEME", uikit.THEME or uikit.ThemeManager(app))

    def unexpected(*a, **k):
        raise AssertionError(f"unexpected message: {a[1:]}")
    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(unexpected))
    from polytrack.app.parts import remembered
    from polytrack.app.window import Window
    remembered().clear()
    w = Window()
    w.show()
    yield w
    w.check_page.close_down()
    w.run_page.run.end_now()
    until(lambda: not w.run_page.busy and not w.check_page.run.running, 20)
    w.hide()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
