"""--skip-existing finishes unfinished videos; SIGTERM stops a run cleanly."""
import os
import signal
import threading

import pytest

from polytrack import main as pt_main
from polytrack import run_control
from polytrack.run_summary import INTERRUPTED_FILENAME, SUMMARY_FILENAME


def _folder(tmp_path, name="clip", summary=False, plot=False, marker=False):
    d = tmp_path / name
    d.mkdir()
    (d / f"{name}_bee_1.csv").write_text("nframe,x,y\n1,1,1\n", encoding="utf-8")
    if summary:
        (d / SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
    if plot:
        (d / f"{name}-track_plot.jpg").write_bytes(b"x")
    if marker:
        (d / INTERRUPTED_FILENAME).write_text("x", encoding="utf-8")
    return d


def test_a_missing_folder_is_created(tmp_path):
    d = tmp_path / "clip"
    assert pt_main._prepare_output_directory(d, "clip", False, True) is True
    assert d.is_dir()


def test_skip_existing_skips_a_finished_folder_and_keeps_it(tmp_path):
    d = _folder(tmp_path, summary=True)
    assert pt_main._prepare_output_directory(d, "clip", False, True) is False
    assert (d / "clip_bee_1.csv").exists()


def test_skip_existing_redoes_a_partial_folder(tmp_path):
    d = _folder(tmp_path)                                    # killed by the time limit: no summary
    assert pt_main._prepare_output_directory(d, "clip", False, True) is True
    assert d.is_dir() and list(d.iterdir()) == []            # wiped, ready to be written again


def test_skip_existing_redoes_an_interrupted_folder_even_with_a_summary(tmp_path):
    d = _folder(tmp_path, summary=True, plot=True, marker=True)
    assert pt_main._prepare_output_directory(d, "clip", False, True) is True
    assert list(d.iterdir()) == []


def test_skip_existing_keeps_an_older_batch_that_has_no_summary_but_has_its_plot(tmp_path):
    d = _folder(tmp_path, plot=True)
    assert pt_main._prepare_output_directory(d, "clip", False, True) is False
    assert (d / "clip_bee_1.csv").exists()


def test_override_output_still_wipes(tmp_path):
    d = _folder(tmp_path, summary=True)
    assert pt_main._prepare_output_directory(d, "clip", True, False) is True
    assert list(d.iterdir()) == []


def test_without_flags_the_user_is_asked(tmp_path, monkeypatch):
    d = _folder(tmp_path, summary=True)
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert pt_main._prepare_output_directory(d, "clip", False, False) is False
    assert (d / SUMMARY_FILENAME).exists()
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    assert pt_main._prepare_output_directory(d, "clip", False, False) is True
    assert list(d.iterdir()) == []


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="POSIX signals")
def test_sigterm_becomes_a_keyboard_interrupt_and_sets_the_flag():
    previous = signal.getsignal(signal.SIGTERM)
    run_control.terminated = False
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        run_control.install_signal_handlers()
        assert signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, None)
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(1000):                            # the handler runs between bytecodes
                pass
        assert run_control.terminated is True
    finally:
        run_control.terminated = False
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="POSIX signals")
def test_an_existing_handler_is_not_replaced():
    previous = signal.getsignal(signal.SIGTERM)
    marker = lambda *_: None  # noqa: E731
    try:
        signal.signal(signal.SIGTERM, marker)
        run_control.install_signal_handlers()
        assert signal.getsignal(signal.SIGTERM) is marker
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_installing_off_the_main_thread_does_nothing():
    previous = signal.getsignal(signal.SIGTERM)
    errors = []

    def go():
        try:
            run_control.install_signal_handlers()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=go)
    t.start()
    t.join()
    assert errors == [] and signal.getsignal(signal.SIGTERM) is previous
