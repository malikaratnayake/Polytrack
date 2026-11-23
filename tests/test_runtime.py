import cv2
import pytest

from polytrack import runtime


def test_threads_follow_the_slurm_allocation_up_to_the_cap():
    assert runtime.thread_budget({"SLURM_CPUS_PER_TASK": "8"}) == runtime.MAX_AUTO_THREADS
    assert runtime.thread_budget({"SLURM_CPUS_PER_TASK": "2"}) == 2


def test_threads_are_shared_between_side_by_side_workers():
    env = {"SLURM_CPUS_PER_TASK": "8", "POLYTRACK_WORKERS": "4"}
    assert runtime.thread_budget(env) == 2
    assert runtime.thread_budget({"SLURM_CPUS_PER_TASK": "4", "POLYTRACK_WORKERS": "8"}) == 1   # never below one


def test_explicit_setting_wins_and_zero_leaves_opencv_alone():
    assert runtime.thread_budget({"POLYTRACK_OPENCV_THREADS": "6", "SLURM_CPUS_PER_TASK": "2"}) == 6
    assert runtime.thread_budget({"POLYTRACK_OPENCV_THREADS": "0"}) is None


def test_a_bad_value_falls_back_to_the_automatic_setting():
    assert runtime.thread_budget({"POLYTRACK_OPENCV_THREADS": "lots", "SLURM_CPUS_PER_TASK": "3"}) == 3


def test_without_slurm_the_machine_is_used():
    assert 1 <= runtime.thread_budget({}) <= runtime.MAX_AUTO_THREADS


def test_restore_sets_the_opencv_thread_count(monkeypatch):
    # Not read back with cv2.getNumThreads(): some OpenCV builds (macOS) report
    # their own pool size whatever was requested.
    calls = []
    monkeypatch.setattr(cv2, "setNumThreads", calls.append)
    monkeypatch.setenv("POLYTRACK_OPENCV_THREADS", "3")
    assert runtime.restore_opencv_threads() == 3
    assert calls == [3]
    monkeypatch.setenv("POLYTRACK_OPENCV_THREADS", "0")
    assert runtime.restore_opencv_threads() is None
    assert calls == [3]                                  # left alone
