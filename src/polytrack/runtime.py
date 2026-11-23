"""
runtime.py
==========
Process-level performance settings.

Ultralytics runs ``cv2.setNumThreads(0)`` when it is imported
(ultralytics/utils/__init__.py), so once a YOLO detector is loaded every
OpenCV call in the process (background subtraction, dilation, box filters,
resizes) runs on one core. On 1080p footage MOG2 alone takes 27 ms per frame
on one thread and 4.5 ms on four, with identical output. ``restore_opencv_threads``
gives OpenCV its threads back after the detectors are built.

How many: ``POLYTRACK_OPENCV_THREADS`` if set (``0`` leaves OpenCV alone),
otherwise the CPUs this job was given (``SLURM_CPUS_PER_TASK``, else the
process's CPU affinity, else the machine's CPU count) divided by the number of
videos processed side by side (``POLYTRACK_WORKERS``, set by ``--num-workers``
or by a batch script running several processes on one allocation), capped at
``MAX_AUTO_THREADS`` because the speed-up flattens beyond four threads.
"""

from __future__ import annotations

import logging
import os

LOGGER = logging.getLogger()

ENV_THREADS = "POLYTRACK_OPENCV_THREADS"
ENV_WORKERS = "POLYTRACK_WORKERS"
MAX_AUTO_THREADS = 4


def _positive_int(value) -> int | None:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def available_cpus(environ=None) -> int:
    """CPUs this process may use: the SLURM allocation if there is one, else
    the scheduler affinity mask (not available on macOS), else the machine."""
    environ = os.environ if environ is None else environ
    allocated = _positive_int(environ.get("SLURM_CPUS_PER_TASK"))
    if allocated:
        return allocated
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def thread_budget(environ=None, cpus: int | None = None) -> int | None:
    """Threads OpenCV should use in this process, or None to leave it alone
    (``POLYTRACK_OPENCV_THREADS=0``)."""
    environ = os.environ if environ is None else environ
    explicit = environ.get(ENV_THREADS)
    if explicit is not None and str(explicit).strip() != "":
        n = _positive_int(explicit)
        if n:
            return n
        if str(explicit).strip() == "0":
            return None
        LOGGER.warning(f"{ENV_THREADS}={explicit!r} is not a number; using the automatic setting.")
    workers = _positive_int(environ.get(ENV_WORKERS)) or 1
    cpus = available_cpus(environ) if cpus is None else cpus
    return max(1, min(MAX_AUTO_THREADS, cpus // workers))


def restore_opencv_threads() -> int | None:
    """Set OpenCV's thread count (see the module docstring). Call after the
    detectors are constructed: importing Ultralytics resets it to 0. Returns
    the count set, or None if left alone."""
    import cv2

    n = thread_budget()
    if n is None:
        LOGGER.info(f"OpenCV threads left at {cv2.getNumThreads()} ({ENV_THREADS}=0)")
        return None
    cv2.setNumThreads(n)
    LOGGER.info(f"OpenCV threads set to {n}")
    return n
