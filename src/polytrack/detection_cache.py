"""
detection_cache.py
==================
Record per-frame detector output once, replay it many times (report item 9,
tuning-plan item 3).

Detection (FGBG blobs and the DL model) is the slow part of a run; tracking,
association and recording are cheap. Recording the detector output once lets
a parameter sweep re-run only the cheap part, in seconds instead of hours.

Enable from the command line (set per run, inherited by worker processes):

    python -m polytrack.main --config cfg.yaml --record-detections cache_dir
    python -m polytrack.main --config cfg.yaml --replay-detections cache_dir

One file per video: <cache_dir>/<video stem>.detcache.npz.

Record mode runs the DL detector on every frame, so the cache is dense and a
replay never meets a frame the live run skipped. That makes the recording run
slower than a normal one. Replay returns an empty detection for any frame or
kind that is missing and counts the misses (stats["cache_misses"]).

What replay can and cannot vary: anything downstream of detection (gates,
association, persistence, verification rules, recorder settings) is free to
change. Settings that change what a detector sees (downscale, blob area
limits, MOG2 sensitivity, DL confidence or image size) are baked into the
cache and need a fresh recording.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ENV_RECORD = "POLYTRACK_RECORD_DETECTIONS"
ENV_REPLAY = "POLYTRACK_REPLAY_DETECTIONS"
KINDS = ("fgbg", "dl", "low", "scale")


class DetectionCache:
    def __init__(self, path: Path, mode: str) -> None:
        if mode not in ("record", "replay"):
            raise ValueError(f"mode must be 'record' or 'replay', got {mode!r}")
        self.path = Path(path)
        self.mode = mode
        self._store: dict[str, np.ndarray] = {}
        self.misses = 0
        if mode == "replay":
            if not self.path.exists():
                raise FileNotFoundError(f"No detection cache at {self.path} - record one first with --record-detections")
            with np.load(self.path) as data:
                self._store = {k: data[k] for k in data.files}

    @property
    def recording(self) -> bool:
        return self.mode == "record"

    @property
    def replaying(self) -> bool:
        return self.mode == "replay"

    @staticmethod
    def _key(kind: str, frame: int) -> str:
        return f"{kind}_{int(frame)}"

    def put(self, frame: int, kind: str, array) -> None:
        self._store[self._key(kind, frame)] = np.asarray(array, dtype=float)

    def has(self, frame: int, kind: str) -> bool:
        return self._key(kind, frame) in self._store

    def get(self, frame: int, kind: str, empty_columns: int = 7) -> np.ndarray:
        key = self._key(kind, frame)
        if key in self._store:
            return self._store[key]
        self.misses += 1
        return np.zeros((0, empty_columns))

    def save(self) -> None:
        if not self.recording:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # np.savez_compressed appends .npz if the name lacks it; ours has it.
        np.savez_compressed(self.path, **self._store)

    @classmethod
    def from_env(cls, video_source) -> "DetectionCache | None":
        """None unless a cache directory was requested for this run."""
        if not isinstance(video_source, str) or not video_source:
            return None
        for env, mode in ((ENV_RECORD, "record"), (ENV_REPLAY, "replay")):
            directory = os.environ.get(env)
            if directory:
                return cls(Path(directory) / f"{Path(video_source).stem}.detcache.npz", mode)
        return None
