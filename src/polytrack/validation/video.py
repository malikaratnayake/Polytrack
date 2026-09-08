"""
video.py
========
Cropped video playback with a track's path drawn on top, for the
Validation queue. Ported from Polytrack_Annotator's app_v3.py
VideoOverlayWidget, restyled onto the Polytrack UI's PAL/ThemeManager
system (see uikit.py) and re-architected to decode off the Qt event loop.

The original widget called cv2's cap.read()/cap.set(CAP_PROP_POS_FRAMES)
synchronously inside a QTimer tick on the GUI thread. Standalone that's
merely janky; embedded next to Processing's live preview and console it
would stutter both. A labelled track is a few seconds of cropped video -
small enough to decode once and hold in memory (_PrefetchWorker) - so
playback becomes "index into an already-decoded list" instead of
"decode a frame every tick", which also makes seeking/looping instant
instead of a fresh cap.set() each time.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

from polytrack.uikit import PAL, rgba, register_style, track_theme
from polytrack.validation.tracks import compute_crop_rect

# ~100MB worst case at a 200x200x3 crop; a labelled track is a handful of
# seconds, so this is generous headroom, not a real limit in practice.
# Longer ranges decode only their first MAX_PREFETCH_FRAMES frames rather
# than growing memory unboundedly.
MAX_PREFETCH_FRAMES = 900


class _PrefetchSignals(QObject):
    ready = Signal(int, object)  # token, list[np.ndarray] | None


class _PrefetchWorker(QRunnable):
    """Decodes [start_frame, end_frame] of video_path, cropped to `crop`,
    into a list of BGR ndarrays, once, off the GUI thread."""

    def __init__(self, token: int, video_path: Path, start_frame: int, end_frame: int,
                 crop: tuple[int, int, int, int]):
        super().__init__()
        self.token = token
        self.video_path = video_path
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.crop = crop
        self.signals = _PrefetchSignals()

    def run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            self.signals.ready.emit(self.token, None)
            return
        x0, y0, x1, y1 = self.crop
        frames: list[np.ndarray] = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.start_frame))
        count = min(self.end_frame - self.start_frame + 1, MAX_PREFETCH_FRAMES)
        for _ in range(max(0, count)):
            ok, frame = cap.read()
            if not ok:
                break
            # .copy() detaches the crop from cv2's internal frame buffer,
            # which the next read() call may reuse/overwrite in place -
            # keeping a view into it would corrupt already-decoded frames.
            frames.append(frame[y0:y1, x0:x1].copy())
        cap.release()
        self.signals.ready.emit(self.token, frames)


class VideoOverlayWidget(QLabel):
    """Cropped playback of one track's source video with its path drawn
    on top. open() kicks off a background prefetch; the widget shows a
    blank frame until it completes (loadFinished(False) if the video
    can't be opened at all)."""

    frameChanged = Signal(int)
    finished = Signal()
    loadStarted = Signal()
    loadFinished = Signal(bool)
    rangeChanged = Signal(int, int)  # start_frame, end_frame - for a seek bar

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        register_style(self, lambda w: w.setStyleSheet(
            f"background:{rgba(PAL['glass'])}; border:1px solid {PAL['border'].name()}; border-radius:12px;"))
        track_theme(self)

        self._pool = QThreadPool.globalInstance()
        self._token = 0
        # Every in-flight worker, not just the latest: a worker superseded
        # by a newer open() (see _on_prefetch_ready's stale check) keeps
        # running on its own thread until it finishes - dropping its
        # Python reference the moment it's superseded (rather than when it
        # actually completes) let the GC collect it, and with it the child
        # _PrefetchSignals QObject, while run() was still mid-emit on the
        # worker thread ("Signal source has been deleted").
        self._active_workers: set["_PrefetchWorker"] = set()
        self._frames: list[np.ndarray] = []
        self._crop = (0, 0, 0, 0)
        self._start_frame = 0
        self._range = (0, 0)
        self._fps = 30.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self.playing = False
        self.frame_idx = 0
        self._pts_indexed = pd.DataFrame(columns=["x", "y"])

        self.show_outline = False
        self.show_video = True
        self.show_spotlight = False
        self.spotlight_radius = 60
        self.speed_factor = 1.0
        self.loop_enabled = True
        # cv2 draws BGR; default matches the brand yellow via
        # set_outline_color_from_qcolor(PAL["yellow"]), set by the caller
        # (screen.py) after construction so it stays theme-correct.
        self._outline_color_bgr = (21, 204, 250)

    def set_outline_color_from_qcolor(self, qcolor) -> None:
        self._outline_color_bgr = (qcolor.blue(), qcolor.green(), qcolor.red())
        self._render_current()

    def open(self, video_path: Path, pts_df: pd.DataFrame) -> None:
        """Kick off an async prefetch of this track's frame range. Safe to
        call again before a previous prefetch completes - the result is
        matched against self._token, so a stale prefetch is dropped when
        it lands (see _on_prefetch_ready)."""
        self._token += 1
        token = self._token
        self.playing = False
        self._timer.stop()
        self._frames = []
        self.setPixmap(QPixmap())

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.loadFinished.emit(False)
            return
        width_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height_src = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        self._fps = fps if fps and fps > 0 else 30.0

        if pts_df is None or pts_df.empty:
            self._pts_indexed = pd.DataFrame(columns=["x", "y"])
            start_f, end_f = 0, max(0, nframes - 1)
        else:
            self._pts_indexed = pts_df.copy().set_index("nframe")[["x", "y"]]
            start_f = int(max(0, int(self._pts_indexed.index.min())))
            end_f = int(min(int(self._pts_indexed.index.max()), max(0, nframes - 1)))

        self._start_frame = start_f
        self.frame_idx = start_f
        self._range = (start_f, end_f)
        self.rangeChanged.emit(start_f, end_f)
        self._crop = compute_crop_rect(
            width_src, height_src,
            self._pts_indexed.reset_index() if not self._pts_indexed.empty else None,
            pad=80,
        )

        self.loadStarted.emit()
        worker = _PrefetchWorker(token, video_path, start_f, end_f, self._crop)
        worker.signals.ready.connect(self._on_prefetch_ready)
        # Kept alive (see _active_workers' comment above) until this exact
        # worker's own _on_prefetch_ready fires, even if a newer open()
        # supersedes it first - it keeps decoding regardless, and needs
        # its Python wrapper (and child _PrefetchSignals QObject) to
        # survive until it actually finishes and emits.
        self._active_workers.add(worker)
        self._pool.start(worker)

    def _on_prefetch_ready(self, token: int, frames) -> None:
        self._active_workers = {w for w in self._active_workers if w.token != token}
        if token != self._token:
            return  # stale - a newer open()/track change superseded this
        if frames is None:
            self.loadFinished.emit(False)
            return
        self._frames = frames
        self.loadFinished.emit(True)
        self._render_current()
        self.frameChanged.emit(self.frame_idx)

    # ---- playback ----

    def _on_tick(self):
        if not self.playing:
            return
        self.frame_idx += 1
        if self.frame_idx > self._range[1] or (self.frame_idx - self._start_frame) >= len(self._frames):
            self.finished.emit()
            if self.loop_enabled:
                self.replay()
            else:
                self.playing = False
                self._timer.stop()
            return
        self._render_current()
        self.frameChanged.emit(self.frame_idx)

    def replay(self):
        if not self._frames:
            return
        self.frame_idx = self._range[0]
        self._render_current()
        self.frameChanged.emit(self.frame_idx)
        self.play()

    def set_frame(self, idx: int):
        if not self._frames:
            return
        self.frame_idx = max(self._range[0], min(idx, self._range[1]))
        self._render_current()
        self.frameChanged.emit(self.frame_idx)

    def set_speed(self, factor: float):
        self.speed_factor = factor if factor > 0 else 1.0
        if self.playing:
            self._timer.stop()
            self._timer.start(self._interval_ms())

    def _interval_ms(self) -> int:
        eff_fps = self._fps * self.speed_factor
        return int(1000.0 / eff_fps) if eff_fps > 0 else 33

    def set_show_outline(self, show: bool):
        self.show_outline = bool(show); self._render_current()

    def set_show_video(self, show: bool):
        self.show_video = bool(show); self._render_current()

    def set_show_spotlight(self, show: bool):
        self.show_spotlight = bool(show); self._render_current()

    def set_spotlight_radius(self, radius: int):
        self.spotlight_radius = max(5, int(radius)); self._render_current()

    def set_loop_enabled(self, enabled: bool):
        self.loop_enabled = bool(enabled)

    def play(self):
        if not self._frames:
            return
        self.playing = True
        self._timer.start(self._interval_ms())

    def pause(self):
        self.playing = False
        self._timer.stop()

    def toggle(self):
        self.pause() if self.playing else self.play()

    # ---- drawing (GUI thread - cheap once frames are prefetched) ----

    def _prepare_points(self, df: pd.DataFrame, cw: int, ch: int):
        if df is None or df.empty:
            return None
        x0, y0, _, _ = self._crop
        a = df[["x", "y"]].to_numpy().astype(np.int32)
        a[:, 0] -= x0
        a[:, 1] -= y0
        a[:, 0] = np.clip(a[:, 0], 0, cw - 1)
        a[:, 1] = np.clip(a[:, 1], 0, ch - 1)
        return a

    def _draw_dashed_polyline(self, img, pts, color, thickness=1, dash_len=6, gap_len=6):
        if pts is None or len(pts) < 2:
            return
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= 0:
                continue
            vx, vy = dx / dist, dy / dist
            pos = 0.0
            while pos < dist:
                end = min(pos + dash_len, dist)
                x1, y1 = int(round(p0[0] + vx * pos)), int(round(p0[1] + vy * pos))
                x2, y2 = int(round(p0[0] + vx * end)), int(round(p0[1] + vy * end))
                cv2.line(img, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
                pos += dash_len + gap_len

    def _render_current(self):
        if not self._frames:
            return
        offset = self.frame_idx - self._start_frame
        if offset < 0 or offset >= len(self._frames):
            return
        x0, y0, x1, y1 = self._crop
        cw, ch = (x1 - x0), (y1 - y0)

        if self.show_video or self.show_spotlight:
            view = self._frames[offset].copy()
        else:
            view = np.zeros((ch, cw, 3), dtype=np.uint8)

        sub = pd.DataFrame(columns=["x", "y"])
        if not self._pts_indexed.empty:
            sub = self._pts_indexed.loc[self._pts_indexed.index <= int(self.frame_idx)]
            if self.show_spotlight:
                if not sub.empty:
                    a_spot = self._prepare_points(sub.tail(1), cw, ch)
                    if a_spot is not None and len(a_spot) > 0:
                        cx, cy = int(a_spot[-1, 0]), int(a_spot[-1, 1])
                        mask = np.zeros((ch, cw), dtype=np.uint8)
                        cv2.circle(mask, (cx, cy), int(self.spotlight_radius), 255, -1, lineType=cv2.LINE_AA)
                        view = cv2.bitwise_and(view, view, mask=mask)
                    else:
                        view = np.zeros((ch, cw, 3), dtype=np.uint8)
                else:
                    view = np.zeros((ch, cw, 3), dtype=np.uint8)

            if self.show_outline:
                full = self._prepare_points(self._pts_indexed, cw, ch)
                if full is not None:
                    self._draw_dashed_polyline(view, full, color=self._outline_color_bgr, thickness=2)
                    for p in full:
                        cv2.drawMarker(view, (int(p[0]), int(p[1])), color=self._outline_color_bgr,
                                        markerType=cv2.MARKER_TILTED_CROSS, markerSize=6, thickness=1,
                                        line_type=cv2.LINE_AA)

            if not sub.empty:
                a = self._prepare_points(sub, cw, ch)
                if a is not None and len(a) > 0:
                    cv2.polylines(view, [a], isClosed=False, color=(0, 0, 255), thickness=2)
                    cv2.circle(view, (int(a[-1, 0]), int(a[-1, 1])), 4, (0, 0, 255), -1)

        rgb = np.ascontiguousarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        h_img, w_img, ch_img = rgb.shape
        # .copy() detaches the QImage from `rgb`'s buffer - rgb is a local
        # that goes out of scope on return, and QImage does not copy the
        # buffer it's constructed from by default (tearing/segfault trap).
        qimg = QImage(rgb.data, w_img, h_img, ch_img * w_img, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.width(), self.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pix)
