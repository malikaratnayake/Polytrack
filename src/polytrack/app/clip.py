"""Plays a stretch of video with tracks drawn on it. Used by Check, Review and Results."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QSlider, QVBoxLayout, QWidget

from polytrack.app.parts import button, clock, row, text
from polytrack.uikit import _ui

CONFIRMED, UNSURE = QColor("#ffd34d"), QColor("#9fe0ff")


@dataclass
class Track:
    name: str
    frames: np.ndarray                     # frame numbers, from 1, ascending
    points: np.ndarray                     # x, y in video pixels
    colour: QColor = field(default_factory=lambda: CONFIRMED)

    @classmethod
    def read(cls, path, name: str, confirmed: bool = True) -> "Track":
        from polytrack.validation.tracks import load_track_csv, track_points_by_frame
        df = track_points_by_frame(load_track_csv(path))
        return cls(name, df["nframe"].to_numpy(dtype=int), df[["x", "y"]].to_numpy(dtype=float),
                   CONFIRMED if confirmed else UNSURE)

    def area(self, width: int, height: int, margin: int = 110) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) around the whole track, at least a quarter of the picture wide."""
        (x0, y0), (x1, y1) = self.points.min(axis=0), self.points.max(axis=0)
        w = min(width, max(x1 - x0 + 2 * margin, width / 4))
        h = min(height, max(y1 - y0 + 2 * margin, height / 4))
        left = int(min(max(0, (x0 + x1 - w) / 2), width - w))
        top = int(min(max(0, (y0 + y1 - h) / 2), height - h))
        return left, top, int(left + w), int(top + h)


class ClipView(QWidget):
    moved = Signal(int)                    # the frame that is shown
    playing_changed = Signal(bool)
    area_drawn = Signal(list)              # [left, top, right, bottom] in video pixels

    drawing_cancelled = Signal()

    TRAIL = 75                             # frames of the path that stay visible

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Video")
        self._cap = None
        self._words = ""
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self.speed = 1.0
        self.zone: list[int] | None = None
        self.drawing = False
        self._drag: tuple[QPointF, QPointF] | None = None
        self._reset()

    def _reset(self):
        if self._cap is not None:
            self._cap.release()
        self._cap, self._frame, self._image = None, None, None
        self.tracks: list[Track] = []
        self.first = self.last = self.frame = 0
        self._next = 0
        self.fps = 25.0
        self.size_ = (16, 9)
        self.crop = (0, 0, 16, 9)

    # ---- opening
    def show_words(self, words: str) -> None:
        """No video, only a message."""
        self.pause()
        self._reset()
        self._words = words
        self.update()

    def open(self, video, first: int, last: int, tracks: list[Track], close_up: Track | None = None) -> bool:
        """Show frames `first` to `last` (from 1). With `close_up`, only the part
        of the picture around that track. False if the video cannot be read."""
        import cv2
        self.pause()
        self._reset()
        cap = cv2.VideoCapture(str(video))
        self._cap = cap
        size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not all(size):
            self.show_words("This video cannot be opened.")
            return False
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.size_, self.tracks = size, tracks
        self.crop = close_up.area(*size) if close_up is not None and len(close_up.points) else (0, 0, *size)
        self.first = max(1, int(first))
        self.last = max(self.first, min(int(last), total) if total > 0 else int(last))
        self._next = 1
        if not self.seek(self.first):
            self.show_words("This part of the video cannot be read.")
            return False
        return True

    # ---- moving through it
    def seek(self, n: int) -> bool:
        """Show frame `n`."""
        if self._cap is None:
            return False
        import cv2
        n = max(self.first, min(int(n), self.last))
        if n == self.frame and self._frame is not None:
            return True
        if n < self._next or n > self._next + 40:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
        else:
            for _ in range(n - self._next):
                self._cap.grab()
        ok, picture = self._cap.read()
        self._next = n + 1
        if not ok:
            return False
        self.frame, self._frame, self._image = n, picture, None
        self.update()
        self.moved.emit(n)
        return True

    def play(self) -> None:
        if self._cap is None or self.playing:
            return
        self._from = (time.monotonic(), self.first if self.frame >= self.last else self.frame)
        self._timer.start()
        self.playing_changed.emit(True)

    def pause(self) -> None:
        if self.playing:
            self._timer.stop()
            self.playing_changed.emit(False)

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def set_speed(self, speed: float) -> None:
        self.speed = speed
        if self.playing:
            self._from = (time.monotonic(), self.frame)

    def _tick(self):
        started, frame = self._from
        n = frame + int((time.monotonic() - started) * self.fps * self.speed)
        if n > self.last or (n != self.frame and not self.seek(n)):     # again from the start
            if self.last == self.first or not self.seek(self.first):
                self.pause()
                return
            self._from = (time.monotonic(), self.first)

    # ---- drawing an area
    def start_drawing(self) -> None:
        self.drawing = True
        self.setCursor(Qt.CursorShape.CrossCursor)

    def stop_drawing(self) -> None:
        self.drawing, self._drag = False, None
        self.unsetCursor()
        self.update()

    def mousePressEvent(self, e):  # noqa: N802
        if self.drawing and e.button() == Qt.MouseButton.LeftButton:
            self._drag = (e.position(), e.position())
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag:
            self._drag = (self._drag[0], e.position())
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if not self._drag:
            super().mouseReleaseEvent(e)
            return
        a, b = self._to_video(self._drag[0]), self._to_video(self._drag[1])
        area = [int(min(a.x(), b.x())), int(min(a.y(), b.y())), int(max(a.x(), b.x())), int(max(a.y(), b.y()))]
        self._drag = None
        self.update()
        if area[2] - area[0] >= 8 and area[3] - area[1] >= 8:
            self.stop_drawing()
            self.area_drawn.emit(area)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key.Key_Space:
            self.pause() if self.playing else self.play()
        elif e.key() == Qt.Key.Key_Escape and self.drawing:
            self.stop_drawing()
            self.drawing_cancelled.emit()
        else:
            super().keyPressEvent(e)

    # ---- painting
    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, 360)

    def _target(self) -> QRectF:
        x0, y0, x1, y1 = self.crop
        scale = min(self.width() / (x1 - x0), self.height() / (y1 - y0))
        w, h = (x1 - x0) * scale, (y1 - y0) * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_widget(self, x, y) -> QPointF:
        t = self._target()
        scale = t.width() / (self.crop[2] - self.crop[0])
        return QPointF(t.x() + (x - self.crop[0]) * scale, t.y() + (y - self.crop[1]) * scale)

    def _to_video(self, at: QPointF) -> QPointF:
        t = self._target()
        scale = (self.crop[2] - self.crop[0]) / t.width()
        return QPointF(min(max((at.x() - t.x()) * scale + self.crop[0], 0), self.size_[0]),
                       min(max((at.y() - t.y()) * scale + self.crop[1], 0), self.size_[1]))

    def _picture(self, target: QRectF) -> QImage:
        """The current frame, cut and shrunk once for as long as it is shown."""
        import cv2
        ratio = self.devicePixelRatioF()
        size = max(1, round(target.width() * ratio)), max(1, round(target.height() * ratio))
        if self._image is None or (self._image.width(), self._image.height()) != size:
            x0, y0, x1, y1 = self.crop
            part = self._frame[y0:y1, x0:x1]
            smaller = size[0] < part.shape[1]
            part = cv2.resize(part, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(part, cv2.COLOR_BGR2RGB)
            self._image = QImage(rgb.data, size[0], size[1], 3 * size[0], QImage.Format.Format_RGB888).copy()
        return self._image

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        shown = QRectF(self.rect()) if self._frame is None else self._target()
        clip.addRoundedRect(shown, 10, 10)
        p.setClipPath(clip)
        p.fillRect(shown, QColor("#10160f"))
        if self._frame is None:
            p.setPen(QColor("#dfe7e2"))
            p.setFont(_ui(14))
            p.drawText(self.rect().adjusted(24, 24, -24, -24),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._words)
            return
        target = self._target()
        p.drawImage(target, self._picture(target))
        if self.zone:
            self._paint_zone(p, QRectF(self._to_widget(*self.zone[:2]), self._to_widget(*self.zone[2:])), "Ignored area")
        for track in self.tracks:
            self._paint_track(p, track)
        if self._drag:
            self._paint_zone(p, QRectF(*self._drag).normalized(), "")
        if self.hasFocus():
            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#7db8f0"), 2))
            p.drawRoundedRect(shown.adjusted(1, 1, -1, -1), 10, 10)

    def _paint_zone(self, p: QPainter, area: QRectF, words: str):
        p.setBrush(QColor(23, 32, 27, 150))
        p.setPen(QPen(QColor("white"), 2, Qt.PenStyle.DashLine))
        p.drawRect(area)
        p.setFont(_ui(13, bold=True))
        p.drawText(area, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, words)

    def _paint_track(self, p: QPainter, track: Track):
        until = int(np.searchsorted(track.frames, self.frame, side="right"))
        if not until or self.frame > track.frames[-1] + self.fps:
            return
        since = int(np.searchsorted(track.frames, self.frame - self.TRAIL))
        path = QPainterPath()
        for i, (x, y) in enumerate(track.points[since:until]):
            at = self._to_widget(x, y)
            path.lineTo(at) if i else path.moveTo(at)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in ((QColor(16, 37, 26, 130), 5), (track.colour, 2.5)):
            p.setPen(QPen(colour, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(path)
        if self.frame > track.frames[-1]:
            return
        at = self._to_widget(*track.points[until - 1])
        box = QRectF(at.x() - 21, at.y() - 21, 42, 42)
        p.setPen(QPen(track.colour, 2.5))
        p.drawRoundedRect(box, 6, 6)
        if track.name:
            p.setFont(_ui(12, bold=True))
            width = p.fontMetrics().horizontalAdvance(track.name) + 14
            height = p.fontMetrics().height() + 4
            left = min(max(4.0, box.left()), max(4.0, self.width() - width - 4.0))
            top = box.top() - height - 3 if box.top() > height + 6 else box.bottom() + 3
            tag = QRectF(left, top, width, height)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(track.colour)
            p.drawRoundedRect(tag, 4, 4)
            p.setPen(QColor("#17201b"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, track.name)


class Player(QWidget):
    """A ClipView with Play, a slider and the time."""

    def __init__(self, *extra: QWidget, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.view = ClipView()
        self.play_button = button("Play", self._toggle, small=True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Position in the clip")
        self.time = text("", size=12)
        self.time.setWordWrap(False)
        lay.addWidget(self.view, 1)
        lay.addLayout(row(self.play_button, self.slider, self.time, *extra))
        self.view.moved.connect(self._moved)
        self.view.playing_changed.connect(lambda on: self.play_button.setText("Pause" if on else "Play"))
        self.slider.sliderMoved.connect(self._slide)
        self.slider.actionTriggered.connect(lambda _a: self._slide(self.slider.sliderPosition()))
        self._enable(False)

    def open(self, video, first, last, tracks, close_up=None, play: bool = True) -> bool:
        ok = self.view.open(video, first, last, tracks, close_up)
        self._enable(ok)
        if ok:
            self.slider.setRange(self.view.first, self.view.last)
            self._moved(self.view.frame)
            if play:
                self.view.play()
        return ok

    def show_words(self, words: str) -> None:
        self.view.show_words(words)
        self._enable(False)

    def _enable(self, on: bool):
        self.play_button.setEnabled(on)
        self.slider.setEnabled(on)
        if not on:
            self.time.setText("")

    def _toggle(self):
        self.view.pause() if self.view.playing else self.view.play()

    def _slide(self, n: int):
        self.view.pause()
        self.view.seek(n)

    def _moved(self, n: int):
        self.slider.setValue(n)
        fps = self.view.fps
        self.time.setText(f"{clock((n - 1) / fps)} of {clock((self.view.last - 1) / fps)}")
