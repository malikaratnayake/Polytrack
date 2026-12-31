"""A drawn strawberry bed: the picture on the Home screen, and the sample video."""

from __future__ import annotations

import math
import random
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen

W, H = 960, 540
FLOWERS = [(180, 150, 40), (400, 350, 44), (680, 170, 42), (820, 400, 40), (150, 430, 36)]
_LEAVES = ["#2c5d38", "#37703f", "#254f33", "#447f48", "#2f6640"]


def garden(width: int = W, height: int = H, seed: int = 4) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB888)
    image.fill(QColor("#1f452c"))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    rng = random.Random(seed)
    leaf = QPainterPath()
    leaf.cubicTo(-26, -14, -28, -48, 0, -62)
    leaf.cubicTo(28, -48, 26, -14, 0, 0)
    for i in range(width * height // 7000):
        p.save()
        p.translate(rng.uniform(-20, width + 20), rng.uniform(-20, height + 20))
        p.rotate(rng.uniform(0, 360))
        p.scale(*[rng.uniform(0.7, 1.5)] * 2)
        for _ in range(3):
            p.fillPath(leaf, QColor(_LEAVES[i % 5]))
            p.setPen(QPen(QColor(143, 181, 138, 110), 1.2))
            p.drawLine(0, -4, 0, -54)
            p.setPen(Qt.PenStyle.NoPen)
            p.rotate(120)
        p.restore()
    for x, y, r in FLOWERS:
        p.setBrush(QColor(18, 48, 31, 115))
        p.drawEllipse(QPointF(x + 4, y + 7), r, r * 0.9)
        for k in range(5):
            a = k * 2 * math.pi / 5 - 0.6
            p.setBrush(QColor("#fffdf6" if k % 2 else "#eef0e4"))
            p.drawEllipse(QPointF(x + r * 0.55 * math.cos(a), y + r * 0.55 * math.sin(a)), r * 0.48, r * 0.44)
        p.setBrush(QColor("#e9b92e"))
        p.drawEllipse(QPointF(x, y), r * 0.3, r * 0.3)
    p.end()
    return image


def draw_bee(p: QPainter, x: float, y: float, angle: float, scale: float = 1.0) -> None:
    p.save()
    p.translate(x, y)
    p.rotate(angle)
    p.scale(scale, scale)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, 190))
    p.drawEllipse(QPointF(-3, -9), 10, 5)
    p.drawEllipse(QPointF(-3, 9), 10, 5)
    p.setBrush(QColor("#b06a10"))
    p.drawEllipse(QRectF(-14, -7.5, 28, 15))
    p.setPen(QPen(QColor("#2a1a0a"), 3))
    for at in (-8, -2, 4):
        p.drawLine(QPointF(at, -6), QPointF(at, 6))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#2a1a0a"))
    p.drawEllipse(QPointF(12, 0), 5, 5)
    p.restore()


# Each insect of the sample: when it appears (s) and the points it flies between.
# A flower's number instead of a point means it stays there for 2.5 seconds.
_FLIGHTS = [(1.0, [(-30, 60), 0, (300, 220), 1, (620, 520), (640, 580)]),
            (6.0, [(990, 80), 2, (760, 300), 3, (990, 480)]),
            (11.0, [(500, -30), (420, 150), 1, (240, 400), 4, (-30, 500)])]
_SPEED, _STAY = 230.0, 2.5             # pixels per second, seconds


def _position(points: list, t: float) -> tuple[float, float, float] | None:
    """(x, y, heading) after `t` seconds, or None once it has left."""
    here = points[0]
    for stop in points[1:]:
        at_flower = isinstance(stop, int)
        there = FLOWERS[stop][:2] if at_flower else stop
        dx, dy = there[0] - here[0], there[1] - here[1]
        needed = math.hypot(dx, dy) / _SPEED
        heading = math.degrees(math.atan2(dy, dx))
        if t < needed:
            f = t / needed
            wobble = 9 * math.sin(f * 14)
            return here[0] + dx * f, here[1] + dy * f + wobble * math.sin(math.pi * f), heading
        t -= needed
        if at_flower:
            if t < _STAY:                 # walks around the middle of the flower
                a = t * 2.4
                return there[0] + 11 * math.sin(a), there[1] + 11 * (1 - math.cos(a)), math.degrees(a)
            t -= _STAY
            here = (there[0] + 11 * math.sin(_STAY * 2.4), there[1] + 11 * (1 - math.cos(_STAY * 2.4)))
        else:
            here = there
    return None


def make_sample(folder: Path) -> Path:
    """Draw the sample video and write its project. Returns the project file."""
    import cv2
    import numpy as np

    from polytrack.config import new_project

    folder = Path(folder)
    videos, positions = folder / "Sample video", folder / "Flower positions"
    videos.mkdir(parents=True, exist_ok=True)
    positions.mkdir(exist_ok=True)
    fps, seconds = 25, 22
    background = garden()
    video = videos / "Sample_20260612_101500.mp4"
    part = videos / ".unfinished.mp4"
    writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H), True)
    if not writer.isOpened():
        raise OSError(f"The sample video cannot be written to {videos}")
    for n in range(fps * seconds):
        image = background.copy()
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for start, points in _FLIGHTS:
            t = n / fps - start
            at = _position(points, t) if t >= 0 else None
            if at:
                draw_bee(p, *at)
        p.end()
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(H, image.bytesPerLine())[:, :W * 3]
        writer.write(cv2.cvtColor(pixels.reshape(H, W, 3), cv2.COLOR_RGB2BGR))
    writer.release()
    part.replace(video)
    (positions / f"{video.stem}.txt").write_text("".join(
        f"0 {x / W:.5f} {y / H:.5f} {2 * r / W:.5f} {2 * r / H:.5f}\n" for x, y, r in FLOWERS), encoding="utf-8")
    changes = new_project.settings(str(videos), str(folder / "Sample results"))
    changes["insect_tracking"].update(labels=["insect"], classes=[0])
    changes["flower_tracking"] = {"track": True, "position_source": "annotation", "labels": ["strawberry-flower"],
                                  "classes": [0], "annotation_directory": str(positions), "border_extension": 1.0}
    path = folder / "Sample.yaml"
    new_project.write(path, changes)
    return path
