from pathlib import Path
from types import SimpleNamespace

import numpy as np

from polytrack import appearance


def _patch(frame, x, y, bgr, size=12):
    frame[y - size:y + size, x - size:x + size] = bgr
    return frame


def test_similar_patches_are_close_and_different_colours_are_far():
    base = np.full((200, 300, 3), (90, 140, 90), np.uint8)             # green foliage
    a = _patch(base.copy(), 100, 100, (40, 50, 100))                   # brown insect
    b = _patch(base.copy(), 200, 120, (42, 52, 104))                   # same insect, slightly different light
    c = _patch(base.copy(), 100, 100, (60, 220, 240))                  # yellow insect
    da, db, dc = (appearance.descriptor(f, x, y) for f, x, y in ((a, 100, 100), (b, 200, 120), (c, 100, 100)))
    assert abs(da.sum() - 1.0) < 1e-5
    assert appearance.distance(da, db) < 0.15 < appearance.distance(da, dc)


def test_edge_patch_gives_no_descriptor():
    assert appearance.descriptor(np.zeros((100, 100, 3), np.uint8), -12, 50) is None


def test_accumulator_averages_and_forgets():
    acc = appearance.AppearanceAccumulator(every=5)
    frame = np.full((100, 100, 3), 120, np.uint8)
    acc.observe(3, frame, 1, 50, 50)           # not a sampling frame
    assert acc.mean(1) is None
    acc.observe(5, frame, 1, 50, 50)
    acc.observe(10, frame, 1, 50, 50)
    assert acc.mean(1) is not None
    acc.forget(1)
    assert acc.mean(1) is None


def test_stitch_appearance_fn_reads_the_saved_signatures(tmp_path):
    dark = np.zeros(appearance.BINS[0] * appearance.BINS[1] * appearance.BINS[2], np.float32)
    dark[3] = 1.0
    pale = np.zeros_like(dark)
    pale[100] = 1.0
    appearance.save(tmp_path / appearance.FILENAME, {"t1": dark, "t2": dark, "t3": pale})
    fn = appearance.load_appearance_fn(tmp_path)
    key = lambda k: SimpleNamespace(key=k)
    assert fn(key("t1"), key("t2")) == 0.0
    assert fn(key("t1"), key("t3")) > 0.9
    assert fn(key("t1"), key("missing")) is None
    assert appearance.load_appearance_fn(tmp_path / "nowhere") is None
