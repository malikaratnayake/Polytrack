import json

import cv2
import numpy as np

from polytrack.validation.dataset import generate_hard_negatives


def _video(path, n=20):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48), True)
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()


def _track(path, frames):
    path.write_text("nframe,x,y,flower,insect_area,detection_method,confidence\n"
                    + "".join(f"{f},10,10,,50,fgbg,\n" for f in frames))


def test_negatives_skip_frames_that_contain_a_real_insect(tmp_path):
    run = tmp_path / "vid"
    run.mkdir()
    _video(run / "vid.mp4")
    neg, pos = run / "neg.csv", run / "pos.csv"
    _track(neg, range(2, 7))             # reviewer: not an insect
    _track(pos, range(5, 9))             # reviewer: insect, overlaps frames 5-6
    out = tmp_path / "ds"
    result = generate_hard_negatives([{"file": str(neg)}], [{"file": str(pos)}], out, 1, tmp_path)
    names = sorted(p.stem for p in (out / "images").glob("*.jpg"))
    assert names == ["neg_vid_2", "neg_vid_3", "neg_vid_4"]
    assert all((out / "labels" / f"{n}.txt").read_text() == "" for n in names)      # empty = background
    assert result.images_written == 3
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["hard_negative_images"] == 3


def test_max_images_caps_the_export(tmp_path):
    run = tmp_path / "vid"
    run.mkdir()
    _video(run / "vid.mp4")
    neg = run / "neg.csv"
    _track(neg, range(0, 15))
    result = generate_hard_negatives([{"file": str(neg)}], [], tmp_path / "ds", 1, tmp_path, max_images=4)
    assert result.images_written == 4
