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
                    + "".join(f"{f},10,10,,50,fgbg,\n" for f in frames), encoding="utf-8")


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
    assert all((out / "labels" / f"{n}.txt").read_text(encoding="utf-8") == "" for n in names)      # empty = background
    assert result.images_written == 3
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hard_negative_images"] == 3


def test_max_images_caps_the_export(tmp_path):
    run = tmp_path / "vid"
    run.mkdir()
    _video(run / "vid.mp4")
    neg = run / "neg.csv"
    _track(neg, range(0, 15))
    result = generate_hard_negatives([{"file": str(neg)}], [], tmp_path / "ds", 1, tmp_path, max_images=4)
    assert result.images_written == 4


def test_species_become_separate_classes_when_asked(tmp_path):
    from polytrack.validation.dataset import generate_yolo_dataset
    run = tmp_path / "vid"
    run.mkdir()
    _video(run / "vid.mp4")
    bee, fly = run / "vid_bee_100001000001.csv", run / "vid_fly_200001000002.csv"
    _track(bee, range(2, 6))
    _track(fly, range(8, 12))
    rows = [{"file": str(bee)}, {"file": str(fly)}]
    one = generate_yolo_dataset(rows, tmp_path / "one", 1, tmp_path)
    assert (tmp_path / "one" / "classes.txt").read_text(encoding="utf-8").split() == ["insect"]
    generate_yolo_dataset(rows, tmp_path / "many", 1, tmp_path, keep_species=True)
    assert (tmp_path / "many" / "classes.txt").read_text(encoding="utf-8").split() == ["bee", "fly"]
    label = lambda stub: (tmp_path / "many" / "labels" / f"{stub}.txt").read_text(encoding="utf-8").split()[0]
    assert label("vid_3") == "0" and label("vid_9") == "1"
    assert one.images_written > 0
