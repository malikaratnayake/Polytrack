import cv2
import numpy as np

from polytrack.motion_input import MotionInputBuilder, compose
from polytrack.validation.dataset import convert_to_motion_dataset


def test_moving_pixels_light_up_the_difference_channels():
    a = np.full((20, 20), 100, np.uint8)
    b = a.copy()
    b[5:8, 5:8] = 160                       # something moved in this frame
    img = compose(b, a, a)
    assert img.shape == (20, 20, 3)
    assert (img[..., 0] == b).all()
    assert img[6, 6, 1] > 200 and img[0, 0, 1] == 0 and img[6, 6, 2] == 0


def test_first_frames_have_no_motion_instead_of_failing():
    g = np.full((10, 10), 90, np.uint8)
    img = compose(g, None, None)
    assert img[..., 1].max() == 0 and img[..., 2].max() == 0


def test_builder_keeps_two_frames_of_history():
    mb = MotionInputBuilder()
    frames = [np.full((10, 10, 3), v, np.uint8) for v in (50, 50, 90)]
    mb.build(frames[0]); mb.build(frames[1])
    out = mb.build(frames[2])
    assert out[0, 0, 1] > 100 and out[0, 0, 2] == 0


def test_dataset_conversion_pairs_each_image_with_its_two_predecessors(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    w = cv2.VideoWriter(str(videos / "vid.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48), True)
    for i in range(10):
        f = np.full((48, 64, 3), 100, np.uint8)
        f[10:20, 5 * i:5 * i + 10] = 220                        # block moving right
        w.write(f)
    w.release()
    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    cv2.imwrite(str(ds / "images" / "vid_5.jpg"), np.zeros((48, 64, 3), np.uint8))
    (ds / "labels" / "vid_5.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    cv2.imwrite(str(ds / "images" / "gone_3.jpg"), np.zeros((48, 64, 3), np.uint8))
    r = convert_to_motion_dataset(ds, tmp_path / "out", videos)
    assert r.images_written == 1 and r.skipped_no_video == 1
    img = cv2.imread(str(tmp_path / "out" / "images" / "vid_5.jpg"))
    assert img.shape == (48, 64, 3) and img[..., 1].max() > 100          # motion channel populated
    assert (tmp_path / "out" / "labels" / "vid_5.txt").read_text(encoding="utf-8").startswith("0 0.5")
