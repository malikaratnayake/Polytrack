import numpy as np

from polytrack.scene_log import SceneLog, health_flags, image_quality


def _frame(level=120, blur=False, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(level, 30, (270, 480)).clip(0, 255).astype(np.uint8)
    if blur:
        import cv2
        f = cv2.GaussianBlur(f, (0, 0), 6)
    return np.dstack([f] * 3)


def test_quality_readings_move_the_right_way():
    s_sharp, b, c0, small = image_quality(_frame(), None)
    s_blur, *_ = image_quality(_frame(blur=True), None)
    assert s_sharp > 20 * s_blur and 100 < b < 140 and c0 == 0.0
    _, _, change, _ = image_quality(_frame(seed=1), small)
    assert change > 5


def test_bins_aggregate_and_csv_round_trips(tmp_path):
    log = SceneLog(bin_frames=10)
    for i in range(25):
        log.observe(i, _frame(seed=i), blobs=i % 4, activity_scale=1.0 + (i == 3), wind=i < 5,
                    gain=1.0, shake_px=0.0, dl_ran=False)
    path = log.write_csv(tmp_path / "scene.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3                         # 10 + 10 + 5 frames
    assert log.rows[0][4] == 0.5 and log.rows[0][3] == 2.0     # wind fraction, activity max


def test_health_flags_catch_blur_darkness_and_a_frozen_feed():
    n = 20
    def rows(sharp, bright, change):
        return [(i * 30, 30, 0, 1, 0, 1, 0, 0, sharp(i), bright, change) for i in range(n)]
    assert health_flags(rows(lambda i: 100.0, 120, 3.0)) == []
    assert any("sharpness" in f for f in health_flags(rows(lambda i: 100.0 if i < 10 else 20.0, 120, 3.0)))
    assert any("dark" in f for f in health_flags(rows(lambda i: 100.0, 10, 3.0)))
    assert any("blown out" in f for f in health_flags(rows(lambda i: 100.0, 250, 3.0)))
    assert any("frozen" in f for f in health_flags(rows(lambda i: 100.0, 120, 0.0)))
