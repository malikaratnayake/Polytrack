import numpy as np

from polytrack.track_cleanup import find_duplicates, smooth_path


def _path(x0, frames, y=0.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return {f: (x0 + 3.0 * i + rng.normal(0, jitter), y + rng.normal(0, jitter)) for i, f in enumerate(frames)}


def test_shadow_track_beside_the_real_one_is_flagged_and_the_longer_kept():
    real = _path(0, range(0, 40))
    tracks = {"real": real, "shadow": {f: (real[f][0] + 4, real[f][1] + 5) for f in range(10, 30)}}
    assert find_duplicates(tracks) == [("real", "shadow")]


def test_two_insects_passing_close_briefly_are_not_duplicates():
    tracks = {"a": _path(0, range(0, 40)), "b": _path(0, range(30, 70), y=200.0)}
    tracks["b"].update({f: (tracks["a"][f][0] + 3, 6.0) for f in range(30, 34)})   # 4 close frames only
    assert find_duplicates(tracks) == []


def test_smoothing_reduces_jitter_and_keeps_gaps():
    frames = [f for f in range(60) if f not in (20, 21)]
    path = _path(0, range(60), jitter=2.0, seed=1)
    path = {f: path[f] for f in frames}
    smooth = smooth_path(path, window=7)
    assert set(smooth) == set(path)                               # gap not filled
    truth = {f: 3.0 * f for f in frames}                          # x = 3 * frame (no gap shift)
    raw_err = np.mean([abs(path[f][0] - truth[f]) for f in frames])
    smooth_err = np.mean([abs(smooth[f][0] - truth[f]) for f in frames])
    assert smooth_err < raw_err
