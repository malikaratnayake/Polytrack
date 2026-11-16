import numpy as np

from polytrack.insect_tracker import FGBG_Detector, InsectTracker


class _WindModeHarness:
    """Exercises the real _blob_dispersion/_max_cell_blob_count/_detect_wind_mode/
    _confident_fgbg_rescue implementations without constructing a full
    InsectTracker (which needs a YOLO model)."""

    _grid_cell_indices = FGBG_Detector._grid_cell_indices
    _blob_dispersion = FGBG_Detector._blob_dispersion
    _max_cell_blob_count = FGBG_Detector._max_cell_blob_count
    _detect_wind_mode = InsectTracker._detect_wind_mode
    _confident_fgbg_rescue = InsectTracker._confident_fgbg_rescue
    _build_gate_vector = InsectTracker._build_gate_vector

    def __init__(
        self,
        wind_yolo_only=True,
        wind_excess_blob_margin=5,
        wind_dispersion_grid=8,
        wind_min_cell_fraction=0.2,
        wind_cluster_blob_threshold=6,
        wind_fallback_gate_scale=0.5,
        max_interframe_travel=(50, 50),
        gate_speed_multiplier=2.0,
        gate_missing_growth_px=5.0,
        gate_missing_growth_cap_frames=10,
        gate_max_multiplier=3.0,
    ):
        self.wind_yolo_only = wind_yolo_only
        self.wind_excess_blob_margin = wind_excess_blob_margin
        self.wind_dispersion_grid = wind_dispersion_grid
        self.wind_min_cell_fraction = wind_min_cell_fraction
        self.wind_cluster_blob_threshold = wind_cluster_blob_threshold
        self.wind_fallback_gate_scale = wind_fallback_gate_scale
        self.max_interframe_travel = max_interframe_travel
        self.gate_speed_multiplier = gate_speed_multiplier
        self.gate_missing_growth_px = gate_missing_growth_px
        self.gate_missing_growth_cap_frames = gate_missing_growth_cap_frames
        self.gate_max_multiplier = gate_max_multiplier
        self.track_velocities = {}
        self.consecutive_missing = {}


def _blobs_at(coords):
    """Build a detections array with the given (x, y) centroids; other
    columns (area, class, confidence, w, h) are irrelevant to these checks."""
    return np.array([[x, y, 100, 0, 0.0, 5.0, 5.0] for x, y in coords], dtype=float)


def _spread_one_per_cell(grid, frame_h, frame_w):
    return [
        (int((gx + 0.5) / grid * frame_w), int((gy + 0.5) / grid * frame_h))
        for gx in range(grid)
        for gy in range(grid)
    ]


# ---- _blob_dispersion (scene-wide sway metric) ----

def test_dispersion_zero_for_empty_detections():
    harness = _WindModeHarness()
    assert harness._blob_dispersion(np.zeros((0, 7)), 800, 800) == 0.0


def test_dispersion_low_for_clustered_blobs():
    # All blobs packed into one corner of the frame -> one grid cell.
    coords = [(10 + i, 10 + i) for i in range(10)]
    blobs = _blobs_at(coords)
    harness = _WindModeHarness()
    dispersion = harness._blob_dispersion(blobs, frame_h=800, frame_w=800)
    assert dispersion <= 1.0 / (harness.wind_dispersion_grid ** 2) + 1e-9


def test_dispersion_high_for_spread_blobs():
    grid = 8
    frame_h, frame_w = 800, 800
    blobs = _blobs_at(_spread_one_per_cell(grid, frame_h, frame_w))
    harness = _WindModeHarness(wind_dispersion_grid=grid)
    assert harness._blob_dispersion(blobs, frame_h, frame_w) == 1.0


# ---- _max_cell_blob_count (localized clump metric) ----

def test_max_cell_count_zero_for_empty_detections():
    harness = _WindModeHarness()
    assert harness._max_cell_blob_count(np.zeros((0, 7)), 800, 800) == 0


def test_max_cell_count_matches_single_dense_cell():
    # 15 blobs all packed into the same grid cell.
    coords = [(400 + i, 400 + i) for i in range(15)]
    blobs = _blobs_at(coords)
    harness = _WindModeHarness()
    assert harness._max_cell_blob_count(blobs, frame_h=800, frame_w=800) == 15


def test_max_cell_count_is_one_when_spread_evenly():
    grid = 8
    frame_h, frame_w = 800, 800
    blobs = _blobs_at(_spread_one_per_cell(grid, frame_h, frame_w))
    harness = _WindModeHarness(wind_dispersion_grid=grid)
    assert harness._max_cell_blob_count(blobs, frame_h, frame_w) == 1


# ---- _detect_wind_mode (combined trigger) ----

def test_wind_mode_disabled_returns_false():
    harness = _WindModeHarness(wind_yolo_only=False)
    grid = harness.wind_dispersion_grid
    blobs = _blobs_at(_spread_one_per_cell(grid, 800, 800))
    assert harness._detect_wind_mode(blobs, predictions=[], frame_shape=(800, 800, 3)) is False


def test_wind_mode_false_when_blob_count_not_excessive():
    harness = _WindModeHarness(wind_excess_blob_margin=5)
    predictions = [[1, 0, 0]] * 3  # 3 tracked insects
    blobs = _blobs_at([(i * 10, i * 10) for i in range(6)])  # 6 <= 3 + 5
    assert harness._detect_wind_mode(blobs, predictions, frame_shape=(800, 800, 3)) is False


def test_wind_mode_false_when_neither_dispersed_nor_densely_clustered():
    # Excess blob count, but spread thinly across a few cells - not spread
    # wide enough for scene-wide sway, and no single cell dense enough for
    # a localized clump either (e.g. a handful of stray fragments).
    harness = _WindModeHarness(wind_excess_blob_margin=2, wind_min_cell_fraction=0.2, wind_cluster_blob_threshold=6)
    predictions = [[1, 0, 0]]  # 1 tracked insect
    grid = 8
    frame_h, frame_w = 800, 800
    # 5 blobs, each in its own distinct cell: dispersion = 5/64 (low),
    # max cell count = 1 (low) -> neither path should fire.
    coords = [(int((i + 0.5) / grid * frame_w), 50) for i in range(5)]
    blobs = _blobs_at(coords)
    assert harness._detect_wind_mode(blobs, predictions, frame_shape=(frame_h, frame_w, 3)) is False


def test_wind_mode_true_for_scene_wide_sway():
    harness = _WindModeHarness(wind_excess_blob_margin=5, wind_dispersion_grid=8, wind_min_cell_fraction=0.2)
    predictions = [[1, 0, 0]]  # 1 tracked insect
    grid = 8
    frame_h, frame_w = 800, 800
    blobs = _blobs_at(_spread_one_per_cell(grid, frame_h, frame_w))  # 64 blobs, one per cell
    assert harness._detect_wind_mode(blobs, predictions, frame_shape=(frame_h, frame_w, 3)) is True


def test_wind_mode_true_for_dense_localized_clump():
    # A single bush confined to one part of the frame: many blobs, but all
    # packed into one grid cell -> low scene-wide dispersion, high local
    # density. Should still trigger wind mode via the cluster path.
    harness = _WindModeHarness(wind_excess_blob_margin=2, wind_min_cell_fraction=0.2, wind_cluster_blob_threshold=6)
    predictions = [[1, 0, 0]]  # 1 tracked insect
    blobs = _blobs_at([(400 + i, 400 + i) for i in range(15)])  # 15 blobs, one cell
    dispersion = harness._blob_dispersion(blobs, 800, 800)
    assert dispersion < harness.wind_min_cell_fraction  # confirm this is NOT the scene-wide path
    assert harness._detect_wind_mode(blobs, predictions, frame_shape=(800, 800, 3)) is True


# ---- _confident_fgbg_rescue (YOLO-first, tight-match-only FGBG fallback) ----

def _associated(rows):
    """Rows of (track_id, x, y) - only the columns _confident_fgbg_rescue reads."""
    return np.array([[tid, x, y] for tid, x, y in rows], dtype=float)


def test_confident_rescue_empty_inputs_pass_through():
    harness = _WindModeHarness()
    empty = np.zeros((0, 3))
    predictions = _associated([(1, 100, 100)])
    assert len(harness._confident_fgbg_rescue(empty, predictions)) == 0
    assert len(harness._confident_fgbg_rescue(_associated([(1, 100, 100)]), np.zeros((0, 3)))) == 1


def test_confident_rescue_keeps_tight_match():
    # base gate = max_interframe_travel[1] * wind_fallback_gate_scale = 50 * 0.5 = 25
    harness = _WindModeHarness(wind_fallback_gate_scale=0.5)
    predictions = _associated([(1, 100, 100)])
    close_match = _associated([(1, 110, 100)])  # 10px away, well within the 25px gate
    kept = harness._confident_fgbg_rescue(close_match, predictions)
    assert len(kept) == 1
    assert int(kept[0][0]) == 1


def test_confident_rescue_drops_loose_match_even_within_normal_gate():
    # 40px away: within the normal FGBG gate (50) but NOT within the
    # tightened wind-fallback gate (50 * 0.5 = 25) - should be dropped.
    harness = _WindModeHarness(wind_fallback_gate_scale=0.5)
    predictions = _associated([(1, 100, 100)])
    loose_match = _associated([(1, 140, 100)])
    kept = harness._confident_fgbg_rescue(loose_match, predictions)
    assert len(kept) == 0


def test_confident_rescue_drops_unmatched_track_id():
    harness = _WindModeHarness()
    predictions = _associated([(1, 100, 100)])
    other_id = _associated([(2, 100, 100)])  # not one of the DL-missed predictions
    kept = harness._confident_fgbg_rescue(other_id, predictions)
    assert len(kept) == 0


def test_confident_rescue_leniency_scale_widens_and_tightens_gate():
    predictions = _associated([(1, 100, 100)])
    match_35px = _associated([(1, 135, 100)])

    strict = _WindModeHarness(wind_fallback_gate_scale=0.3)  # gate = 15px
    assert len(strict._confident_fgbg_rescue(match_35px, predictions)) == 0

    lenient = _WindModeHarness(wind_fallback_gate_scale=1.0)  # gate = 50px
    assert len(lenient._confident_fgbg_rescue(match_35px, predictions)) == 1


def test_wind_hold_keeps_mode_on_through_a_flicker_then_releases():
    from polytrack.insect_tracker import InsectTracker
    t = InsectTracker.__new__(InsectTracker)
    t.wind_hold_frames = 3
    seq = [t._apply_wind_hold(w) for w in (True, False, False, False, False)]
    assert seq == [True, True, True, True, False]


def test_wind_hold_zero_is_the_old_behaviour():
    from polytrack.insect_tracker import InsectTracker
    t = InsectTracker.__new__(InsectTracker)
    t.wind_hold_frames = 0
    assert [t._apply_wind_hold(w) for w in (True, False)] == [True, False]


def _wind_tracker(**kw):
    import numpy as np
    from polytrack.insect_tracker import InsectTracker
    t = InsectTracker.__new__(InsectTracker)
    t.wind_yolo_only, t.wind_excess_blob_margin = True, 5
    t.wind_dispersion_grid, t.wind_min_cell_fraction, t.wind_cluster_blob_threshold = 4, 0.01, 1
    t.wind_baseline_frames = 300
    for k, v in kw.items():
        setattr(t, k, v)
    return t


def test_chronic_shimmer_is_not_wind_once_the_baseline_is_learned():
    import numpy as np
    t = _wind_tracker()
    blobs = np.array([[10.0 * i + 5, 10.0 * i + 5, 50.0] for i in range(14)])    # 14 blobs, 0 tracks
    verdicts = [t._detect_wind_mode(blobs, np.zeros((0, 3)), (100, 200, 3)) for _ in range(60)]
    assert verdicts[0] is True                       # before it has learned, 14 > margin
    assert verdicts[-1] is False                     # calm level is 14 here
    surge = np.vstack([blobs, [[100.0 + i, 20.0, 50.0] for i in range(12)]])
    assert t._detect_wind_mode(surge, np.zeros((0, 3)), (100, 200, 3)) is True


def test_wind_size_filter_drops_leaf_sized_candidates_only_after_enough_history():
    import numpy as np
    t = _wind_tracker(wind_size_check=True)
    cands = np.array([[1, 1, 20.0], [2, 2, 400.0], [3, 3, 9000.0]])
    assert len(t._wind_size_filter(cands)) == 3                     # no history yet
    t._note_dl_areas(np.array([[0, 0, 400.0]] * 40))
    kept = t._wind_size_filter(cands)
    assert kept.tolist() == [[2, 2, 400.0]]
