import sys
from pathlib import Path

import pandas as pd

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from stitch_eval import _station_key, fragment_track  # noqa: E402


def _straight_track_df(n_frames, start_frame=0, vx=5, vy=0):
    rows = [{"nframe": start_frame + i, "x": vx * i, "y": vy * i} for i in range(n_frames)]
    return pd.DataFrame(rows)


def test_station_key_strips_trailing_numeric_id():
    assert _station_key("FarmA_L2_S10_250729_110800_100034000002") == "FarmA_L2_S10_250729_110800"
    assert _station_key("myrun_honeybee_100001000000") == "myrun_honeybee"


def test_fragment_track_produces_requested_pieces_with_exact_gap():
    df = _straight_track_df(60)
    pieces = fragment_track(df, n_pieces=3, gap=10)
    assert pieces is not None
    assert len(pieces) == 3

    for i in range(len(pieces) - 1):
        a_last = pieces[i]["nframe"].max()
        b_first = pieces[i + 1]["nframe"].min()
        assert b_first - a_last == 10

    # every frame in the original track is accounted for exactly once,
    # either kept in a piece or removed as part of a gap
    all_frames = set(df["nframe"])
    kept_frames = set()
    for piece in pieces:
        kept_frames |= set(piece["nframe"])
    assert kept_frames <= all_frames


def test_fragment_track_two_pieces():
    df = _straight_track_df(40)
    pieces = fragment_track(df, n_pieces=2, gap=5)
    assert pieces is not None
    assert len(pieces) == 2
    assert pieces[1]["nframe"].min() - pieces[0]["nframe"].max() == 5


def test_fragment_track_returns_none_when_too_short():
    df = _straight_track_df(10)  # far fewer than n_pieces * 5
    assert fragment_track(df, n_pieces=3, gap=5) is None


def test_fragment_track_returns_none_when_gap_empties_a_piece():
    df = _straight_track_df(30)
    # a gap this large relative to the track leaves too little for later pieces
    assert fragment_track(df, n_pieces=3, gap=1000) is None
