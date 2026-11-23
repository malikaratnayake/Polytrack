import numpy as np
import pandas as pd
import pytest

from polytrack.track_stitching import (
    Link,
    StitchConfig,
    Tracklet,
    build_tracklet,
    generate_candidate_links,
    merge_tracklets,
    resolve_chains,
    stitch,
)


def _linear_track_df(frames, x0, y0, vx, vy):
    rows = []
    for f in frames:
        t = f - frames[0]
        rows.append({"nframe": f, "x": x0 + vx * t, "y": y0 + vy * t, "detection_method": "dl"})
    return pd.DataFrame(rows)


def _make_tracklet(key, frames, x0, y0, vx, vy, species=None, dl_confirmed=False):
    df = _linear_track_df(frames, x0, y0, vx, vy)
    return build_tracklet(key, df, species=species, dl_confirmed=dl_confirmed)


def test_build_tracklet_basic_geometry():
    t = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    assert t.first_frame == 0
    assert t.last_frame == 9
    assert t.detected_frames == 10
    np.testing.assert_allclose(t.first_pos, [0, 0])
    np.testing.assert_allclose(t.last_pos, [45, 0])
    np.testing.assert_allclose(t.tail_velocity, [5, 0], atol=1e-6)
    np.testing.assert_allclose(t.head_velocity, [5, 0], atol=1e-6)


def test_build_tracklet_single_point_has_zero_velocity():
    df = pd.DataFrame([{"nframe": 5, "x": 10, "y": 10}])
    t = build_tracklet("solo", df)
    np.testing.assert_allclose(t.tail_velocity, [0, 0])
    np.testing.assert_allclose(t.head_velocity, [0, 0])


def test_build_tracklet_empty_returns_none():
    df = pd.DataFrame([{"nframe": 1, "x": None, "y": None}])
    assert build_tracklet("empty", df) is None


def test_colinear_small_gap_links_and_stitches():
    # A moves right at 5px/frame, ends at frame 9 (x=45). B picks up 10
    # frames later exactly where A's motion would have carried it.
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    b = _make_tracklet("b", range(20, 30), x0=100, y0=0, vx=5, vy=0)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=15)

    links = generate_candidate_links([a, b], cfg)
    assert len(links) == 1
    assert links[0].a_key == "a" and links[0].b_key == "b"

    chains, accepted = resolve_chains([a, b], links)
    assert chains == [["a", "b"]]
    assert len(accepted) == 1

    merged = merge_tracklets(["a", "b"], {"a": a, "b": b})
    assert merged["nframe"].tolist() == list(range(0, 30))
    # bridged frames (10..19) should be interpolated, not left blank
    bridge_rows = merged[(merged["nframe"] >= 10) & (merged["nframe"] < 20)]
    assert bridge_rows["x"].notna().all()
    assert (bridge_rows["detection_method"] == "stitch").all()


def test_time_overlap_never_links():
    a = _make_tracklet("a", range(0, 20), x0=0, y0=0, vx=1, vy=0)
    b = _make_tracklet("b", range(5, 25), x0=5, y0=0, vx=1, vy=0)  # overlaps a in time
    cfg = StitchConfig(jump_distance=50, max_gap_frames=60)
    links = generate_candidate_links([a, b], cfg)
    assert links == []


def test_heading_reversal_is_rejected():
    # A moving right; B starts ahead of A but moving directly back toward
    # A - a real insect wouldn't reverse and backtrack through a gap like
    # this, so the link should be rejected on heading alone even though it
    # is within the spatial gate.
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    b = _make_tracklet("b", range(11, 20), x0=60, y0=0, vx=-5, vy=0)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=15, heading_max_deg=30)
    links = generate_candidate_links([a, b], cfg)
    assert links == []


def test_gap_beyond_max_gap_frames_rejected():
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=1, vy=0)
    b = _make_tracklet("b", range(200, 210), x0=9, y0=0, vx=1, vy=0)
    cfg = StitchConfig(max_gap_frames=60)
    links = generate_candidate_links([a, b], cfg)
    assert links == []


def test_species_gate_blocks_confirmed_cross_species():
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0, species="honeybee", dl_confirmed=True)
    b = _make_tracklet("b", range(11, 20), x0=55, y0=0, vx=5, vy=0, species="syrphid", dl_confirmed=True)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=15, species_strict=True)
    links = generate_candidate_links([a, b], cfg)
    assert links == []


def test_species_gate_allows_unconfirmed_cross_species():
    # Same geometry as above, but b is not DL-confirmed (e.g. FGBG-only) -
    # an unverified label must not block a legitimate re-link.
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0, species="honeybee", dl_confirmed=True)
    b = _make_tracklet("b", range(11, 20), x0=55, y0=0, vx=5, vy=0, species="syrphid", dl_confirmed=False)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=15, species_strict=True)
    links = generate_candidate_links([a, b], cfg)
    assert len(links) == 1


def test_singleton_tracklet_passes_through_unchanged():
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=1, vy=0)
    cfg = StitchConfig()
    chains, accepted, merged = stitch([a], cfg)
    assert chains == [["a"]]
    assert accepted == []
    pd.testing.assert_frame_equal(merged["a"].reset_index(drop=True), a.df.reset_index(drop=True))


def test_one_in_one_out_assignment_no_fan_out():
    # Three candidates end near where "a" would predict, but each tracklet
    # may only take one successor/predecessor - the cheapest link should
    # win and the others must remain unlinked, not silently fan out.
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    b_best = _make_tracklet("b_best", range(11, 20), x0=55, y0=0, vx=5, vy=0)
    b_far = _make_tracklet("b_far", range(11, 20), x0=65, y0=0, vx=5, vy=0)
    cfg = StitchConfig(jump_distance=30, max_gap_frames=15)

    links = generate_candidate_links([a, b_best, b_far], cfg)
    assert {(l.a_key, l.b_key) for l in links} == {("a", "b_best"), ("a", "b_far")}

    chains, accepted = resolve_chains([a, b_best, b_far], links)
    assert len(accepted) == 1
    assert accepted[0].a_key == "a" and accepted[0].b_key == "b_best"
    chain_sets = {tuple(c) for c in chains}
    assert ("a", "b_best") in chain_sets
    assert ("b_far",) in chain_sets


def test_three_way_chain_reconstructs_full_track():
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    b = _make_tracklet("b", range(15, 25), x0=75, y0=0, vx=5, vy=0)
    c = _make_tracklet("c", range(30, 40), x0=150, y0=0, vx=5, vy=0)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=10)

    chains, accepted, merged = stitch([a, b, c], cfg)
    assert chains == [["a", "b", "c"]]
    assert len(accepted) == 2
    full = merged["a"]
    assert full["nframe"].tolist() == list(range(0, 40))
    assert full["x"].notna().all()


def test_appearance_cost_extra_term_can_reject_link():
    a = _make_tracklet("a", range(0, 10), x0=0, y0=0, vx=5, vy=0)
    b = _make_tracklet("b", range(11, 20), x0=55, y0=0, vx=5, vy=0)
    cfg = StitchConfig(jump_distance=20, max_gap_frames=15, w_appearance=1.0, max_link_cost=25)

    def bad_appearance(_a, _b):
        return 100.0  # e.g. very different crop histograms

    links = generate_candidate_links([a, b], cfg, appearance_fn=bad_appearance)
    assert links == []


# --- audit A9: the stitched verification row applies the same spread rule ------------

def _static_flower_track(n=20):
    rows = [{"nframe": i + 1, "x": 50 + (i % 3), "y": 50 + (i % 2),
             "detection_method": "dl" if i % 2 == 0 else "fgbg",
             "confidence": 0.8 if i % 2 == 0 else None} for i in range(n)]
    return pd.DataFrame(rows)


def test_stitched_verification_row_records_spread_and_applies_the_limit():
    from polytrack.track_stitching import _verification_row
    df = _static_flower_track()
    off = _verification_row("t.csv", df)
    assert off["verification"] == "True" and 0 < float(off["spread"]) < 2
    on = _verification_row("t.csv", df, stationary_min_spread=5.0)
    assert on["verification"] == "False"
    moving = _verification_row("t.csv", _linear_track_df(list(range(1, 21)), 0, 0, 8, 0).assign(confidence=0.9),
                               stationary_min_spread=5.0)
    assert moving["verification"] == "True" and float(moving["spread"]) > 20
