import csv

import numpy as np
import pytest

from polytrack.validation import transfer

HEADER = "nframe,x,y,flower,insect_area,detection_method,confidence\n"


def _track(path, points):
    """points: (frame, x, y) or (frame, None, None) rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(HEADER)
        for fr, x, y in points:
            f.write(f"{fr},{x},{y},None,100,dl,0.9\n" if x is not None else f"{fr},None,None,None,None,None,None\n")


def _line(f0, n, x0=100, y0=100, dx=2):
    return [(f0 + i, x0 + dx * i, y0) for i in range(n)]


def _info(vdir, rows):
    with open(vdir / f"{vdir.name}_verification_Info.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "verification", "trait_score", "dl_confirmed_ratio", "confidence"])
        w.writerows(rows)


def _labels(path, items):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label"])
        w.writerows(items)


@pytest.fixture
def world(tmp_path):
    """Labelled run L: insect A (verified), insect B (verified), not_insect C (verified, static),
    unlabelled D (verified). Run R1: finds A in one verified track, B as two fragments, C unverified,
    plus a verified hot-spot track. Run R2: misses B, verifies C."""
    L, R1, R2 = tmp_path / "L", tmp_path / "R1", tmp_path / "R2"
    v = "vid1"
    _track(L / v / "bee_A.csv", _line(10, 60))
    _track(L / v / "bee_B.csv", _line(10, 80, y0=300))
    _track(L / v / "bee_C.csv", [(f, 500, 500) for f in range(10, 70)])
    _track(L / v / "bee_D.csv", _line(10, 40, y0=700))
    _labels(L / "L-annotations.csv", [("x/bee_A.csv", "insect"), ("x/bee_B.csv", "insect"), ("x/bee_C.csv", "not_insect")])
    # R1
    _track(R1 / v / "bee_1.csv", _line(10, 60))                                # covers A
    _track(R1 / v / "bee_2.csv", _line(10, 40, y0=300))                        # first half of B
    _track(R1 / v / "bee_3.csv", _line(50, 40, x0=180, y0=300))                # second half of B
    _track(R1 / v / "unverified" / "bee_4.csv", [(f, 500, 500) for f in range(10, 70)])   # C, unverified
    _track(R1 / v / "bee_5.csv", [(f, 900, 900) for f in range(200, 260)])     # matches nothing
    # R2
    _track(R2 / v / "bee_1.csv", _line(10, 60))
    _track(R2 / v / "bee_4.csv", [(f, 500, 500) for f in range(10, 70)])       # C verified
    return L, R1, R2, v


def _score(world, run):
    L, R1, R2, v = world
    labels = transfer.load_labels(L / "L-annotations.csv")
    return transfer.score_run(transfer.load_run(L), labels, transfer.load_run(run))


def test_labels_are_read_by_file_name_and_runs_by_video(world):
    L, R1, R2, v = world
    labels = transfer.load_labels(L / "L-annotations.csv")
    assert labels == {"bee_A.csv": "insect", "bee_B.csv": "insect", "bee_C.csv": "not_insect"}
    run = transfer.load_run(R1)
    assert list(run) == [v] and sum(t.main for t in run[v]) == 4 and sum(not t.main for t in run[v]) == 1


def test_found_verified_and_fragmentation(world):
    r = _score(world, world[1])
    s = transfer.summarise(r)
    assert s["insects"] == 2 and s["insect_found_any"] == 2 and s["insect_found_verified"] == 2
    assert s["not_insect_any_track"] == 1 and s["not_insect_verified"] == 0          # C only in unverified/
    refs = {x["name"]: x for x in r["refs"]}
    assert refs["bee_A.csv"]["fragments"] == 1 and refs["bee_B.csv"]["fragments"] == 2
    assert s["tracks_per_found_insect"] == pytest.approx(1.5) and s["split_insects"] == 1


def test_a_label_is_never_matched_beyond_the_distance(world):
    L, R1, R2, v = world
    far = R1.parent / "FAR"
    _track(far / v / "bee_1.csv", _line(10, 60, y0=160))           # 60 px off A
    r = transfer.score_run(transfer.load_run(L), transfer.load_labels(L / "L-annotations.csv"), transfer.load_run(far))
    assert transfer.summarise(r)["insect_found_any"] == 0


def test_verified_tracks_are_classified_by_what_they_overlap(world):
    r = _score(world, world[1])
    cats = {c["name"]: c["category"] for c in r["cands"] if c["main"]}
    assert cats["bee_1.csv"] == "insect" and cats["bee_5.csv"] == "none"
    s = transfer.summarise(r)
    assert s["verified_tracks"] == 4 and s["verified_no_match"] == 1 and s["verified_insect"] == 3


def test_an_unlabelled_track_of_the_labelled_run_is_reported_as_unlabelled(world):
    L, R1, R2, v = world
    run = R1.parent / "R3"
    _track(run / v / "bee_9.csv", _line(10, 40, y0=700))           # follows unlabelled D
    r = transfer.score_run(transfer.load_run(L), transfer.load_labels(L / "L-annotations.csv"), transfer.load_run(run))
    assert [c["category"] for c in r["cands"]] == ["unlabelled_verified"]
    assert transfer.summarise(r)["verified_unlabelled"] == 1


def test_a_label_copied_into_unverified_is_counted_once(world):
    L, R1, R2, v = world
    _track(L / v / "unverified" / "bee_A.csv", _line(10, 60))     # promoted copy
    r = _score(world, world[1])
    assert transfer.summarise(r)["insects"] == 2


def test_paired_comparison_counts_gained_and_lost(world):
    L, R1, R2, v = world
    a, b = _score(world, R1), _score(world, R2)
    p = transfer.paired(a["refs"], b["refs"], a["coverage"])
    assert p == {"gained": 0, "lost": 1, "n": 2}                    # R2 misses B


def test_start_delay_counts_labelled_frames_before_first_coverage(world):
    L, R1, R2, v = world
    late = R1.parent / "LATE"
    _track(late / v / "bee_1.csv", _line(25, 45, x0=100 + 30))      # A, but only from its 16th frame
    r = transfer.score_run(transfer.load_run(L), transfer.load_labels(L / "L-annotations.csv"), transfer.load_run(late))
    a = next(x for x in r["refs"] if x["name"] == "bee_A.csv")
    assert a["delay_frames"] == 15 and a["delay_detections"] == 15
    assert transfer.summarise(r)["late_start_10_frames"] == 1


def test_hotspots_flag_a_cell_that_recurs_across_videos():
    cands = [dict(main=True, category="none", video=f"v{i}", x=130.0, y=130.0) for i in range(4)]
    cands.append(dict(main=True, category="none", video="v9", x=900.0, y=900.0))
    spots = transfer.hotspots(cands)
    assert spots == {(2, 2): 4}


def test_review_queue_lists_unlabelled_verified_tracks_hotspots_first(world, tmp_path):
    r = _score(world, world[1])
    rows = transfer.review_queue(r, "R1")
    assert [x["file"] for x in rows] == ["bee_5.csv"]
    out = tmp_path / "q.csv"
    transfer.write_queue(rows, out)
    assert out.read_text().splitlines()[0].startswith("run,video,file,category")


def test_report_is_readable_and_mentions_missing_videos(world):
    L, R1, R2, v = world
    empty = R1.parent / "EMPTY"
    (empty / "other").mkdir(parents=True)
    runs = {"R1": _score(world, R1), "R2": _score(world, R2), "EMPTY": transfer.score_run(
        transfer.load_run(L), transfer.load_labels(L / "L-annotations.csv"), transfer.load_run(empty))}
    text = transfer.format_report(runs, ["R1", "R2", "EMPTY"], show_per_video=True)
    assert "labelled insects found, verified" in text and "gained 0, lost 1" in text
    assert "EMPTY has no output for 1 labelled video" in text and "per video: R1" in text


def test_wilson_interval_is_sane():
    p, lo, hi = transfer.wilson(85, 100)
    assert lo < p < hi and 0.76 < lo < 0.78 and 0.90 < hi < 0.91
    assert np.isnan(transfer.wilson(0, 0)[0])
