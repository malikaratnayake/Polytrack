"""Answers given in Review count in the tables; Check's short runs."""
import csv
import json

import pandas as pd
from batch_helpers import make_clip, make_config, run

from polytrack import tables
from polytrack.track_stitching import StitchConfig, stitch_video
from polytrack.validation.discovery import append_label, default_labels_path, discover_verification_rows
from polytrack.validation.tracks import compute_track_key


def _tracked(tmp_path):
    make_clip(tmp_path / "in" / "a.mp4")
    cfg = make_config(tmp_path, tmp_path / "in", tmp_path / "out")
    assert run(cfg, "--override-output").returncode == 0
    return cfg, tmp_path / "out" / "Polytrack"


def _answer(out, row, label):
    append_label(default_labels_path(out), row["file"], label, compute_track_key(row["file"], row["station"]))


def _summary(root):
    tables.write_tables(root)
    with open(root / "summary.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_answers_change_the_tables_and_survive_tracking_again(tmp_path):
    cfg, root = _tracked(tmp_path)
    [row] = discover_verification_rows(root)
    assert [(r["insects"], r["insects_unconfirmed"]) for r in _summary(root)] == [("0", "1")]
    _answer(root.parent, row, "insect")
    assert [(r["insects"], r["insects_unconfirmed"]) for r in _summary(root)] == [("1", "0")]
    _answer(root.parent, row, "unsure")
    assert [(r["insects"], r["insects_unconfirmed"]) for r in _summary(root)] == [("0", "1")]
    _answer(root.parent, row, "not_insect")
    [s] = _summary(root)
    assert (s["insects"], s["insects_unconfirmed"], s["removed_in_review"]) == ("0", "0", "1")
    assert run(cfg, "--override-output").returncode == 0          # writes the verification file anew
    [s] = _summary(root)
    assert s["removed_in_review"] == "1"

    # An answer given before stitching counts for the stitched track too.
    stitch_video(root / "a", StitchConfig())
    from polytrack.tables import _answers_for_joined_tracks
    [part] = discover_verification_rows(root / "a")
    _answer(root.parent, part, "unsure")
    assert _summary(root)[0]["insects_unconfirmed"] == "1"       # reads the saved answers first
    assert set(_answers_for_joined_tracks(root / "a", root / "a" / "stitched").values()) == {"unsure"}
    _answer(root.parent, part, "not_insect")
    [s] = _summary(root)
    assert (s["insects_unconfirmed"], s["removed_in_review"]) == ("0", "1")
    # ... unless the stitched track has an answer of its own.
    [joined] = discover_verification_rows(root / "a" / "stitched")
    _answer(root.parent, joined, "insect")
    [s] = _summary(root)
    assert (s["insects"], s["removed_in_review"]) == ("1", "0")


def test_a_short_run_gives_the_same_tracks_as_far_as_it_goes(tmp_path):
    cfg, root = _tracked(tmp_path)
    r = run(cfg, "--override-output", "--output-dir", tmp_path / "try", "--max-frames", 30, "--start-frame", 5)
    assert r.returncode == 0, r.stderr
    folder = tmp_path / "try" / "Polytrack" / "a"
    stats = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))["stats"]
    assert stats["frames_read"] == 34
    [row] = discover_verification_rows(folder)
    frames = pd.read_csv(row["file"])["nframe"]
    assert frames.min() >= 5 and frames.max() == 34
    assert "ncomplete" in r.stdout or "INCOMPLETE" in r.stdout
    assert run(cfg, "--max-frames", 0).returncode == 2
