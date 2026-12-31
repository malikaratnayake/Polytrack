"""Labels follow the insect, not the file name."""
from polytrack.validation.discovery import (
    append_label, labels_for_rows, match_labels, rewrite_labels_compact,
)
from polytrack.validation.tracks import compute_track_key


def _track(folder, name, frame, x, y):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(f"nframe,x,y\n{frame},{x},{y}\n{frame + 1},{x},{y}\n", encoding="utf-8")
    return {"file": str(path.resolve()), "station": folder.name}


def test_labels_move_with_the_track_when_numbers_change(tmp_path):
    out, labels = tmp_path / "clip", tmp_path / "labels.csv"
    first = _track(out, "clip_bee_1.csv", 100, 200, 200)
    append_label(labels, first["file"], "insect", compute_track_key(out / "clip_bee_1.csv", "clip"))
    # Tracked again: an earlier insect is now number 1, and the labelled one is number 2.
    rows = [_track(out, "clip_bee_1.csv", 10, 900, 50), _track(out, "clip_bee_2.csv", 100, 200, 200)]
    assert labels_for_rows(rows, labels) == {rows[1]["file"]: "insect"}


def test_a_label_that_fits_no_track_is_kept_but_not_used(tmp_path):
    out, labels = tmp_path / "clip", tmp_path / "labels.csv"
    row = _track(out, "clip_bee_1.csv", 10, 900, 50)
    append_label(labels, row["file"], "insect", "clip|100|200|200")
    matched, orphans = match_labels([row], labels)
    assert matched == {} and len(orphans) == 1
    rewrite_labels_compact(labels, matched, orphans)
    assert match_labels([row], labels)[1] == orphans


def test_old_labels_without_a_key_match_by_file_and_the_last_one_wins(tmp_path):
    out, labels = tmp_path / "clip", tmp_path / "labels.csv"
    row = _track(out, "clip_bee_1.csv", 10, 900, 50)
    append_label(labels, row["file"], "insect")
    append_label(labels, row["file"], "not_insect")
    assert labels_for_rows([row], labels) == {row["file"]: "not_insect"}


def test_two_tracks_that_look_the_same_are_never_guessed_between(tmp_path):
    out, labels = tmp_path / "clip", tmp_path / "labels.csv"
    rows = [_track(out, f"clip_bee_{n}.csv", 100, 200, 200) for n in (1, 2)]
    append_label(labels, str(out / "gone.csv"), "insect", compute_track_key(out / "clip_bee_1.csv", "clip"))
    assert labels_for_rows(rows, labels) == {}
    append_label(labels, rows[0]["file"], "not_insect", compute_track_key(out / "clip_bee_1.csv", "clip"))
    assert labels_for_rows(rows, labels) == {rows[0]["file"]: "not_insect"}     # nor once one has its own


def test_relabelling_a_keyless_label_replaces_it(tmp_path):
    out, labels = tmp_path / "clip", tmp_path / "labels.csv"
    row = _track(out, "clip_bee_1.csv", 10, 900, 50)
    append_label(labels, row["file"], "insect")
    append_label(labels, row["file"], "not_insect", compute_track_key(out / "clip_bee_1.csv", "clip"))
    assert labels_for_rows([row], labels) == {row["file"]: "not_insect"}


def test_tracks_that_start_alike_keep_their_own_labels(tmp_path):
    labels = tmp_path / "labels.csv"
    rows = [_track(tmp_path / "A" / "GX1", "GX1_bee_1.csv", 100, 200, 200),
            _track(tmp_path / "A" / "GX1", "GX1_bee_2.csv", 101, 201, 201),
            _track(tmp_path / "B" / "GX1", "GX1_bee_1.csv", 100, 200, 200)]
    given = dict(zip([r["file"] for r in rows], ["insect", "not_insect", "not_insect"]))
    for file, label in given.items():
        append_label(labels, file, label, "GX1|100|200|200")
    assert labels_for_rows(rows, labels) == given
    matched, orphans = match_labels(rows[1:], labels)            # A's first track is gone
    assert matched.keys() == {rows[1]["file"], rows[2]["file"]} and len(orphans) == 1
    assert match_labels(rows[2:], labels)[0].keys() == {rows[2]["file"]}


def test_a_label_never_moves_to_a_same_named_video_elsewhere(tmp_path):
    labels = tmp_path / "labels.csv"
    gone = _track(tmp_path / "A" / "GX1", "GX1_bee_1.csv", 100, 200, 200)
    here = _track(tmp_path / "B" / "GX1", "GX1_bee_1.csv", 100, 200, 200)
    other = _track(tmp_path / "B" / "GX2", "GX2_bee_1.csv", 100, 200, 200)
    append_label(labels, gone["file"], "insect", "GX1|100|200|200")
    assert labels_for_rows([here, other], labels) == {}


def test_labels_follow_one_videos_folder_that_is_copied_elsewhere(tmp_path):
    labels = tmp_path / "labels.csv"
    before = _track(tmp_path / "Polytrack" / "GX1", "GX1_bee_1.csv", 100, 200, 200)
    copy = _track(tmp_path / "desk" / "GX1", "GX1_bee_1.csv", 100, 200, 200)
    append_label(labels, before["file"], "insect", "GX1|100|200|200")
    assert labels_for_rows([copy], labels) == {copy["file"]: "insect"}
