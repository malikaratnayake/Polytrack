import csv
from pathlib import Path

from polytrack.validation.discovery import (
    append_label,
    default_labels_path,
    discover_verification_rows,
    dl_category,
    join_labels,
    load_annotations,
    load_labels,
    norm_path,
    rewrite_labels_compact,
    write_human_label_to_info,
)

OLD_HEADER = [
    "filename", "verification", "confidence", "track_length", "detected_frames",
    "distance", "displacement", "dl_confirmed_ratio", "trait_score", "trait_label",
]
NEW_HEADER = OLD_HEADER + ["confidence_mean", "confidence_median", "dl_detection_count"]


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def test_discover_verification_rows_reads_new_schema(tmp_path):
    _write_csv(tmp_path / "video_verification_Info.csv", NEW_HEADER, [
        ["a.csv", "True", "0.9", 20, 20, 5, 4, "1.0", "0.8", "insect", "0.7", "0.75", 3],
    ])
    (tmp_path / "a.csv").write_text("nframe, x, y\n1,1,1\n", encoding="utf-8")

    rows = discover_verification_rows(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["verified"] is True
    assert row["confidence"] == 0.9
    assert row["confidence_mean"] == 0.7
    assert row["confidence_median"] == 0.75
    assert row["dl_detection_count"] == 3
    assert row["dl_category"] == "verified"


def test_discover_verification_rows_reads_the_spread_column(tmp_path):
    _write_csv(tmp_path / "video_verification_Info.csv", NEW_HEADER + ["spread"], [
        ["a.csv", "True", "0.9", 20, 20, 5, 4, "1.0", "0.8", "insect", "0.7", "0.75", 3, "2.5"],
    ])
    (tmp_path / "a.csv").write_text("nframe, x, y\n1,1,1\n", encoding="utf-8")
    assert discover_verification_rows(tmp_path)[0]["spread"] == 2.5


def test_discover_verification_rows_old_schema_new_keys_are_none(tmp_path):
    _write_csv(tmp_path / "video_verification_Info.csv", OLD_HEADER, [
        ["a.csv", "False", "0.4", 10, 10, 2, 1, "0.5", "", ""],
    ])

    rows = discover_verification_rows(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["confidence"] == 0.4
    assert row["confidence_mean"] is None
    assert row["confidence_median"] is None
    assert row["dl_detection_count"] is None
    # dl_category falls back to the confidence-is-present check when
    # dl_detection_count is absent (pre-upgrade file).
    assert row["dl_category"] == "dl_unverified"


def test_discover_verification_rows_nested_dirs(tmp_path):
    station_a = tmp_path / "station_a"
    station_b = tmp_path / "station_b"
    station_a.mkdir()
    station_b.mkdir()
    _write_csv(station_a / "vid1_verification_Info.csv", NEW_HEADER, [
        ["a.csv", "True", "0.9", 20, 20, 5, 4, "1.0", "0.8", "insect", "0.7", "0.75", 3],
    ])
    _write_csv(station_b / "vid2_verification_Info.csv", NEW_HEADER, [
        ["b.csv", "False", "", 10, 10, 2, 1, "0.0", "", "", "", "", 0],
    ])

    rows = discover_verification_rows(tmp_path)
    assert {r["station"] for r in rows} == {"station_a", "station_b"}
    assert len(rows) == 2


def test_dl_category_fgbg_when_no_dl_evidence():
    assert dl_category({"verified": False, "dl_detection_count": 0}) == "fgbg"
    assert dl_category({"verified": False, "dl_detection_count": 2}) == "dl_unverified"
    assert dl_category({"verified": True, "dl_detection_count": 0}) == "verified"


def test_load_annotations_and_join_labels(tmp_path):
    track_path = tmp_path / "a.csv"
    track_path.write_text("nframe, x, y\n1,1,1\n", encoding="utf-8")
    labels_path = tmp_path / "labels.csv"
    _write_csv(labels_path, ["file", "label", "track_key"], [
        [norm_path(str(track_path)), "insect", "key1"],
    ])

    labels = load_annotations(labels_path)
    assert labels[norm_path(str(track_path))] == "insect"

    rows = [{"file": norm_path(str(track_path)), "verified": True}]
    joined = join_labels(rows, labels)
    assert len(joined) == 1
    assert joined[0]["human_positive"] is True

    unlabelled_rows = [{"file": "/does/not/exist.csv", "verified": True}]
    assert join_labels(unlabelled_rows, labels) == []


def test_default_labels_path():
    tracks_dir = Path("/tmp/some_tracks")
    assert default_labels_path(tracks_dir) == tracks_dir / "some_tracks-annotations.csv"


def test_append_label_and_load_labels_round_trip(tmp_path):
    labels_path = tmp_path / "labels.csv"
    append_label(labels_path, "/a.csv", "insect", "key1")
    append_label(labels_path, "/b.csv", "not_insect", None)

    labels = load_labels(labels_path)
    assert labels[norm_path("/a.csv")] == {"label": "insect", "track_key": "key1"}
    assert labels[norm_path("/b.csv")] == {"label": "not_insect", "track_key": None}


def test_append_label_last_write_wins_until_compacted(tmp_path):
    labels_path = tmp_path / "labels.csv"
    append_label(labels_path, "/a.csv", "insect", None)
    append_label(labels_path, "/a.csv", "not_insect", None)  # relabel

    labels = load_labels(labels_path)
    assert labels[norm_path("/a.csv")]["label"] == "not_insect"


def test_rewrite_labels_compact_is_atomic_and_deduplicated(tmp_path):
    labels_path = tmp_path / "labels.csv"
    append_label(labels_path, "/a.csv", "insect", None)
    append_label(labels_path, "/a.csv", "not_insect", None)

    rewrite_labels_compact(labels_path, {norm_path("/a.csv"): {"label": "not_insect", "track_key": None}})

    with open(labels_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["label"] == "not_insect"
    assert not (tmp_path / "labels.tmp.csv").exists()


def test_write_human_label_to_info_round_trips(tmp_path):
    info_path = tmp_path / "video_verification_Info.csv"
    _write_csv(info_path, NEW_HEADER, [
        ["a.csv", "True", "0.9", 20, 20, 5, 4, "1.0", "0.8", "insect", "0.7", "0.75", 3],
    ])

    write_human_label_to_info(str(info_path), "a.csv", "insect")

    with open(info_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["human_label"] == "insect"

    write_human_label_to_info(str(info_path), "a.csv", None)
    with open(info_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["human_label"] == ""


def test_write_human_label_to_info_missing_file_is_noop(tmp_path):
    write_human_label_to_info(str(tmp_path / "does_not_exist.csv"), "a.csv", "insect")  # must not raise
