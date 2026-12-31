"""Find saved tracks and join them with human labels.

Reads the ``*_verification_Info.csv`` files the Recorder writes (columns in
``insect_recorder.VERIFICATION_COLUMNS``) and the labels CSV the
Validation screen writes (default
``<tracks dir>/<tracks dir name>-annotations.csv``), and joins the two.
Standard library only, so command-line tools can use it on a machine with
no pandas or Qt.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from polytrack.videos import find_result_files

# Numeric/label columns worth carrying as typed Python values (rather than
# raw strings) once a *_verification_Info.csv row is joined against a
# human label. Mirrors insect_recorder.VERIFICATION_COLUMNS minus filename
# (used as the join key, see "file" below) and verification/trait_label
# (kept as string/bool, not floats).
_FLOAT_FIELDS = (
    "confidence",
    "distance",
    "displacement",
    "dl_confirmed_ratio",
    "trait_score",
    "confidence_mean",
    "confidence_median",
    "verifier_probability",
    "spread",
    "spread_windowed",
)
_INT_FIELDS = ("track_length", "detected_frames", "dl_detection_count", "dl_attempts", "dl_hits")


def norm_path(p: str) -> str:
    """Absolute, symlink-resolved path string - the join key between a
    *_verification_Info.csv row's filename and a labels-CSV row's file, so
    labelling survives being run from a different cwd or via a symlinked
    mount."""
    try:
        return str(Path(p).expanduser().resolve(strict=False))
    except Exception:
        return str(Path(p).expanduser().absolute())


def _to_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value) -> int | None:
    f = _to_float(value)
    return int(f) if f is not None else None


def dl_category(row: dict) -> str:
    """Coarse DL-evidence bucket for the Validation queue's filter
    checkboxes: "verified" (>= verified_confidence_ratio_threshold of the
    track's detected frames are DL, regardless of whether it originated
    from FGBG or DL), "dl_unverified" (DL saw it at least once but the
    ratio never cleared the bar), or "fgbg" (no DL evidence at all).
    Prefers the honest dl_detection_count signal (added alongside
    confidence_mean/median); falls back to the older confidence-is-NaN
    check for *_verification_Info.csv files written before those columns
    existed."""
    if row.get("verified"):
        return "verified"
    count = row.get("dl_detection_count")
    if count is not None:
        return "dl_unverified" if count > 0 else "fgbg"
    return "dl_unverified" if row.get("confidence") is not None else "fgbg"


def discover_verification_rows(tracks_dir: Path) -> list[dict]:
    """
    Every row of every *_verification_Info.csv under tracks_dir, keyed by
    the normalized absolute track-CSV path used to join against a labels
    CSV (see load_annotations/join_labels below).
    """
    rows = []
    for info_path in find_result_files(tracks_dir, "*_verification_Info.csv"):
        with open(info_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k is not None}
                filename = row.get("filename")
                if not filename:
                    continue
                candidate_path = Path(filename)
                if not candidate_path.is_absolute():
                    candidate_path = info_path.parent / filename

                out = {
                    "file": norm_path(str(candidate_path)),
                    "info_path": str(info_path),
                    "filename": filename,
                    "station": info_path.parent.name,
                    "verified": row.get("verification") == "True",
                    "trait_label": row.get("trait_label") or None,
                    "human_label": row.get("human_label") or None,
                }
                for field in _FLOAT_FIELDS:
                    out[field] = _to_float(row.get(field))
                for field in _INT_FIELDS:
                    out[field] = _to_int(row.get(field))
                out["dl_category"] = dl_category(out)
                rows.append(out)
    return rows


def default_labels_path(tracks_dir: Path) -> Path:
    tracks_dir = Path(tracks_dir)
    return tracks_dir / f"{tracks_dir.name}-annotations.csv"


def load_annotations(path: Path) -> dict[str, str]:
    """file (normalized absolute path) -> label ("insect" / "not_insect").
    Used by evaluate.evaluate() where only the label is needed."""
    if not Path(path).exists():
        return {}
    labels = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_value = row.get("file")
            label_value = row.get("label")
            if not file_value or not label_value:
                continue
            labels[norm_path(file_value)] = label_value.strip()
    return labels


def load_labels(path: Path) -> dict[str, dict]:
    """file (normalized absolute path) -> {"label": ..., "track_key": ...}.
    Used by the Validation queue, which also needs track_key to survive a
    Polytrack re-run (see tracks.compute_track_key)."""
    if not Path(path).exists():
        return {}
    labels = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_value = row.get("file")
            label_value = row.get("label")
            if not file_value or not label_value:
                continue
            labels[norm_path(file_value)] = {
                "label": label_value.strip(),
                "track_key": (row.get("track_key") or "").strip() or None,
            }
    return labels


def _video_folder(file: str) -> tuple[str, ...]:
    """The last two folders of a track's video, e.g. ("siteA", "GX010001").
    Enough to tell same-named videos apart, and unchanged when the whole output
    is moved to another disk."""
    folder = Path(file).parent
    while folder.name in ("unverified", "stitched"):
        folder = folder.parent
    return folder.parts[-2:]


def match_labels(rows: list[dict], path: Path) -> tuple[dict[str, dict], list[dict]]:
    """Attach the saved labels to the tracks that are there now.

    A track's file name contains a running number, so after a video is tracked
    again the same name can belong to a different insect. Each label therefore
    carries a track_key built from where and when its track started, and that
    decides which track it belongs to. Labels saved without a key are matched
    by file name. The last label given to a track wins.

    Returns ({track file: {"label", "track_key"}}, labels that fit no track).
    Nothing is written; the second list lets a caller that rewrites the file
    keep them.
    """
    entries: dict[tuple, dict] = {}
    if Path(path).exists():
        with open(path, "r", newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                file, label = raw.get("file"), raw.get("label")
                if not file or not label:
                    continue
                key = (raw.get("track_key") or "").strip() or None
                entry = {"file": norm_path(file), "label": label.strip(), "track_key": key}
                entries.pop((key, entry["file"]), None)
                entries[(key, entry["file"])] = entry
    if not entries:
        return {}, []

    from polytrack.validation.tracks import compute_track_key   # needs pandas
    present = {row["file"]: row for row in rows}
    keys: dict[str, str | None] = {}

    def key_of(row: dict) -> str | None:
        if row["file"] not in keys:
            keys[row["file"]] = compute_track_key(Path(row["file"]), row.get("station", ""))
        return keys[row["file"]]

    # Newest first, so that an older label for the same track finds it taken.
    matched: dict[str, dict] = {}
    unmatched = []
    for entry in reversed(entries.values()):
        row = present.get(entry["file"])
        if row is not None and (entry["track_key"] is None or key_of(row) == entry["track_key"]):
            matched.setdefault(entry["file"], {"label": entry["label"], "track_key": entry["track_key"]})
        else:
            unmatched.append(entry)

    # The rest may belong to tracks that now have another file name. Only the
    # videos concerned are read. Tracks that already have a label count too: if
    # two tracks fit, it cannot be told which one the label was for.
    folder_of = _video_folder
    here, labelled = {_video_folder(r["file"]) for r in rows}, {_video_folder(e["file"]) for e in entries.values()}
    if len(here) == len(labelled) == 1 and {f[-1:] for f in here} == {f[-1:] for f in labelled}:
        # One video's folder, copied somewhere else: its own name is enough.
        def folder_of(file: str) -> tuple[str, ...]:
            return _video_folder(file)[-1:]
    folders = {folder_of(e["file"]) for e in unmatched if e["track_key"]}
    by_key: dict[tuple, list[str]] = {}
    for row in rows:
        folder = folder_of(row["file"])
        if folder in folders:
            by_key.setdefault((folder, key_of(row)), []).append(row["file"])
    orphans = []
    for entry in unmatched:
        files = by_key.get((folder_of(entry["file"]), entry["track_key"])) if entry["track_key"] else None
        if files and len(files) == 1 and files[0] not in matched:   # never guess between two tracks
            matched[files[0]] = {"label": entry["label"], "track_key": entry["track_key"]}
        else:
            orphans.append(entry)
    return matched, orphans[::-1]


def labels_for_rows(rows: list[dict], path: Path) -> dict[str, str]:
    """{track file: label} for the tracks in `rows`; see match_labels."""
    return {file: entry["label"] for file, entry in match_labels(rows, path)[0].items()}


def apply_saved_labels(root: Path) -> None:
    """Copy the answers in the labels files of a results folder into its
    ``*_verification_Info.csv`` files (column ``human_label``), which is where the
    tables read them. Needed after a video was tracked or stitched again, which
    writes those files anew. Does nothing if nobody has labelled anything."""
    root = Path(root)
    for base in dict.fromkeys((root.parent if root.name == "Polytrack" else root, root)):
        labels = default_labels_path(base)
        if not labels.exists():
            continue
        rows = discover_verification_rows(root)
        for stitched in {Path(r["info_path"]).parent / "stitched" for r in rows}:
            if stitched.is_dir():
                rows += discover_verification_rows(stitched)
        changed: dict[str, dict[str, str]] = {}
        files = {row["file"]: row for row in rows}
        for file, entry in match_labels(rows, labels)[0].items():
            row = files[file]
            if row["human_label"] != entry["label"]:
                changed.setdefault(row["info_path"], {})[row["filename"]] = entry["label"]
        for info_path, answers in changed.items():
            write_human_labels_to_info(info_path, answers)


def join_labels(verification_rows: list[dict], labels: dict[str, str]) -> list[dict]:
    """
    Attach human_label to every verification row that has one. Rows
    without a label (not yet annotated) are dropped - they carry no
    ground truth to evaluate against.
    """
    joined = []
    for row in verification_rows:
        label = labels.get(row["file"])
        if label not in ("insect", "not_insect"):
            continue
        enriched = dict(row)
        enriched["human_label"] = label
        enriched["human_positive"] = label == "insect"
        joined.append(enriched)
    return joined


def append_label(path: Path, file_path: str, label: str, track_key: str | None = None) -> None:
    """
    Append one label row. Cheap (no read-modify-write of the whole file),
    used for every J/L keypress in the Validation queue. A file can end up
    with more than one row for the same `file` if a track is re-labelled;
    load_labels/load_annotations both use csv.DictReader in file order, so
    the *last* row for a given file wins - callers that want the file
    fully deduplicated on disk should call rewrite_labels_compact.
    """
    path = Path(path)
    should_write_header = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "track_key"])
        if should_write_header:
            writer.writeheader()
        writer.writerow({"file": file_path, "label": label, "track_key": track_key or ""})


def rewrite_labels_compact(path: Path, labels: dict[str, dict], orphans: list[dict] | None = None) -> None:
    """
    Atomically rewrite the labels CSV to exactly one row per file (the
    in-memory state, e.g. after an undo removed a label). tmp file +
    os.replace so a crash mid-write can't truncate the user's labelling.
    `orphans` are labels that fit no current track (see match_labels); they are
    written back so that no work is lost.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "track_key"])
        writer.writeheader()
        for entry in orphans or []:
            writer.writerow({"file": entry["file"], "label": entry["label"], "track_key": entry["track_key"] or ""})
        for file_path, entry in labels.items():
            writer.writerow({
                "file": file_path,
                "label": entry.get("label", ""),
                "track_key": entry.get("track_key") or "",
            })
    os.replace(tmp_path, path)


def write_human_label_to_info(info_path: str, filename: str, label: str | None) -> None:
    """One track's label; see write_human_labels_to_info."""
    write_human_labels_to_info(info_path, {filename: label})


def write_human_labels_to_info(info_path: str, labels: dict[str, str | None]) -> None:
    """
    Round-trips a human label back into the *_verification_Info.csv
    Polytrack wrote, as a `human_label` column, so downstream tooling
    (evaluate.py, or a future retraining pass) can read ground truth
    straight off the file Polytrack already produces, without a separate
    join against the labels CSV. label=None clears a value written
    earlier (used by undo). Any failure here is non-fatal - the
    authoritative label always lives in the labels CSV via append_label.
    """
    path = Path(info_path)
    if not path.exists():
        return
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if not fieldnames:
            return
        if "human_label" not in fieldnames:
            fieldnames = fieldnames + ["human_label"]
        matched = False
        for row in rows:
            filename = (row.get("filename") or "").strip()
            if filename in labels:
                row["human_label"] = labels[filename] or ""
                matched = True
        if not matched:
            return
        tmp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in fieldnames})
        os.replace(tmp_path, path)
    except Exception:
        pass
