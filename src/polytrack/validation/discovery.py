"""
discovery.py
============
Reads the *_verification_Info.csv files Polytrack's Recorder already
writes (see VERIFICATION_COLUMNS in insect_recorder.py) and the labels CSV
Validation writes back, and joins the two. stdlib-only (csv, pathlib) so
this module can be imported from tools/evaluate_annotations.py on a
machine with no pandas/Qt install, and from src/polytrack/validation/scoring.py and
screen.py without pulling in a second implementation of either.

This supersedes two previously-separate, drifting implementations:
tools/evaluate_annotations.py's discover_verification_rows (stdlib) and
Polytrack_Annotator's app_v3.py _discover_tracks_from_verification
(pandas) - the pandas version is not ported; any pandas-shaped view a
caller wants, it builds from the rows returned here (e.g.
pd.DataFrame(discover_verification_rows(d))).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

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
    mount. Matches Polytrack_Annotator's own _norm_path exactly."""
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
    for info_path in sorted(Path(tracks_dir).rglob("*_verification_Info.csv")):
        with open(info_path, "r", newline="") as f:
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
    with open(path, "r", newline="") as f:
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
    with open(path, "r", newline="") as f:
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
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "track_key"])
        if should_write_header:
            writer.writeheader()
        writer.writerow({"file": file_path, "label": label, "track_key": track_key or ""})


def rewrite_labels_compact(path: Path, labels: dict[str, dict]) -> None:
    """
    Atomically rewrite the labels CSV to exactly one row per file (the
    in-memory state, e.g. after an undo removed a label). tmp file +
    os.replace so a crash mid-write can't truncate the user's labelling.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "track_key"])
        writer.writeheader()
        for file_path, entry in labels.items():
            writer.writerow({
                "file": file_path,
                "label": entry.get("label", ""),
                "track_key": entry.get("track_key") or "",
            })
    os.replace(tmp_path, path)


def write_human_label_to_info(info_path: str, filename: str, label: str | None) -> None:
    """
    Round-trips a human label back into the *_verification_Info.csv
    Polytrack wrote, as a `human_label` column, so downstream tooling
    (evaluate.py, or a future retraining pass) can read ground truth
    straight off the file Polytrack already produces, without a separate
    join against the labels CSV. label=None clears a previously-written
    value (used by undo). Any failure here is non-fatal - the
    authoritative label always lives in the labels CSV via append_label.
    """
    path = Path(info_path)
    if not path.exists():
        return
    try:
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if not fieldnames:
            return
        if "human_label" not in fieldnames:
            fieldnames = fieldnames + ["human_label"]
        matched = False
        for row in rows:
            if (row.get("filename") or "").strip() == filename:
                row["human_label"] = label if label is not None else ""
                matched = True
        if not matched:
            return
        tmp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
        with open(tmp_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in fieldnames})
        os.replace(tmp_path, path)
    except Exception:
        pass
