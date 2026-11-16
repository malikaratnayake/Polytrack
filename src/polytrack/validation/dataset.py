"""
dataset.py
==========
Turns the video snippets behind insect-labelled tracks into a YOLO-format
image/label dataset: one .jpg per sampled frame plus a matching .txt of
normalised `class cx cy w h` lines, ready to hand to a YOLO trainer.

Sits at the same dependency tier as tracks.py (+pandas, cv2 - see
validation/__init__.py's module boundary comment); no Qt here, so this
stays independently testable and callable from a future CLI. screen.py
wraps generate_yolo_dataset() in a QRunnable for the "Create dataset"
dialog's background job.

Bounding boxes come from two possible sources per detection:
  - yolo_x/y/w/h, already normalised to the source frame, if Polytrack
    was run with insect_tracking.record_yolo_bbox enabled;
  - otherwise a square approximated from insect_area (side = sqrt(area)),
    which is the only per-detection size signal every run has, since
    min_blob_area/max_blob_area only look at area (see feedback.py).
A detection with neither is skipped, not zero-padded - a wrong bbox
would poison the dataset more than a missing one.

Frames are sampled per-track by stride over that track's own
*detected* frames (occlusion frames, which carry no position, are
already absent - see tracks.track_points_by_frame's twin behaviour).
Once a frame is selected for one track, every other insect-labelled
track that also has a detection on that exact (video, frame) contributes
its own bbox to the same image - otherwise a second, uncropped insect
sharing the frame would sit in the image unlabelled, which is worse for
training than not sampling that frame at all.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from polytrack.validation.tracks import find_video_for_csv, load_track_csv

CLASS_NAME = "insect"
CLASS_ID = 0
IMAGE_EXT = ".jpg"
JPEG_QUALITY = 95


@dataclass
class DatasetResult:
    output_dir: str
    tracks_used: int = 0
    videos_used: int = 0
    images_written: int = 0
    skipped_no_video: int = 0
    skipped_no_bbox: int = 0
    cancelled: bool = False
    errors: list[str] = field(default_factory=list)


def _track_frame_detections(csv_path: Path) -> pd.DataFrame:
    """One row per detected frame (occlusion frames dropped, duplicate
    frames averaged - same rule as track_points_by_frame), keeping
    whichever of insect_area/yolo_x/yolo_y/yolo_w/yolo_h this run's CSV
    actually has."""
    df = load_track_csv(csv_path)
    keep = [c for c in ("nframe", "x", "y", "insect_area", "yolo_x", "yolo_y", "yolo_w", "yolo_h")
            if c in df.columns]
    if not {"nframe", "x", "y"} <= set(keep):
        return pd.DataFrame(columns=["nframe", "x", "y"])
    d = df[keep].dropna(subset=["nframe", "x", "y"]).copy()
    d["nframe"] = pd.to_numeric(d["nframe"], errors="coerce").astype("Int64")
    d = d.dropna(subset=["nframe"])
    if d.empty:
        return d
    return d.groupby("nframe", as_index=False).mean().sort_values("nframe")


def _bbox_from_detection(det: dict, frame_w: int, frame_h: int) -> tuple[float, float, float, float] | None:
    """Normalised (cx, cy, w, h) in [0, 1], or None if this detection
    carries no usable size signal at all."""
    yolo_w, yolo_h = det.get("yolo_w"), det.get("yolo_h")
    if yolo_w is not None and yolo_h is not None and not (pd.isna(yolo_w) or pd.isna(yolo_h)):
        cx, cy = det.get("yolo_x"), det.get("yolo_y")
        if cx is not None and cy is not None and not (pd.isna(cx) or pd.isna(cy)):
            return float(cx), float(cy), float(yolo_w), float(yolo_h)

    area = det.get("insect_area")
    if area is None or pd.isna(area) or area <= 0 or frame_w <= 0 or frame_h <= 0:
        return None
    side = math.sqrt(float(area))
    cx, cy = float(det["x"]) / frame_w, float(det["y"]) / frame_h
    w, h = side / frame_w, side / frame_h
    return cx, cy, w, h


def _species_name_for(csv_file: str) -> str:
    """Species label from a track filename (<video>_<species>_<id>.csv), or
    "insect" when the name does not follow the convention."""
    from polytrack.track_stitching import _parse_species
    return _parse_species(Path(csv_file).stem) or CLASS_NAME


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def generate_yolo_dataset(
    insect_rows: list[dict],
    output_dir: Path,
    sample_rate: int,
    videos_dir: Path,
    progress_callback: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    keep_species: bool = False,
) -> DatasetResult:
    """
    keep_species: give each species its own class (named from the track
    filenames, numbered in alphabetical order, listed in classes.txt)
    instead of collapsing everything to one "insect" class (feature N3).
    Tracks whose species cannot be read from the filename fall back to
    "insect".

    insect_rows: discovery rows (see discovery.discover_verification_rows)
    already filtered to the tracks labelled "insect" - this function
    trusts its caller for that filter, it does not re-check labels.
    sample_rate: 1 = every detected frame, 2 = every 2nd, 5 = every 5th, ...
    """
    output_dir = Path(output_dir)
    sample_rate = max(1, int(sample_rate))
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    species_of = (lambda row: _species_name_for(row["file"])) if keep_species else (lambda row: CLASS_NAME)
    names = sorted({species_of(r) for r in insect_rows}) or [CLASS_NAME]
    class_id = {name: i for i, name in enumerate(names)}
    (output_dir / "classes.txt").write_text("".join(f"{n}\n" for n in names))

    result = DatasetResult(output_dir=str(output_dir))

    rows_by_video: dict[str, list[dict]] = defaultdict(list)
    for row in insect_rows:
        video_path = find_video_for_csv(row["file"], videos_dir)
        if video_path is None:
            result.skipped_no_video += 1
            continue
        rows_by_video[str(video_path)].append(row)

    result.videos_used = len(rows_by_video)

    # First pass: every insect-labelled track's per-frame detections, and
    # (separately) the stride-sampled frame set that actually triggers an
    # export - see the module docstring for why these are kept apart.
    per_video_detections: dict[str, dict[int, list[dict]]] = {}
    per_video_selected: dict[str, set[int]] = {}
    for video_path, rows in rows_by_video.items():
        detections: dict[int, list[dict]] = defaultdict(list)
        selected: set[int] = set()
        for row in rows:
            det_df = _track_frame_detections(Path(row["file"]))
            if det_df.empty:
                continue
            result.tracks_used += 1
            frames = det_df["nframe"].tolist()
            row_class = class_id[species_of(row)]
            for _, det_row in det_df.iterrows():
                det = det_row.to_dict()
                det["_class"] = row_class
                detections[int(det_row["nframe"])].append(det)
            selected.update(int(f) for f in frames[::sample_rate])
        per_video_detections[video_path] = detections
        per_video_selected[video_path] = selected

    total_frames = sum(len(s) for s in per_video_selected.values())
    done = 0

    for video_path, selected_frames in per_video_selected.items():
        if not selected_frames:
            continue
        if should_cancel is not None and should_cancel():
            result.cancelled = True
            break

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            result.errors.append(f"Could not open video: {video_path}")
            done += len(selected_frames)
            continue
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        detections = per_video_detections[video_path]
        stem = Path(video_path).stem

        for frame_idx in sorted(selected_frames):
            if should_cancel is not None and should_cancel():
                result.cancelled = True
                break

            lines = []
            for det in detections.get(frame_idx, []):
                bbox = _bbox_from_detection(det, frame_w, frame_h)
                if bbox is None:
                    continue
                cx, cy, w, h = (_clip01(v) for v in bbox)
                lines.append(f"{det.get('_class', CLASS_ID)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            if not lines:
                result.skipped_no_bbox += 1
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total_frames)
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, frame = cap.read()
            if not ok:
                result.errors.append(f"Could not read frame {frame_idx} of {video_path}")
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total_frames)
                continue

            stub = f"{stem}_{frame_idx}"
            cv2.imwrite(str(images_dir / f"{stub}{IMAGE_EXT}"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            (labels_dir / f"{stub}.txt").write_text("\n".join(lines) + "\n")
            result.images_written += 1

            done += 1
            if progress_callback is not None:
                progress_callback(done, total_frames)

        cap.release()
        if result.cancelled:
            break

    return result


def write_manifest(output_dir: Path, **fields) -> Path:
    """Version stamp for an exported dataset (feature N3): when, from which
    tracks, with what settings. Two exports are only comparable if you can
    tell them apart."""
    import json
    from datetime import datetime, timezone

    path = Path(output_dir) / "manifest.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update({"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields})
    path.write_text(json.dumps(existing, indent=2, default=str))
    return path


def generate_hard_negatives(
    not_insect_rows: list[dict],
    insect_rows: list[dict],
    output_dir: Path,
    sample_rate: int,
    videos_dir: Path,
    max_images: int = 2000,
) -> DatasetResult:
    """
    Background images with EMPTY label files, taken from tracks a reviewer
    marked not_insect - the things the detector or motion stage wrongly
    followed (leaves, shadows, flower movement). Training on them teaches
    the detector what to ignore (feature N3).

    A frame is exported only if no insect-labelled track has a detection on
    it: an empty label file asserts "no insect here", and a real insect
    elsewhere in that frame would make that false.
    """
    output_dir = Path(output_dir)
    sample_rate = max(1, int(sample_rate))
    images_dir, labels_dir = output_dir / "images", output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    result = DatasetResult(output_dir=str(output_dir))

    def by_video(rows):
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            video = find_video_for_csv(row["file"], videos_dir)
            if video is None:
                result.skipped_no_video += 1
            else:
                grouped[str(video)].append(row)
        return grouped

    neg_by_video, pos_by_video = by_video(not_insect_rows), by_video(insect_rows)
    for video_path, rows in neg_by_video.items():
        insect_frames: set[int] = set()
        for row in pos_by_video.get(video_path, []):
            det = _track_frame_detections(Path(row["file"]))
            insect_frames.update(int(f) for f in det["nframe"]) if not det.empty else None
        wanted: list[int] = []
        for row in rows:
            det = _track_frame_detections(Path(row["file"]))
            if det.empty:
                continue
            result.tracks_used += 1
            wanted += [int(f) for f in det["nframe"].tolist()[::sample_rate] if int(f) not in insect_frames]
        wanted = sorted(set(wanted))
        if not wanted:
            continue
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            result.errors.append(f"Could not open video: {video_path}")
            continue
        result.videos_used += 1
        for frame_idx in wanted:
            if result.images_written >= max_images:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, frame = cap.read()
            if not ok:
                result.errors.append(f"Could not read frame {frame_idx} of {video_path}")
                continue
            stub = f"neg_{Path(video_path).stem}_{frame_idx}"
            cv2.imwrite(str(images_dir / f"{stub}{IMAGE_EXT}"), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            (labels_dir / f"{stub}.txt").write_text("")
            result.images_written += 1
        cap.release()
    write_manifest(output_dir, hard_negative_images=result.images_written,
                   hard_negative_tracks=result.tracks_used, sample_rate=sample_rate)
    return result


def convert_to_motion_dataset(dataset_dir: Path, output_dir: Path, videos_dir: Path) -> DatasetResult:
    """Re-render an exported YOLO dataset as motion-aware training images
    (feature N1): each image <video>_<frame>.jpg becomes the three-channel
    input built from that frame and the two before it (see motion_input.py),
    labels copied unchanged. Images whose video cannot be found or whose
    frames cannot be read are skipped and counted. Hard-negative images
    (neg_ prefix) are converted the same way."""
    from polytrack.motion_input import compose

    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    result = DatasetResult(output_dir=str(output_dir))
    caps: dict[str, cv2.VideoCapture | None] = {}

    def grey_at(cap, idx):
        if idx < 0:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if ok else None

    for image_path in sorted((dataset_dir / "images").glob(f"*{IMAGE_EXT}")):
        stub = image_path.stem
        name = stub[4:] if stub.startswith("neg_") else stub
        video_stem, _, frame_text = name.rpartition("_")
        if not frame_text.isdigit():
            result.errors.append(f"cannot read a frame number from {image_path.name}")
            continue
        if video_stem not in caps:
            found = next(iter(sorted(Path(videos_dir).glob(f"{video_stem}.*"))), None)
            caps[video_stem] = cv2.VideoCapture(str(found)) if found else None
        cap = caps[video_stem]
        if cap is None or not cap.isOpened():
            result.skipped_no_video += 1
            continue
        idx = int(frame_text)
        current = grey_at(cap, idx)
        if current is None:
            result.errors.append(f"Could not read frame {idx} of {video_stem}")
            continue
        image = compose(current, grey_at(cap, idx - 1), grey_at(cap, idx - 2))
        cv2.imwrite(str(output_dir / "images" / image_path.name), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        label = dataset_dir / "labels" / f"{stub}.txt"
        (output_dir / "labels" / f"{stub}.txt").write_text(label.read_text() if label.exists() else "")
        result.images_written += 1
    for cap in caps.values():
        if cap is not None:
            cap.release()
    classes = dataset_dir / "classes.txt"
    if classes.exists():
        (output_dir / "classes.txt").write_text(classes.read_text())
    write_manifest(output_dir, motion_input=True, source_dataset=str(dataset_dir), images=result.images_written)
    return result
