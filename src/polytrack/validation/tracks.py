"""Per-track helpers for the Validation screen.

Loads a track's own CSV (nframe, x, y, ...), computes an identity key that
stays stable when a run is repeated, works out the crop rectangle for
playback, and finds the source video a track CSV came from. Accepts both
plain ``x``/``y`` and space-prefixed ``" x"``/``" y"`` column names.

Needs pandas and numpy; nothing used by the headless command line imports
this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from polytrack.results_folder import recorded_video
from polytrack.videos import in_previous_results, is_video


def _read_csv_robust(path: Path, nrows: int | None = None) -> pd.DataFrame | None:
    for sep in [",", "\t", ";"]:
        try:
            return pd.read_csv(path, sep=sep, nrows=nrows)
        except Exception:
            continue
    return None


def looks_like_track_csv(csv_path: Path) -> bool:
    """Quick check: treat as a track CSV if columns include nframe + x/y
    (any casing/spacing) - used when discovering track files directly
    (rather than via *_verification_Info.csv rows)."""
    df_head = _read_csv_robust(csv_path, nrows=50)
    if df_head is None or df_head.empty:
        return False
    cols = {c.strip().lower() for c in df_head.columns}
    has_frame = any(c in cols for c in ["nframe", "frame", "frame_idx"])
    has_x = ("x" in cols) or (" x" in cols)
    has_y = ("y" in cols) or (" y" in cols)
    return has_frame and has_x and has_y


_PASSTHROUGH_COLUMNS = (
    "flower", "insect_area", "detection_method", "confidence",
    "yolo_x", "yolo_y", "yolo_w", "yolo_h",
)


def load_track_csv(csv_path: Path) -> pd.DataFrame:
    """Load a track CSV robustly and normalise column names to nframe/x/y,
    plus (whichever exist - see insect_recorder.py's header comment for
    the raw, whitespace-padded layout) flower/insect_area/detection_method/
    confidence/yolo_x/yolo_y/yolo_w/yolo_h. dataset.py needs these
    trailing columns for bbox derivation; playback only ever asks for
    nframe/x/y (see track_points_by_frame)."""
    df = _read_csv_robust(csv_path)
    if df is None:
        return pd.DataFrame(columns=["nframe", "x", "y"])

    rename = {}
    for c in df.columns:
        lc = c.strip().lower()
        if lc in ("nframe", "frame", "frame_idx"):
            rename[c] = "nframe"
        elif lc in ("x", " x"):
            rename[c] = "x"
        elif lc in ("y", " y"):
            rename[c] = "y"
        elif lc in _PASSTHROUGH_COLUMNS:
            rename[c] = lc
    return df.rename(columns=rename)


def track_points_by_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy per-frame averaged 2-D track points with columns nframe/x/y,
    dropping occlusion frames (x or y is None) and de-duplicating any
    frame that appears more than once."""
    need = [c for c in ("nframe", "x", "y") if c in df.columns]
    if len(need) < 3:
        return pd.DataFrame(columns=["nframe", "x", "y"])
    d = df[["nframe", "x", "y"]].dropna().copy()
    d["nframe"] = pd.to_numeric(d["nframe"], errors="coerce").astype("Int64")
    d = d.dropna(subset=["nframe"])
    if d.empty:
        return d
    return d.groupby("nframe", as_index=False)[["x", "y"]].mean().sort_values("nframe")


def compute_track_key(csv_path: Path, station: str, frame_bucket: int = 5, pos_bucket: int = 20) -> str | None:
    """
    Best-effort identity for a track that survives a Polytrack re-run.

    Polytrack's own track ids (baked into the CSV filename, hence into
    the discovery row's `file`) are generated from frame number and a
    running per-species insect count (see generate_insect_num in
    insect_recorder.py), so they routinely change between runs with
    different tracking parameters even when the same underlying detection
    produced the track. A label keyed only by `file` therefore silently
    orphans itself the moment the pipeline is re-run - exactly the
    workflow Validation exists to support across parameter tuning.

    This key is built from content that's far more stable across a
    re-run: the station/video the track came from, plus its first
    detected position, coarsely bucketed so small frame/pixel jitter
    between runs doesn't split one physical detection into two keys. It
    is a heuristic, not a guarantee - large parameter changes can still
    shift a track's first detected frame/position past the bucket size.
    """
    df = load_track_csv(csv_path)
    pts = track_points_by_frame(df)
    if pts.empty:
        return None
    first = pts.iloc[0]
    try:
        frame = int(first["nframe"])
        x = float(first["x"])
        y = float(first["y"])
    except (TypeError, ValueError):
        return None
    frame_b = int(round(frame / frame_bucket) * frame_bucket)
    x_b = int(round(x / pos_bucket) * pos_bucket)
    y_b = int(round(y / pos_bucket) * pos_bucket)
    return f"{station}|{frame_b}|{x_b}|{y_b}"


def compute_crop_rect(width: int, height: int, points: pd.DataFrame, pad: int = 80) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) crop bounding all track points with padding,
    clamped to the frame and never degenerate (zero-width/height)."""
    if points is None or points.empty:
        return 0, 0, width, height
    xmin = int(np.floor(points["x"].min()))
    ymin = int(np.floor(points["y"].min()))
    xmax = int(np.ceil(points["x"].max()))
    ymax = int(np.ceil(points["y"].max()))
    x0 = max(0, xmin - pad)
    y0 = max(0, ymin - pad)
    x1 = min(width, xmax + pad)
    y1 = min(height, ymax + pad)
    if x1 <= x0:
        x1 = min(width, x0 + 32)
    if y1 <= y0:
        y1 = min(height, y0 + 32)
    return x0, y0, x1, y1


def find_video_for_csv(csv_file: str, videos_dir: Path) -> Path | None:
    """The source video a track CSV came from.

    An output folder is named after its video and sits in the same sub-folder of
    the output as the video does in the input, so with several videos of one
    name the one whose sub-folders fit best is taken, and a file of another size
    than the one that was tracked is never used. If that is a tie, None:
    showing the wrong clip would lead to wrong labels. The annotated copy
    Polytrack writes (``..._out.mp4``) is used only when there is no original.
    """
    folder = Path(csv_file).parent
    if folder.name in ("unverified", "stitched"):
        folder = folder.parent
    name = folder.name

    def matches(directory: Path, recursive: bool) -> list[Path]:
        if not directory.is_dir():
            return []
        files = directory.rglob("*") if recursive else directory.iterdir()
        found = []
        for f in files:
            if is_video(f) and not in_previous_results(f, directory):
                if name in (f.stem, f.name, f"{f.stem}_{f.suffix.lstrip('.')}"):
                    found.append(f)
        return found

    beside = matches(folder, recursive=False)
    if beside:
        return beside[0]
    size = recorded_video(folder).get("size_bytes")

    def same_recording(video: Path) -> bool:
        return size is None or video.stat().st_size == size

    videos_dir = Path(videos_dir)
    if is_video(videos_dir) and videos_dir.is_file():
        return videos_dir if videos_dir.stem == name and same_recording(videos_dir) else None
    found = ([v for v in matches(videos_dir, recursive=False) if same_recording(v)]
             or [v for v in matches(videos_dir, recursive=True) if same_recording(v)])
    if found:
        def shared_folders(video: Path) -> int:
            count = 0
            for a, b in zip(reversed(video.parent.parts), reversed(folder.parent.parts)):
                if a != b:
                    break
                count += 1
            return count

        found.sort(key=shared_folders, reverse=True)
        if len(found) == 1 or shared_folders(found[0]) > shared_folders(found[1]):
            return found[0]
        return None
    annotated = folder / f"{name}_out.mp4"
    return annotated if annotated.is_file() else None
