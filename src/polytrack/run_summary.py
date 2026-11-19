"""
run_summary.py
==============
Per-video provenance stamp and run-health summary (report item 7).

Writes <video output dir>/run_summary.json at the end of a run so any output
can be traced to the code, config and video that produced it, and so a run
that went wrong (DL running on every frame, wind mode on for most of the
video, no tracks at all) is visible without opening the CSVs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SUMMARY_FILENAME = "run_summary.json"


def _sha256(path: Path, limit: int | None = None) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            remaining = limit
            while True:
                chunk = f.read(1 << 20 if remaining is None else min(1 << 20, remaining))
                if not chunk:
                    break
                h.update(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
                    if remaining <= 0:
                        break
        return h.hexdigest()[:16]
    except OSError:
        return None


def _git_commit(repo_dir: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _polytrack_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("polytrack")
    except Exception:
        return None


def health_flags(stats: dict) -> list[str]:
    """Plain-language warnings derived from the counters. Thresholds are
    deliberately loose: they flag a run that is plainly off, not a tuning
    opportunity."""
    flags: list[str] = []
    frames = max(1, int(stats.get("frames_processed", 0)))
    if stats.get("frames_processed", 0) == 0:
        flags.append("no frames were processed")
    if stats.get("tracks_saved", 0) == 0 and stats.get("frames_processed", 0) > 0:
        flags.append("no tracks were saved")
    if stats.get("dl_calls", 0) / frames > 0.9 and stats.get("dl_enabled"):
        flags.append("the DL detector ran on over 90% of frames (check wind mode and unverified tracks)")
    if stats.get("wind_mode_frames", 0) / frames > 0.25:
        flags.append("wind mode was active on over 25% of frames")
    if stats.get("slow_frames", 0) > 0:
        flags.append(f"{stats['slow_frames']} frame(s) were very slow (slowest: frame "
                     f"{stats.get('slowest_frame_number')}, {stats.get('slowest_frame_seconds')} s)")
    for issue in (stats.get("video_check") or {}).get("issues", []):
        flags.append(f"video: {issue}")
    flags.extend(f"camera: {f}" for f in stats.get("camera_flags", []))
    if stats.get("cache_misses", 0) > 0:
        flags.append(f"{stats['cache_misses']} frames were missing from the detection cache (replayed as empty)")
    return flags


def build_run_summary(*, video_source: str, output_directory: str, stats: dict,
                      model_paths: list[str] | None = None,
                      repo_dir: str | Path | None = None) -> dict:
    out_dir = Path(output_directory)
    config_copy = out_dir.parent / "config_copy.yaml"
    video = Path(video_source)
    summary = {
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "polytrack_version": _polytrack_version(),
        "git_commit": _git_commit(Path(repo_dir) if repo_dir else Path(__file__).resolve().parent),
        "python": platform.python_version(),
        "video": {"name": video.name,
                  "size_bytes": video.stat().st_size if video.exists() else None,
                  "sha256_first_16MB": _sha256(video, 16 << 20) if video.exists() else None},
        "config_copy_sha256": _sha256(config_copy) if config_copy.exists() else None,
        "models": {Path(m).name: _sha256(Path(m), 16 << 20) for m in (model_paths or []) if m},
        "stats": stats,
    }
    summary["flags"] = health_flags(stats)
    return summary


def write_run_summary(**kwargs) -> Path:
    summary = build_run_summary(**kwargs)
    path = Path(kwargs["output_directory"]) / SUMMARY_FILENAME
    path.write_text(json.dumps(summary, indent=2, default=str))
    return path
