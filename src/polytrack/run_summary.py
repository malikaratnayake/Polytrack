"""Per-video provenance and run-health summary.

At the end of each video, writes ``<video output dir>/run_summary.json``
recording the code version, git commit, config, settings in effect and the
video, so any output can be traced to what produced it. It also records run
counters (frames read, detector calls, wind-mode frames, how tracks started
and ended) so a run that went wrong (the DL detector on every frame, wind
mode on for most of the video, no tracks at all) is visible without opening
the CSVs. ``--skip-existing`` treats a video with this file as finished.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SUMMARY_FILENAME = "run_summary.json"
LOGGER = logging.getLogger(__name__)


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


COMMIT_CHARS = 10


def _package_dir() -> Path:
    return Path(__file__).resolve().parent


def _repo_root(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            return directory
    return None


def _run_git(repo: Path, *args: str) -> str | None:
    """stdout of a read-only git command, or None if git is missing, refuses
    the folder, or fails. safe.directory is passed because compute nodes often
    see a repository owned by another account (git would otherwise refuse and
    no commit would be recorded)."""
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _head_from_files(repo: Path) -> tuple[str | None, str | None]:
    """(commit, branch) read straight from .git, for a node where the git
    command is unavailable. Handles a branch (loose or packed ref) and a
    detached HEAD; anything else gives (None, None)."""
    git_dir = repo / ".git"
    if not git_dir.is_dir():
        return None, None
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return (head[:COMMIT_CHARS] or None), None
        ref = head.split(None, 1)[1].strip()
        branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        loose = git_dir / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()[:COMMIT_CHARS] or None, branch
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0][:COMMIT_CHARS], branch
    except OSError:
        pass
    return None, None


def git_info(repo: Path | None, package_dir: Path | None = None) -> dict:
    """Commit, branch and whether the package folder differs from that commit.
    Every value is None when it cannot be told (no repository, no git)."""
    info = {"git_commit": None, "git_branch": None, "git_dirty": None}
    if repo is None:
        return _git_from_environment(info)
    commit = (_run_git(repo, "rev-parse", "HEAD") or "").strip()
    branch = (_run_git(repo, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    if commit:
        info["git_commit"] = commit[:COMMIT_CHARS]
        info["git_branch"] = None if branch in ("", "HEAD") else branch
    else:
        info["git_commit"], info["git_branch"] = _head_from_files(repo)
    if info["git_commit"]:
        # Tracked edits and new untracked source files under the package only:
        # configs, notebooks and outputs next to it do not change the code.
        status = _run_git(repo, "status", "--porcelain", "--untracked-files=normal", "--",
                          str(package_dir or _package_dir()))
        if status is not None:
            info["git_dirty"] = bool(status.strip())
    return _git_from_environment(info)


def _git_from_environment(info: dict) -> dict:
    """Fill what git could not tell from POLYTRACK_GIT_COMMIT / _BRANCH / _DIRTY.
    A cluster copy of the code often has no .git folder, so every summary on it
    said git_commit null; the submit script can pass the commit it was cut from
    instead. Values git did find are never replaced."""
    if info["git_commit"] is None:
        commit = os.environ.get("POLYTRACK_GIT_COMMIT", "").strip()
        if commit:
            info["git_commit"] = commit[:COMMIT_CHARS]
            branch = os.environ.get("POLYTRACK_GIT_BRANCH", "").strip()
            info["git_branch"] = branch or info["git_branch"]
            dirty = os.environ.get("POLYTRACK_GIT_DIRTY", "").strip().lower()
            if dirty and info["git_dirty"] is None:
                info["git_dirty"] = dirty in ("1", "true", "yes")
    return info


def code_fingerprint(package_dir: Path | None = None) -> tuple[str | None, int]:
    """(hash, file count) over every .py file of the package. Needs no git, so
    it identifies the code of a copy without a repository and of a working tree
    with uncommitted edits: two runs with the same hash ran the same code."""
    package_dir = package_dir or _package_dir()
    digest = hashlib.sha256()
    count = 0
    try:
        for path in sorted(package_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            digest.update(path.relative_to(package_dir).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
            count += 1
    except OSError:
        return None, count
    return (digest.hexdigest()[:16], count) if count else (None, 0)


def code_flags(summary: dict) -> list[str]:
    flags = []
    if summary.get("git_commit") is None:
        flags.append("code version unknown: no git information (code_sha256 still identifies the code)")
    if summary.get("git_dirty"):
        flags.append("code has uncommitted changes under src/polytrack, so git_commit alone does not "
                     "reproduce this run (code_sha256 identifies the code that ran)")
    return flags


def stopped_early(stats: dict) -> tuple[int, int] | None:
    """(frames read, frames in the video) when reading ended well before the end
    of the video (a damaged file or a read error), otherwise None."""
    check = stats.get("video_check") or {}
    expected = int(check.get("frames") or stats.get("frames_expected") or 0)
    read = stats.get("frames_read")
    if read is not None and expected and expected - read > max(2, expected // 1000):
        return int(read), expected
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
    if stats.get("wind_mode_frames", 0) / frames > 0.25:
        flags.append("wind mode was active on over 25% of frames")
    if stats.get("slow_frames", 0) > 0:
        flags.append(f"{stats['slow_frames']} frame(s) were very slow (slowest: frame "
                     f"{stats.get('slowest_frame_number')}, {stats.get('slowest_frame_seconds')} s)")
    check = stats.get("video_check") or {}
    expected = int(check.get("frames") or stats.get("frames_expected") or 0)
    read = stats.get("frames_read")
    for issue in check.get("issues", []):
        # The pre-run check seeks to the last frames, and OpenCV's seek on
        # H.264 is often off by one: both site A videos it flagged were then
        # read to their last frame. If the run itself reached the end, the
        # warning was wrong.
        if "cut short" in issue and read is not None and expected and read >= expected - 1:
            continue
        flags.append(f"video: {issue}")
    early = stopped_early(stats)
    if early:
        flags.append(f"video: reading stopped at frame {early[0]} of {early[1]} "
                     "(damaged file or a read error): the rest of the video was not tracked")
    flags.extend(f"camera: {f}" for f in stats.get("camera_flags", []))
    if stats.get("cache_misses", 0) > 0:
        flags.append(f"{stats['cache_misses']} frames were missing from the detection cache (replayed as empty)")
    return flags


def config_settings_sha256(config_sections: dict) -> str:
    """Hash of the settings of a run, leaving out the `directories` section
    (the video and output paths differ for every video). Equal hashes across
    the videos of a batch mean they ran with identical settings."""
    import yaml
    settings = {k: v for k, v in config_sections.items() if k != "directories"}
    return hashlib.sha256(yaml.dump(settings, sort_keys=True).encode()).hexdigest()[:16]


def build_run_summary(*, video_source: str, output_directory: str, stats: dict,
                      model_paths: list[str] | None = None,
                      repo_dir: str | Path | None = None,
                      config_settings_hash: str | None = None) -> dict:
    from polytrack import __version__
    out_dir = Path(output_directory)
    # Each video keeps its own copy of the config it ran with.
    config_copy = out_dir / "config_copy.yaml"
    video = Path(video_source)
    package_dir = _package_dir()
    sha, n_files = code_fingerprint(package_dir)
    summary = {
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "polytrack_version": __version__,
        **git_info(Path(repo_dir) if repo_dir else _repo_root(package_dir), package_dir),
        "code_sha256": sha,
        "code_files": n_files,
        "code_dir": str(package_dir),
        "python": platform.python_version(),
        "video": {"name": video.name,
                  "size_bytes": video.stat().st_size if video.exists() else None,
                  "sha256_first_16MB": _sha256(video, 16 << 20) if video.exists() else None},
        "config_copy_sha256": _sha256(config_copy) if config_copy.exists() else None,
        "config_settings_sha256": config_settings_hash,
        "models": {Path(m).name: _sha256(Path(m), 16 << 20) for m in (model_paths or []) if m},
        "stats": stats,
    }
    summary["flags"] = health_flags(stats)
    return summary


def write_run_summary(**kwargs) -> Path:
    summary = build_run_summary(**kwargs)
    # Not in "flags" (which describe the run itself): which code ran is
    # provenance, logged as a warning instead.
    for warning in code_flags(summary):
        LOGGER.warning(warning)
    path = Path(kwargs["output_directory"]) / SUMMARY_FILENAME
    # Written aside first: a full disk must not leave an empty file that looks
    # like a finished run.
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    (path.parent / INTERRUPTED_FILENAME).unlink(missing_ok=True)      # set when the run began
    return path


# ------------------------------------------------------------------ resume

INTERRUPTED_FILENAME = "INTERRUPTED"


def mark_interrupted(output_directory, detail: str) -> None:
    """Leave a marker saying this video's output is partial (stopped by Ctrl-C,
    the UI's Stop button or a SLURM time limit). Never raises."""
    try:
        (Path(output_directory) / INTERRUPTED_FILENAME).write_text(
            f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {detail}\n", encoding="utf-8")
    except OSError:
        pass


def output_is_finished(output_directory) -> bool:
    """True when a video's output folder holds a complete run. --skip-existing
    skips only these, so a video stopped part-way (for example by a cluster
    time limit) is redone when the batch is resubmitted.

    Complete: run_summary.json exists (written last) and there is no
    INTERRUPTED marker. Folders written before run_summary.json existed count
    as complete when their track plot (written at the end of a run) is there,
    so an older batch is never deleted by a resume."""
    out = Path(output_directory)
    if not out.is_dir() or (out / INTERRUPTED_FILENAME).exists():
        return False
    if (out / SUMMARY_FILENAME).exists():
        try:
            return isinstance(json.loads((out / SUMMARY_FILENAME).read_text(encoding="utf-8")), dict)
        except (OSError, ValueError):
            return False                 # cut off while being written
    return any(out.glob("*-track_plot.jpg"))


def read_summary(output_directory) -> dict:
    """The run_summary.json of an output folder; {} if missing or unreadable."""
    try:
        summary = json.loads((Path(output_directory) / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def output_is_complete(output_directory) -> bool:
    """True when the run finished and the whole video was read."""
    return (output_is_finished(output_directory)
            and stopped_early(read_summary(output_directory).get("stats") or {}) is None)
