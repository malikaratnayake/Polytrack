"""
video_check.py
==============
Pre-flight integrity check for one video (report item 13). A file can open
and play its first frames yet be cut short, or report more frames than it
holds; such a video wastes a cluster slot and, if it hangs a decoder, stalls
a run with no output. check_video() answers cheaply, before tracking:

    ok        False when the first frame cannot be read (nothing to track)
    issues    plain-language problems, e.g. "the last frame cannot be read"
    frames / fps / width / height   as the container reports them

It opens the file, reads the first frame, then seeks to the last reported
frame (and a short way before it) and reads that. Seeking is container
dependent and can be inexact, so a failed tail read is a warning, never
proof by itself.
"""

from __future__ import annotations

from pathlib import Path

import cv2


def check_video(path: str | Path) -> dict:
    path = Path(path)
    result = {"path": str(path), "ok": False, "issues": [], "frames": 0, "fps": 0.0,
              "width": 0, "height": 0, "size_bytes": None}
    if not path.exists():
        result["issues"].append("the file does not exist")
        return result
    result["size_bytes"] = path.stat().st_size
    if result["size_bytes"] == 0:
        result["issues"].append("the file is empty")
        return result
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            result["issues"].append("the video cannot be opened (damaged or unsupported codec)")
            return result
        ok, frame = cap.read()
        if not ok or frame is None:
            result["issues"].append("the first frame cannot be read")
            return result
        result["ok"] = True
        result["frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        result["fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        result["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or frame.shape[1]
        result["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or frame.shape[0]
        if result["fps"] <= 0:
            result["issues"].append("the frame rate is not reported")
        if result["frames"] <= 1:
            result["issues"].append("the frame count is not reported (cannot show progress or check the end)")
            return result
        for back in (1, 30):
            target = result["frames"] - back
            if target <= 0:
                continue
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                result["issues"].append(f"cannot seek to frame {target} near the end")
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                result["issues"].append(
                    f"frame {target} of {result['frames']} cannot be read: the file may be cut short")
                break
    finally:
        cap.release()
    return result


def summarise(results: list[dict]) -> str:
    lines = []
    for r in results:
        status = "OK " if r["ok"] and not r["issues"] else ("WARN" if r["ok"] else "FAIL")
        detail = "; ".join(r["issues"]) if r["issues"] else (
            f"{r['width']}x{r['height']} @ {r['fps']:.1f} fps, {r['frames']} frames")
        lines.append(f"{status}  {Path(r['path']).name}  {detail}")
    bad = sum(1 for r in results if not r["ok"])
    warn = sum(1 for r in results if r["ok"] and r["issues"])
    lines.append(f"\n{len(results)} videos: {len(results) - bad - warn} fine, {warn} with warnings, {bad} unreadable")
    return "\n".join(lines)
