"""
summary_compare.py
==================
Compare whole runs (a folder of per-video outputs each) through the
run_summary.json every video writes: summed counters, derived rates and the
tracking settings each run used. Answers "did this setting change how tracks
are born, lost or suppressed" without any labels; accuracy still needs
tools/transfer-style label matching or tools/evaluate_annotations.py.
"""

from __future__ import annotations

import json
from pathlib import Path

# (label, numerator key, denominator key) - rates are sums over all videos.
RATES = (
    ("wind mode share of frames", "wind_mode_frames", "frames_processed"),
    ("seconds per frame, total in tracker", "seconds_track", "frames_processed"),
    ("seconds per frame, detector", "seconds_dl", "frames_processed"),
    ("seconds per frame, recorder", "seconds_record", "frames_processed"),
    ("detector calls skipped for unverified-only (per frame)", "dl_skipped_unverified_only", "frames_processed"),
    ("slow frames per 10k frames", "slow_frames", "frames_processed", 10000),
    ("detector calls per frame", "dl_calls", "frames_processed"),
    ("wind episodes per 10k frames", "wind_episodes", "frames_processed", 10000),
    ("tracks saved per 10k frames", "tracks_saved", "frames_processed", 10000),
    ("verified share of saved tracks", "tracks_saved_verified", "tracks_saved"),
    ("motion candidates lost to the activity bar (share of expired)", "cand_lost_to_activity_bar_fgbg", "cand_expired_fgbg"),
    ("detector candidates lost to the activity bar (share of expired)", "cand_lost_to_activity_bar_dl", "cand_expired_dl"),
    ("candidates suppressed by the v6.1 radius (share of suppressed, motion)", "cand_suppressed_fgbg_by_v61_rule", "cand_suppressed_fgbg"),
    ("tracks born after extra hits (share, motion)", "tracks_born_fgbg_after_extra_hits", "tracks_born_fgbg"),
    ("weak-box fills per track-frame attempt", "lowconf_fills", "lowconf_fill_attempts"),
    ("wind fallback rescue rate", "wind_fallback_rescues", "wind_fallback_attempts"),
    ("blobs released by calm-cell wind rule (share of wind blobs)", "wind_local_blobs_released", ("wind_local_blobs_released", "wind_local_blobs_held")),
)


# Run-summary fields that say what produced a video's output (run_summary.py).
PROVENANCE_KEYS = ("polytrack_version", "git_commit", "code_sha256", "config_settings_sha256")

# Per-video extremes: the run value is the largest over videos, not the sum.
MAX_KEYS = {"slowest_frame_seconds", "peak_rss_mb", "wind_longest_episode_frames"}


def load_summaries(root: str | Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(root).glob("*/run_summary.json"))]


def aggregate(summaries: list[dict]) -> dict:
    """Sum every numeric counter across videos; keep the settings of the
    first video that has them and a count of videos whose settings differ."""
    totals: dict[str, float] = {}
    settings = None
    mixed = 0
    flags = 0
    worst = -1.0
    seen = {key: {} for key in PROVENANCE_KEYS}
    dirty = unknown_commit = 0
    for s in summaries:
        for key in PROVENANCE_KEYS:
            value = s.get(key)
            if value:
                seen[key][value] = seen[key].get(value, 0) + 1
        if s.get("git_dirty"):
            dirty += 1
        if "code_sha256" in s and s.get("git_commit") is None:
            unknown_commit += 1
        stats = s.get("stats", {})
        for key, value in stats.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if key in MAX_KEYS:
                totals[key] = max(totals.get(key, value), value)
            elif key != "slowest_frame_number":
                totals[key] = totals.get(key, 0) + value
        sec = stats.get("slowest_frame_seconds")
        if isinstance(sec, (int, float)) and sec > worst and "slowest_frame_number" in stats:
            # the frame number only means something next to its own video
            worst = sec
            totals["slowest_frame_number"] = stats["slowest_frame_number"]
        mine = stats.get("tracking_settings")
        if mine is not None:
            if settings is None:
                settings = mine
            elif mine != settings:
                mixed += 1
        flags += len(s.get("flags", []))
    return {"videos": len(summaries), "totals": totals, "settings": settings or {},
            "videos_with_other_settings": mixed, "flag_count": flags,
            "provenance": {"values": seen, "videos_dirty": dirty, "videos_unknown_commit": unknown_commit}}


def _rate(totals: dict, spec: tuple):
    num_key, den_key = spec[1], spec[2]
    scale = spec[3] if len(spec) > 3 else 1
    num = totals.get(num_key)
    den = sum(totals.get(k, 0) for k in den_key) if isinstance(den_key, tuple) else totals.get(den_key)
    if num is None or not den:
        return None
    return scale * num / den


def format_report(aggs: list[dict], names: list[str]) -> str:
    width = max(14, *(len(n) for n in names)) + 2
    out = []

    def row(label, values):
        out.append(f"{label:<68}" + "".join(f"{v:>{width}}" for v in values))

    row("", names)
    row("videos", [a["videos"] for a in aggs])
    row("health flags raised (all videos)", [a["flag_count"] for a in aggs])
    out.append("\n-- counters (summed over videos; " + ", ".join(sorted(MAX_KEYS))
               + " are the largest single video, slowest_frame_number is that frame)")
    keys = sorted({k for a in aggs for k in a["totals"]})
    for key in keys:
        vals = [a["totals"].get(key) for a in aggs]
        row(key, ["-" if v is None else (f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}") for v in vals])
    out.append("\n-- rates")
    for spec in RATES:
        vals = [_rate(a["totals"], spec) for a in aggs]
        if all(v is None for v in vals):
            continue
        row(spec[0], ["-" if v is None else f"{v:.3f}" for v in vals])
    out.append("\n-- provenance (what produced the videos of each run)")
    for label, key in (("distinct polytrack versions", "polytrack_version"),
                       ("distinct git commits", "git_commit"),
                       ("distinct code versions (code_sha256)", "code_sha256"),
                       ("distinct settings (config_settings_sha256)", "config_settings_sha256")):
        row(label, [len(a["provenance"]["values"][key]) if a["provenance"]["values"][key] else "-" for a in aggs])
    row("videos run on uncommitted code", [a["provenance"]["videos_dirty"] for a in aggs])
    row("videos with no git commit recorded", [a["provenance"]["videos_unknown_commit"] for a in aggs])
    out.append("\n-- tracking settings (first video of each run)")
    setting_keys = sorted({k for a in aggs for k in a["settings"]})
    for key in setting_keys:
        vals = [a["settings"].get(key, "-") for a in aggs]
        marker = "" if len({str(v) for v in vals}) == 1 else "   <- differs"
        row(key, [str(v) for v in vals])
        if marker:
            out[-1] += marker
    for n, a in zip(names, aggs):
        for key, what in (("code_sha256", "code versions"), ("config_settings_sha256", "config settings")):
            counts = a["provenance"]["values"][key]
            if len(counts) > 1:
                detail = ", ".join(f"{v} x{c}" for v, c in sorted(counts.items(), key=lambda kv: -kv[1]))
                out.append(f"WARNING: '{n}' mixes {len(counts)} {what} ({key}: {detail})")
        if a["provenance"]["videos_dirty"]:
            out.append(f"WARNING: {a['provenance']['videos_dirty']} video(s) in '{n}' ran on uncommitted code")
        if a["videos_with_other_settings"]:
            out.append(f"WARNING: {a['videos_with_other_settings']} video(s) in '{n}' used different tracking settings than its first video")
    return "\n".join(out)


def compare_roots(roots: list[str], names: list[str] | None = None) -> str:
    names = names or [Path(r).name for r in roots]
    return format_report([aggregate(load_summaries(r)) for r in roots], names)
