"""
compare.py
==========
Side-by-side comparison of two runs of the same video (for example v5.2 and
v6.0, or one config against another), without any ground truth.

summarise_run reads what a run left on disk: the saved tracks, the
verification info, and run_summary.json when present. compare_runs adds
the agreement between the two runs' paths, computed with the MOT evaluator
treating run A as the reference. That is agreement, not accuracy: where the
runs differ, this says where to look, not which one is right.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from polytrack.validation.discovery import discover_verification_rows
from polytrack.validation.mot import evaluate_tracking, load_polytrack_dir


def summarise_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    rows = discover_verification_rows(run_dir)
    lengths = [r["track_length"] for r in rows if r.get("track_length") is not None]
    out = {
        "tracks": len(rows),
        "verified": sum(1 for r in rows if r.get("verified")),
        "median_track_length": statistics.median(lengths) if lengths else None,
        "detected_frames": sum(r["detected_frames"] for r in rows if r.get("detected_frames") is not None),
        "dl_attempts": sum(r.get("dl_attempts") or 0 for r in rows),
        "dl_hits": sum(r.get("dl_hits") or 0 for r in rows),
    }
    summary = run_dir / "run_summary.json"
    if summary.exists():
        stats = json.loads(summary.read_text()).get("stats", {})
        for key in ("frames_processed", "dl_calls", "wind_mode_frames", "duration_seconds"):
            if key in stats:
                out[key] = stats[key]
        frames = stats.get("frames_processed") or 0
        if frames and "dl_calls" in stats:
            out["dl_calls_per_1000_frames"] = round(1000.0 * stats["dl_calls"] / frames, 1)
    return out


def compare_runs(run_a: str | Path, run_b: str | Path, match_distance: float = 15.0) -> dict:
    a, b = summarise_run(run_a), summarise_run(run_b)
    delta = {k: (b[k] - a[k]) for k in a
             if k in b and isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))}
    agreement = evaluate_tracking(load_polytrack_dir(run_a), load_polytrack_dir(run_b), match_distance)
    return {"a": a, "b": b, "delta_b_minus_a": delta,
            "agreement": {k: agreement[k] for k in
                          ("recall", "precision", "idf1", "id_switches", "fragmentations", "gt_tracks", "pred_tracks")}}


def format_report(result: dict, name_a: str = "A", name_b: str = "B") -> str:
    keys = list(result["a"]) + [k for k in result["b"] if k not in result["a"]]
    lines = [f"{'':28}{name_a:>14}{name_b:>14}{'change':>12}"]
    for k in keys:
        va, vb = result["a"].get(k), result["b"].get(k)
        d = result["delta_b_minus_a"].get(k)
        fmt = lambda v: "-" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))
        lines.append(f"{k:28}{fmt(va):>14}{fmt(vb):>14}{fmt(d) if d is not None else '':>12}")
    ag = result["agreement"]
    lines.append("")
    lines.append(f"Path agreement ({name_a} as reference): "
                 f"{name_b} covers {ag['recall']:.0%} of {name_a}'s points, " if ag["recall"] is not None else
                 f"Path agreement: {name_a} has no tracks. ")
    if ag["recall"] is not None and ag["precision"] is not None:
        lines[-1] += f"{ag['precision']:.0%} of {name_b}'s points match {name_a}; IDF1 {ag['idf1']:.2f}, " \
                     f"{ag['id_switches']} identity switches, {ag['fragmentations']} fragmentations."
    return "\n".join(lines)
