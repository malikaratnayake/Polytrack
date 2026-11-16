"""
calibrate.py
============
Propose scale-dependent settings from what the detector actually sees in a
video (report item 10; tuning-plan item 7).

Given the boxes the DL detector finds on a sample of frames, and how far
those insects move between consecutive frames, derive:

  reference_width   the frame width this calibration describes
  min_blob_area     below the smallest confident insect
  max_blob_area     above the largest
  jump_distance     the per-frame reach needed to follow a fast insect
  body_length_px    median box length - the natural unit for distances

Pure functions here; tools/calibrate.py supplies the boxes by running the
configured model over sampled frames. The proposals are starting points
taken from percentiles, not a substitute for looking at a run.
"""

from __future__ import annotations

import numpy as np


def nearest_displacements(prev_centres: np.ndarray, centres: np.ndarray, max_distance: float) -> list[float]:
    """For each centre in the later frame, the distance to the nearest centre
    in the earlier frame, if within max_distance. Insects that appeared or
    left between the frames fall outside it and are ignored."""
    if len(prev_centres) == 0 or len(centres) == 0:
        return []
    d = np.hypot(centres[:, None, 0] - prev_centres[None, :, 0],
                 centres[:, None, 1] - prev_centres[None, :, 1]).min(axis=1)
    return [float(v) for v in d if v <= max_distance]


def propose_settings(box_widths, box_heights, displacements, frame_width: int, min_samples: int = 30) -> dict:
    w = np.asarray(box_widths, dtype=float)
    h = np.asarray(box_heights, dtype=float)
    if len(w) < min_samples:
        return {"ok": False,
                "reason": f"only {len(w)} detections on the sampled frames (need {min_samples}); "
                          "sample more frames or lower the detector confidence",
                "samples": int(len(w))}
    areas = w * h
    length = np.maximum(w, h)
    p = lambda a, q: float(np.percentile(a, q))
    proposal = {
        "ok": True,
        "samples": int(len(w)),
        "reference_width": int(frame_width),
        "min_blob_area": max(1, int(0.5 * p(areas, 5))),
        "max_blob_area": int(2.0 * p(areas, 99)),
        "body_length_px": round(p(length, 50), 1),
        "body_length_range_px": [round(p(length, 5), 1), round(p(length, 95), 1)],
    }
    d = np.asarray(displacements, dtype=float)
    if len(d) >= min_samples:
        proposal["jump_distance"] = [max(5, int(1.5 * p(d, 95)))] * 2
        proposal["displacement_p95_px_per_frame"] = round(p(d, 95), 1)
    else:
        proposal["jump_distance"] = None
        proposal["jump_distance_note"] = (
            f"only {len(d)} insect movements seen between sampled frames; "
            "leave jump_distance as it is or sample more consecutive frame pairs")
    return proposal


def as_yaml_block(proposal: dict) -> str:
    """A paste-ready insect_tracking block for the proposal."""
    if not proposal.get("ok"):
        return f"# calibration failed: {proposal.get('reason')}\n"
    lines = ["insect_tracking:",
             f"  reference_width: {proposal['reference_width']}",
             f"  min_blob_area: {proposal['min_blob_area']}",
             f"  max_blob_area: {proposal['max_blob_area']}"]
    if proposal.get("jump_distance"):
        lines.append(f"  jump_distance: {proposal['jump_distance']}")
    lines.append(f"# median insect length: {proposal['body_length_px']} px "
                 f"(5th-95th percentile {proposal['body_length_range_px'][0]}-{proposal['body_length_range_px'][1]} px)")
    return "\n".join(lines) + "\n"
