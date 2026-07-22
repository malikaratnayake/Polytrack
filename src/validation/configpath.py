"""
configpath.py
=============
Nested get/set for the YAML-loaded config dict (supports list indices via
integer path segments, e.g. ["insect_tracking", "detector_properties",
"dl_detection", "detection_confidence", 0]).

Factored out of polytrack_ui.py so stdlib-only consumers (feedback.py, and
anything under tools/) can read config paths without importing Qt. Kept
free of any Polytrack-specific keys - it's pure dict/list traversal.
"""

from __future__ import annotations


def get_path(d, path):
    cur = d
    for k in path:
        if isinstance(k, int):
            if isinstance(cur, list) and 0 <= k < len(cur):
                cur = cur[k]
            else:
                return None
        else:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return None
    return cur


def set_path(d, path, value):
    cur = d
    for i, k in enumerate(path[:-1]):
        nxt = path[i + 1]
        if isinstance(k, int):
            while len(cur) <= k:
                cur.append([] if isinstance(nxt, int) else {})
            cur = cur[k]
        else:
            if not isinstance(cur.get(k), (dict, list)):
                cur[k] = [] if isinstance(nxt, int) else {}
            cur = cur[k]
    last = path[-1]
    if isinstance(last, int):
        while len(cur) <= last:
            cur.append(None)
        cur[last] = value
    else:
        cur[last] = value
