#!/usr/bin/env python
"""
Propose reference_width, blob-area limits and jump distance for a video, from
what the configured DL model detects on sampled frames.

    python tools/calibrate.py --config my_config.yaml [--video clip.mp4] [--pairs 40] [--device cpu]

Samples --pairs pairs of consecutive frames (t and t+1) spread evenly through
the video, runs the detector on both, and prints a paste-ready insect_tracking block. Needs the
DL model from the config; does not write any file.
"""
import argparse

import cv2
import numpy as np
import yaml

from polytrack.calibrate import as_yaml_block, nearest_displacements, propose_settings
from polytrack.detection_backends import load_detector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--video", help="defaults to directories.source (first file if a folder)")
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    insect = cfg["insect_tracking"]
    dl = insect["detector_properties"]["dl_detection"]
    video = args.video or cfg["directories"]["source"]
    if not video.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        import glob
        import os
        video = sorted(glob.glob(os.path.join(video, "*.mp4")) + glob.glob(os.path.join(video, "*.avi")))[0]

    detector = load_detector(dl["model"], device=args.device, architecture=dl.get("architecture", "auto"),
                             class_id_offset=dl.get("class_id_offset", 0))
    conf = min(dl["detection_confidence"]) if isinstance(dl["detection_confidence"], list) else dl["detection_confidence"]

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    widths, heights, moves = [], [], []
    for start in np.linspace(0, max(0, total - 2), args.pairs).astype(int):
        centres = []
        for offset in (0, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start) + offset)
            ok, frame = cap.read()
            if not ok:
                break
            boxes = detector.predict(frame, confidence=conf, classes=insect.get("classes"),
                                     image_size=dl.get("image_size"))
            boxes = np.asarray(boxes).reshape(-1, 6)
            centres.append(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
            if offset == 0:
                widths += list(abs(boxes[:, 2] - boxes[:, 0]))
                heights += list(abs(boxes[:, 3] - boxes[:, 1]))
        if len(centres) == 2:
            moves += nearest_displacements(centres[0], centres[1], max_distance=0.25 * width)
    cap.release()

    print(as_yaml_block(propose_settings(widths, heights, moves, width)))


if __name__ == "__main__":
    main()
