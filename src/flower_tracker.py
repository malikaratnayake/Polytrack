"""
flower_tracker.py
=================
Flower detection and frame-to-frame tracking for Polytrack.

Classes
-------
DL_Flower_Detector
    Wraps an Ultralytics YOLO model (any architecture the installed
    ultralytics package supports, e.g. YOLOv8 through YOLO26 - the
    checkpoint's architecture is auto-detected on load) to detect flower
    bounding boxes and convert them to circle representations (centre +
    radius) for compact tracking. Multiple flower classes are supported
    end-to-end: config.classes/config.labels may list more than one
    species, and detections keep their class id through merging,
    tracking, and recording.

FlowerTracker
    Combines DL_Flower_Detector with TrackingMethods to associate detected
    flowers across frames using the Hungarian algorithm.
"""

import numpy as np
from ultralytics import YOLO
import math
from tracking_methods import TrackingMethods
import logging

LOGGER = logging.getLogger()

# Fallback match distance (px) used only until a flower has its own
# last-known radius on record (see FlowerTracker._build_flower_gate_vector).
# Flowers can drift meaningfully between infrequent re-detection cycles
# (wind, solar tracking over a day), so the real gate is now
# radius-scaled and configurable rather than this fixed value.
_FLOWER_MATCH_DISTANCE_PX: int = 10


def load_yolo_annotations(annotation_file: str, frame_width: int, frame_height: int) -> np.ndarray:
    """
    Read a YOLO-format annotation .txt file (rows of ``class cx cy w h``,
    optionally followed by a trailing confidence, all normalized to [0,1])
    and return an (N, 6) array ``[xmin, ymin, xmax, ymax, class, confidence]``
    in pixel coordinates - the same shape produced by
    DL_Flower_Detector._decode_flower_detections. Rows that are malformed or
    fall outside [0,1] are skipped with a warning. Confidence defaults to 1.0
    when not present in the row.
    """
    detections = []

    try:
        with open(annotation_file, "r") as f:
            lines = f.readlines()
    except (FileNotFoundError, OSError) as exc:
        LOGGER.error(f"Could not read annotation file {annotation_file}: {exc}")
        return np.zeros((0, 6))

    for line_num, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue

        tokens = stripped.split()
        if len(tokens) not in (5, 6):
            LOGGER.warning(f"Skipping malformed annotation row {line_num} in {annotation_file}: '{stripped}'")
            continue

        try:
            values = [float(t) for t in tokens]
        except ValueError:
            LOGGER.warning(f"Skipping non-numeric annotation row {line_num} in {annotation_file}: '{stripped}'")
            continue

        cls, cx, cy, w, h = values[:5]
        confidence = values[5] if len(values) == 6 else 1.0

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and w > 0.0 and h > 0.0):
            LOGGER.warning(f"Skipping out-of-range annotation row {line_num} in {annotation_file}: '{stripped}'")
            continue

        xmin = (cx - w / 2.0) * frame_width
        xmax = (cx + w / 2.0) * frame_width
        ymin = (cy - h / 2.0) * frame_height
        ymax = (cy + h / 2.0) * frame_height

        xmin = max(0.0, min(xmin, frame_width))
        xmax = max(0.0, min(xmax, frame_width))
        ymin = max(0.0, min(ymin, frame_height))
        ymax = max(0.0, min(ymax, frame_height))

        detections.append([xmin, ymin, xmax, ymax, cls, confidence])

    if not detections:
        return np.zeros((0, 6))

    return np.array(detections, dtype=float)


class DL_Flower_Detector():
    """
    Ultralytics YOLO-based detector that returns flower positions as
    (cx, cy, radius, class, confidence). Works with any YOLO checkpoint the
    installed ultralytics package can load (YOLOv8-YOLO26); the class name
    passed to the ultralytics YOLO() constructor doesn't change across
    architectures, so no version-specific handling is needed here.

    After raw YOLO inference, overlapping bounding boxes of the *same
    class* are merged (see _merge_overlaps) and each merged box is
    converted to a minimum-enclosing circle so that downstream tracking
    only needs to deal with a single scalar radius per flower. Overlapping
    boxes from different flower classes are kept separate.
    """

    def __init__(self,
                flower_detector: str,
                flower_iou_threshold: float,
                flower_detection_confidence: float,
                flower_classes: np.ndarray,
                flower_image_size: list | None,
                device: str,
                use_fp16: bool,
                position_source: str = "detection",
                annotation_file: str | None = None) -> None:
        self.device = device
        self.position_source = position_source
        self.annotation_file = annotation_file
        self._annotation_cache = None

        if self.position_source == "annotation":
            # Manual annotations replace the model; skip loading YOLO entirely.
            self.flower_detector = None
        else:
            self.flower_detector = YOLO(flower_detector)
            self.flower_detector.to(self.device)

        self.flower_iou_threshold = flower_iou_threshold
        self.flower_detection_confidence = flower_detection_confidence
        self.flower_classes = flower_classes
        self.flower_image_size = flower_image_size
        self.use_fp16 = bool(use_fp16) and str(self.device).startswith("cuda")

        return None
    
    def _decode_flower_detections(self, 
                           _results: np.ndarray) -> np.ndarray:
        
        # Extract the classes, confidence scores, and bounding boxes from the results
        _results_cpu = _results[0].boxes.cpu()
        classes = _results_cpu.cls
        conf = _results_cpu.conf
        boxes = _results_cpu.xyxy

        # Create array in the format [xmin, ymin, xmax, ymax, class, confidence]
        detections = np.zeros((len(classes), 6))
        detections[:, 0] = boxes[:, 0]
        detections[:, 1] = boxes[:, 1]
        detections[:, 2] = boxes[:, 2]
        detections[:, 3] = boxes[:, 3]
        detections[:, 4] = classes
        detections[:, 5] = conf

        return detections

    def _overlap_ratio_xyxy(self, a: np.ndarray, b: np.ndarray) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter = inter_w * inter_h
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        min_area = min(area_a, area_b)
        if min_area <= 0.0:
            return 0.0
        return inter / min_area

    def _merge_overlaps(self, detections: np.ndarray, overlap_thresh: float) -> np.ndarray:
        if detections.size == 0:
            return detections
        merged = detections.astype(float).tolist()
        changed = True
        while changed:
            changed = False
            new_merged = []
            while merged:
                base = merged.pop(0)
                bx1, by1, bx2, by2, bclass, bconf = base
                i = 0
                while i < len(merged):
                    other = merged[i]
                    # Only merge boxes of the same class - with multiple flower
                    # species, two overlapping detections of different species
                    # (e.g. one flower growing through another) must stay separate
                    # rather than collapsing into a single mixed-species blob.
                    same_class = int(round(bclass)) == int(round(other[4]))
                    if same_class and self._overlap_ratio_xyxy(np.array(base[:4]), np.array(other[:4])) >= overlap_thresh:
                        bx1 = min(bx1, other[0])
                        by1 = min(by1, other[1])
                        bx2 = max(bx2, other[2])
                        by2 = max(by2, other[3])
                        if other[5] > bconf:
                            bclass = other[4]
                            bconf = other[5]
                        base = [bx1, by1, bx2, by2, bclass, bconf]
                        merged.pop(i)
                        changed = True
                    else:
                        i += 1
                new_merged.append(base)
            merged = new_merged
        return np.array(merged, dtype=float)
    
    def _calculate_cog(self,
                        _results: np.ndarray,
                        merge_overlaps: bool = True) -> np.ndarray:

        _flower_detection = np.zeros(shape=(0,5))
        if merge_overlaps:
            overlap_thresh = max(0.0, 1.0 - self.flower_iou_threshold)
            _results = self._merge_overlaps(_results, overlap_thresh)

        for result in _results:
            min_x = result[0]
            min_y = result[1]
            max_x = result[2]
            max_y = result[3]

            # Calculate center of the minimum enclosing circle
            cx = (min_x + max_x) / 2
            cy = (min_y + max_y) / 2
    
            # Calculate radius of the minimum enclosing circle
            dx = max_x - cx
            dy = max_y - cy
            radius = math.sqrt(dx**2 + dy**2) / 2

            _flower_detection = np.vstack([_flower_detection,(cx, cy, radius, result[4], result[5])])

        return _flower_detection
        
    

    def run_flower_detector(self,
                        frame: np.ndarray) -> np.ndarray:
        if self.position_source == "annotation":
            return self._run_annotation_source(frame)

        predict_kwargs = {
            "source": frame,
            "conf": self.flower_detection_confidence,
            "show": False,
            "verbose": False,
            "iou": self.flower_iou_threshold,
            "classes": self.flower_classes,
            "half": self.use_fp16,
            "device": self.device,
        }
        if self.flower_image_size and len(self.flower_image_size) >= 2:
            # Config stores [width, height]; Ultralytics expects (height, width).
            predict_kwargs["imgsz"] = (self.flower_image_size[1], self.flower_image_size[0])

        results = self.flower_detector.predict(**predict_kwargs)

        detections = self._decode_flower_detections(results)
        processed_detections = self._calculate_cog(detections)

        return processed_detections

    def _run_annotation_source(self, frame: np.ndarray) -> np.ndarray:
        # Annotations are static per video; parse once per run and cache.
        if self._annotation_cache is None:
            if not self.annotation_file:
                LOGGER.error("position_source is 'annotation' but no annotation_file was resolved for this video.")
                self._annotation_cache = np.zeros((0, 6))
            else:
                frame_height, frame_width = frame.shape[:2]
                self._annotation_cache = load_yolo_annotations(self.annotation_file, frame_width, frame_height)

        # Manual annotations are trusted as-is; do not merge overlapping boxes
        # the way YOLO detections are (each annotated row is a distinct flower).
        return self._calculate_cog(self._annotation_cache, merge_overlaps=False)
    

class FlowerTracker(DL_Flower_Detector, TrackingMethods):

    def __init__(self,
                config: dict,
                device: str,
                annotation_file: str | None = None) -> None:

        TrackingMethods.__init__(self,
                                 prediction_method = config.prediction_method)

        DL_Flower_Detector.__init__(self,
                             flower_detector = config.detector_properties.model,
                             flower_iou_threshold = config.detector_properties.iou_threshold,
                             flower_detection_confidence = config.detector_properties.detection_confidence,
                             flower_classes = config.classes,
                             flower_image_size = getattr(config.detector_properties, "image_size", None),
                             device=device,
                             use_fp16 = getattr(config.detector_properties, "use_fp16", False),
                             position_source = getattr(config, "position_source", "detection"),
                             annotation_file = annotation_file)

        self.flower_predictions = []

        # Per-flower last-known radius, used to scale the association gate
        # (see _build_flower_gate_vector) - a bigger flower can tolerate
        # more apparent drift between re-detections before ambiguity with a
        # neighbouring flower becomes a concern. Populated as flowers are
        # associated; a brand-new flower (no radius on record yet) falls
        # back to match_distance alone.
        self.last_known_radius: dict[int, float] = {}
        self.flower_match_distance = getattr(config, "match_distance", float(_FLOWER_MATCH_DISTANCE_PX) * 4)
        self.flower_match_radius_scale = getattr(config, "match_radius_scale", 2.0)

        return None

    def run_flower_tracker(self,
                    frame: np.ndarray,
                    flower_predictions: np.ndarray) -> np.ndarray:
        
        self.flower_predictions = flower_predictions

        dl_flower_detections = self.run_flower_detector(frame)

        associated_flower_detections, missing_flowers, new_flower_detections= self.process_flower_detections(dl_flower_detections, self.flower_predictions)

        return associated_flower_detections, missing_flowers, new_flower_detections

             
    def _build_flower_gate_vector(self, predictions: np.ndarray) -> np.ndarray:
        """
        Per-flower association gate: max(flower_match_distance,
        flower_match_radius_scale x last-known radius). A flower with no
        recorded radius yet (brand new) falls back to flower_match_distance
        alone.
        """
        if len(predictions) == 0:
            return np.zeros(0)
        # Defensive: TrackingMethods.predict_next() returns a plain Python
        # list (not an ndarray), and main.py seeds flower_predictions as []
        # before the first detection cycle - both reach here as a list.
        predictions = np.asarray(predictions, dtype=float)
        gates = np.empty(len(predictions))
        for i in range(len(predictions)):
            flower_id = int(predictions[i, 0])
            radius = self.last_known_radius.get(flower_id, 0.0)
            gates[i] = max(self.flower_match_distance, self.flower_match_radius_scale * radius)
        return gates

    def process_flower_detections(self,
                            detections: np.array,
                            predictions: np.array) -> tuple:
        """
        Associate raw flower detections with existing predictions.

        Each prediction gets its own gate (see _build_flower_gate_vector) -
        a detection within that flower's gate is treated as a match; the
        rest are treated as new flowers.

        Args:
            detections:  Shape (N, 5) – [cx, cy, radius, class, confidence].
            predictions: Shape (M, 5) – [flower_id, cx, cy, cx_prev, cy_prev].

        Returns:
            (associated_flower_detections, missing_flowers, new_flower_detections)
        """
        # predict_next() returns a plain Python list (see TrackingMethods),
        # and flower_predictions starts as [] in main.py before the first
        # detection cycle - normalize once here so every array-style access
        # below (and in _build_flower_gate_vector) is safe either way.
        predictions = np.asarray(predictions, dtype=float) if not isinstance(predictions, np.ndarray) else predictions

        unassociated_array_length = 5

        missing_flowers = []
        new_flower_detections = np.zeros(shape=(0,unassociated_array_length))
        associated_flower_detections = np.zeros(shape=(0,6))

        gate_vector = self._build_flower_gate_vector(predictions)
        assignments = self.hungarian_assignment(detections=detections, predictions=predictions, cost_threshold=gate_vector)
        assigned_det_indices = [a[0] for a in assignments]
        assigned_pred_indices = [a[1] for a in assignments]

        for det_idx, pred_idx in assignments:
            _center_x, _center_y, _radius, _species, _confidence = self.decode_detections(detections, det_idx)
            flower_id = int(predictions[pred_idx][0])
            associated_flower_detections = np.vstack([
                associated_flower_detections,
                (flower_id, _center_x, _center_y, _radius, _species, _confidence),
            ])
            self.last_known_radius[flower_id] = _radius

        if len(detections) > 0:
            unassociated_indices = np.setdiff1d(np.arange(len(detections)), assigned_det_indices)
            for det_idx in unassociated_indices:
                new_flower_detections = np.vstack([new_flower_detections, detections[det_idx]])

        if len(predictions) > 0:
            missing_pred_indices = np.setdiff1d(np.arange(len(predictions)), assigned_pred_indices)
            for pred_idx in missing_pred_indices:
                missing_flowers.append(predictions[pred_idx][0])


        return associated_flower_detections, missing_flowers, new_flower_detections

    def decode_detections(self,
                          detections: np.ndarray, 
                          flower_num: int):
        
        _center_x = int(detections[flower_num][0])
        _center_y = int(detections[flower_num][1])
        _radius = int(detections[flower_num][2])
        _species = detections[flower_num][3]
        _confidence = detections[flower_num][4]

        return _center_x, _center_y, _radius, _species, _confidence
    
  
