"""Flower track storage and insect-flower visit recording.

``FlowerRecorder`` keeps each flower's position history, writes it to CSV,
computes flower-coverage statistics for the output directory, and records
which insects were on which flowers in each frame.
"""

import numpy as np
import os
import logging
import math

LOGGER = logging.getLogger()


class FlowerRecorder():
    """
    Records flower detections and computes visitation events.

    Flower tracks are stored in ``self.flower_tracks`` as a list of
    ``[flower_id, species, [[frame, cx, cy, radius], ...]]`` entries.
    """

    def _find_flower_position(self, flower_id: int) -> int | None:
        """
        Return the list index of *flower_id* inside ``self.flower_tracks``,
        or ``None`` with a warning if the flower is not found.

        This helper replaces the unsafe ``int(next(..., None))`` pattern
        which raises ``TypeError`` when the flower ID is not present.
        """
        for i, record in enumerate(self.flower_tracks):
            if record[0] == flower_id:
                return i
        LOGGER.warning(f"Flower ID {flower_id} not found in flower_tracks.")
        return None

    def __init__(self,
                    config: dict,
                    directory_config: dict,
                    video_resolution: tuple[int, int] | None = None,
                    framerate: float | None = None) -> None:

        self.flower_tracks = []

        self.output_directory = directory_config.output
        self.flower_border = config.border_extension
        self.last_update_frame = 0
        self.last_recorded_flower_positions = []
        self.flowers_list = []
        detector_props = getattr(config, "detector_properties", None)
        self.iou_threshold = getattr(detector_props, "iou_threshold", 0.0) if detector_props is not None else 0.0
        self.frame_width = None
        self.frame_height = None
        if video_resolution is not None:
            self.frame_width, self.frame_height = video_resolution
        self.last_union_area = None
        self.last_union_ratio = None

        # Flowers can drift meaningfully between re-detection cycles (wind,
        # solar tracking over a day) but a single detection's box can also
        # jitter frame-to-frame (partial occlusion by an insect, lighting).
        # flower_smoothed holds the EMA-smoothed (x, y, radius) actually
        # used for visit detection and display; flower_tracks keeps the raw
        # per-detection history for diagnostics/export as before.
        # alpha adapts to the elapsed time since a flower's last update via
        # a half-life: short gaps barely move the smoothed position (damps
        # jitter); long gaps let the new observation dominate (real drift
        # is trusted), so the same setting works regardless of how often
        # flower detection actually runs (detection_interval).
        self.flower_smoothed: dict[int, dict] = {}
        self.fps = float(framerate) if framerate else 30.0
        self.flower_smoothing_half_life_seconds = getattr(config, "flower_smoothing_half_life_seconds", 60.0)

        # Visit dwell-time + hysteresis state machine, keyed by insect id.
        # open_threshold: consecutive in-radius frames required before a
        # visit is confirmed (and the frames already spent building that
        # streak are backfilled) - kills single-frame jitter/interpolation
        # false positives. close_threshold: consecutive out-of-radius
        # frames required before an ongoing visit is considered over -
        # bridges brief boundary jitter instead of fragmenting one real
        # visit into several. Both configured in seconds (fps-normalized)
        # so the same defaults are meaningful across species/framerates;
        # either can be set to 0 to reproduce the old single-frame behaviour.
        self.visit_state: dict[int, dict] = {}
        dwell_open_seconds = getattr(config, "visit_dwell_open_seconds", 0.3)
        dwell_close_seconds = getattr(config, "visit_dwell_close_seconds", 0.5)
        self.visit_open_threshold_frames = max(1, round(dwell_open_seconds * self.fps))
        self.visit_close_threshold_frames = max(1, round(dwell_close_seconds * self.fps))

        return None
    
    def record_flowers(self,
                     mapped_frame_num: int, 
                     associated_flower_detections: np.ndarray, 
                     missing_flowers: np.ndarray, 
                    new_flower_detections:np.ndarray) -> np.ndarray:
        
        self.record_flower_detections(mapped_frame_num, associated_flower_detections, missing_flowers, new_flower_detections)

        flower_detections_for_predictions = self.get_flower_positions_for_predictions(mapped_frame_num)

        self.last_recorded_flower_positions = self.get_last_recorded_flower_positions()
        self._update_union_area_ratio()
        
        return flower_detections_for_predictions, self.last_recorded_flower_positions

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

    def _merge_overlaps(self, boxes: np.ndarray, overlap_thresh: float) -> np.ndarray:
        if boxes.size == 0:
            return boxes
        merged = boxes.astype(float).tolist()
        changed = True
        while changed:
            changed = False
            new_merged = []
            while merged:
                base = merged.pop(0)
                bx1, by1, bx2, by2 = base
                i = 0
                while i < len(merged):
                    other = merged[i]
                    if self._overlap_ratio_xyxy(np.array(base), np.array(other)) >= overlap_thresh:
                        bx1 = min(bx1, other[0])
                        by1 = min(by1, other[1])
                        bx2 = max(bx2, other[2])
                        by2 = max(by2, other[3])
                        base = [bx1, by1, bx2, by2]
                        merged.pop(i)
                        changed = True
                    else:
                        i += 1
                new_merged.append(base)
            merged = new_merged
        return np.array(merged, dtype=float)

    def _clip_boxes_to_frame(self, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
        if boxes.size == 0:
            return boxes
        clipped = boxes.astype(float).copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(width))
        clipped[:, 2] = np.clip(clipped[:, 2], 0.0, float(width))
        clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(height))
        clipped[:, 3] = np.clip(clipped[:, 3], 0.0, float(height))
        valid = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
        return clipped[valid]

    def _union_area_xyxy(self, boxes: np.ndarray) -> float:
        if boxes.size == 0:
            return 0.0
        x_coords = np.unique(np.concatenate([boxes[:, 0], boxes[:, 2]]))
        x_coords.sort()
        area = 0.0
        for i in range(len(x_coords) - 1):
            x_left = x_coords[i]
            x_right = x_coords[i + 1]
            width = x_right - x_left
            if width <= 0.0:
                continue
            mask = (boxes[:, 0] < x_right) & (boxes[:, 2] > x_left)
            if not np.any(mask):
                continue
            y_intervals = boxes[mask][:, [1, 3]]
            y_intervals = y_intervals[np.argsort(y_intervals[:, 0])]
            current_start, current_end = y_intervals[0]
            y_total = 0.0
            for y1, y2 in y_intervals[1:]:
                if y1 <= current_end:
                    current_end = max(current_end, y2)
                else:
                    y_total += max(0.0, current_end - current_start)
                    current_start, current_end = y1, y2
            y_total += max(0.0, current_end - current_start)
            area += width * y_total
        return area

    def _flower_positions_to_boxes(self) -> np.ndarray:
        if len(self.last_recorded_flower_positions) == 0:
            return np.empty((0, 4), dtype=float)
        boxes = []
        for flower in self.last_recorded_flower_positions:
            cx = float(flower[1])
            cy = float(flower[2])
            radius = float(flower[3])
            x1 = cx - radius
            y1 = cy - radius
            x2 = cx + radius
            y2 = cy + radius
            boxes.append([x1, y1, x2, y2])
        return np.array(boxes, dtype=float)

    def _flower_tracks_to_boxes(self, use_padding: bool = False) -> np.ndarray:
        if len(self.flower_tracks) == 0:
            return np.empty((0, 4), dtype=float)
        boxes = []
        for flower in self.flower_tracks:
            smoothed = self.flower_smoothed.get(flower[0])
            if smoothed is not None:
                cx, cy, radius = smoothed["x"], smoothed["y"], smoothed["radius"]
            else:
                cx = float(flower[2][-1][1])
                cy = float(flower[2][-1][2])
                radius = float(flower[2][-1][3])
            if use_padding:
                radius = radius * float(self.flower_border)
            x1 = cx - radius
            y1 = cy - radius
            x2 = cx + radius
            y2 = cy + radius
            boxes.append([x1, y1, x2, y2])
        return np.array(boxes, dtype=float)

    def _update_union_area_ratio(self) -> None:
        if self.frame_width is None or self.frame_height is None:
            self.last_union_area = None
            self.last_union_ratio = None
            return
        boxes = self._flower_positions_to_boxes()
        overlap_thresh = max(0.0, 1.0 - float(self.iou_threshold))
        merged = self._merge_overlaps(boxes, overlap_thresh)
        clipped = self._clip_boxes_to_frame(merged, self.frame_width, self.frame_height)
        union_area = self._union_area_xyxy(clipped)
        frame_area = float(self.frame_width * self.frame_height)
        ratio = (union_area / frame_area) if frame_area > 0.0 else 0.0
        self.last_union_area = union_area
        self.last_union_ratio = ratio
    
    def get_last_recorded_flower_positions(self):
        """
        Returns [flower_id, cx, cy, radius, species] per flower, using the
        EMA-smoothed position/radius (not the raw last detection) - this is
        what drives visit detection and the video overlay, so a single
        jittery detection can't move a flower's effective position outright.

        species (flower_tracks[i][1]) is fixed at the flower's creation and
        carried along unchanged - it is not part of the smoothing, just
        along for the ride so callers (e.g. per-species overlay colouring)
        don't need a separate lookup.
        """
        last_recorded_flowers = []

        for flower in self.flower_tracks:
            flower_id = flower[0]
            species = flower[1]
            smoothed = self.flower_smoothed.get(flower_id)
            if smoothed is not None:
                last_recorded_flowers.append([flower_id, smoothed["x"], smoothed["y"], smoothed["radius"], species])
            else:
                # Defensive fallback; every flower gets a smoothed entry the
                # moment it's first recorded, so this should not trigger.
                last_recorded_flowers.append([flower_id, flower[2][-1][1], flower[2][-1][2], flower[2][-1][3], species])

        return last_recorded_flowers
    
    def _flower_at_position(self, x0: float, y0: float) -> int | None:
        """
        Which flower (if any) contains (x0, y0), using the smoothed
        positions. If radii overlap, returns the flower whose center is
        nearest rather than whichever happened to be checked first.
        """
        best_id = None
        best_dist = None
        for flower in self.last_recorded_flower_positions:
            cx, cy, radius = flower[1], flower[2], flower[3]
            if self.is_point_inside_circle(x0, y0, cx, cy, radius, self.flower_border):
                dist = math.hypot(x0 - cx, y0 - cy)
                if best_dist is None or dist < best_dist:
                    best_id, best_dist = int(flower[0]), dist
        return best_id

    def _new_visit_state(self) -> dict:
        return {"status": "idle", "candidate_flower": None, "pending_records": [], "out_run": 0}

    def _confirm_open(self, state: dict) -> None:
        for ref in state["pending_records"]:
            ref[3] = state["candidate_flower"]
        state["status"] = "visiting"
        state["out_run"] = 0
        state["pending_records"] = []

    def _reset_to_idle(self, state: dict) -> None:
        state["status"] = "idle"
        state["candidate_flower"] = None
        state["pending_records"] = []
        state["out_run"] = 0

    def _advance_visit_state(self, state: dict, current_flower: int | None, record_ref: list) -> None:
        """
        Dwell-time + hysteresis state machine for one insect, one frame.

        A visit only gets tagged onto insect_tracks once the insect has
        been inside a flower's radius for visit_open_threshold_frames
        consecutive frames (kills a single jittery/interpolated frame that
        happens to land inside a radius), and record_ref for each of those
        already-elapsed frames is backfilled in one shot the moment the
        streak is confirmed - the visit's recorded start time is accurate,
        not delayed by the confirmation window. Once visiting, a brief
        excursion outside the radius doesn't immediately end the visit
        (visit_close_threshold_frames of hysteresis) so boundary jitter
        doesn't fragment one real visit into several; if the insect really
        has left, the bridged frames are retroactively un-tagged.

        record_ref is the *actual* per-frame record list already appended
        to insect_tracks this frame (captured by direct reference, not a
        frame-number lookup), so backfilling/un-tagging is an O(1)
        mutation regardless of how far back it reaches.
        """
        if state["status"] == "idle":
            if current_flower is not None:
                state["status"] = "opening"
                state["candidate_flower"] = current_flower
                state["pending_records"] = [record_ref]
                if len(state["pending_records"]) >= self.visit_open_threshold_frames:
                    self._confirm_open(state)
            return

        if state["status"] == "opening":
            if current_flower == state["candidate_flower"]:
                state["pending_records"].append(record_ref)
                if len(state["pending_records"]) >= self.visit_open_threshold_frames:
                    self._confirm_open(state)
            elif current_flower is not None:
                # Passed near a different flower before confirming the first.
                state["candidate_flower"] = current_flower
                state["pending_records"] = [record_ref]
                if self.visit_open_threshold_frames <= 1:
                    self._confirm_open(state)
            else:
                # Streak broken before reaching the threshold - the
                # jitter/interpolation false-positive this gate exists to kill.
                self._reset_to_idle(state)
            return

        # state["status"] == "visiting"
        if current_flower == state["candidate_flower"]:
            record_ref[3] = state["candidate_flower"]
            state["out_run"] = 0
            state["pending_records"] = []
            return

        state["out_run"] += 1
        if state["out_run"] < self.visit_close_threshold_frames:
            # Hysteresis: bridge the gap, tentatively still part of the visit.
            record_ref[3] = state["candidate_flower"]
            state["pending_records"].append(record_ref)
            return

        # Genuinely ended: un-tag the bridged frames that turned out not to
        # be part of a continued visit, including this one.
        for ref in state["pending_records"]:
            ref[3] = None
        record_ref[3] = None
        self._reset_to_idle(state)

        # The insect may have moved straight to a different flower.
        if current_flower is not None:
            state["status"] = "opening"
            state["candidate_flower"] = current_flower
            state["pending_records"] = [record_ref]
            if self.visit_open_threshold_frames <= 1:
                self._confirm_open(state)

    def update_flower_visits(self,
                             insect_positions: np.ndarray,
                             mapped_frame_num: int,
                             insect_tracks: list) -> None:
        """
        Per-frame flower-visit update for every actively-tracked insect:
        determine whether it's currently inside a flower's radius, then
        advance that insect's dwell-time/hysteresis state machine. Replaces
        the old monitor_flower_visits()+record_flower_visitations() pair,
        which tagged (or untagged) a track's flower field from a single
        frame's point-in-circle test with no temporal requirement at all.
        """
        for insect in insect_positions:
            insect_num = int(insect[0])
            x0, y0 = float(insect[1]), float(insect[2])

            insect_position = next(
                (i for i, rec in enumerate(insect_tracks) if rec[0] == insect_num), None
            )
            if insect_position is None:
                LOGGER.warning(f"update_flower_visits: insect {insect_num} not found.")
                continue

            insect_track_record = insect_tracks[insect_position][3]
            record_ref = next(
                (rec for rec in reversed(insect_track_record) if rec[0] == mapped_frame_num), None
            )
            if record_ref is None:
                LOGGER.warning(
                    f"update_flower_visits: frame {mapped_frame_num} not found "
                    f"in track for insect {insect_num}."
                )
                continue

            current_flower = self._flower_at_position(x0, y0) if self.last_recorded_flower_positions else None
            state = self.visit_state.setdefault(insect_num, self._new_visit_state())
            self._advance_visit_state(state, current_flower, record_ref)

        return None

    def is_point_inside_circle(self, x0, y0, cx, cy, r, d):
        distance_to_center = math.sqrt((x0 - cx)**2 + (y0 - cy)**2)
        
        effective_radius = r * d
        
        if distance_to_center < effective_radius:
            return True  # The point is inside the circle
        else:
            return False  # The point is outside the circle
    

    def record_flower_detections(self,
                             mapped_frame_num: int,
                             associated_flower_detections: np.ndarray,
                             missing_flowers: np.ndarray,
                             new_flower_detections: np.ndarray) -> np.ndarray:

        for detection in associated_flower_detections:
            _flower_num = int(detection[0])
            _cx = int(detection[1])
            _cy = int(detection[2])
            _radius = int(detection[3])

            flower_position = self._find_flower_position(_flower_num)
            if flower_position is None:
                continue  # flower was never initialised; skip gracefully
            flower_record = [mapped_frame_num, _cx, _cy, _radius]
            self.flower_tracks[flower_position][2].append(flower_record)
            self._update_smoothed_flower(_flower_num, _cx, _cy, _radius, mapped_frame_num)

        for detection in new_flower_detections:

            if len(self.flower_tracks) == 0:
                _flower_num = 0
            else:
                _flower_num = self.flower_tracks[-1][0]+1

            _cx = int((detection[0]))
            _cy = int((detection[1]))
            _radius = int((detection[2]))
            _species = detection[3]

            flower_record_new = [_flower_num ,_species, [[mapped_frame_num, _cx, _cy, _radius]]]
            self.flower_tracks.append(flower_record_new)
            self.flowers_list.append(_flower_num)
            self._update_smoothed_flower(_flower_num, _cx, _cy, _radius, mapped_frame_num)

        return None

    def _update_smoothed_flower(self, flower_id: int, raw_x: float, raw_y: float, raw_radius: float, mapped_frame_num: int) -> None:
        """
        Time-adaptive EMA: the smoothing weight given to a new detection
        depends on how long it's been since the flower was last updated (a
        half-life in seconds, converted via fps). A short gap barely moves
        the smoothed position - damping single-detection jitter. A long
        gap (this flower was just re-detected after being missed several
        cycles, or detection_interval itself is large) lets the new
        observation dominate, since that much elapsed time makes real
        drift at least as likely as measurement noise.
        """
        existing = self.flower_smoothed.get(flower_id)
        if existing is None:
            self.flower_smoothed[flower_id] = {
                "x": float(raw_x), "y": float(raw_y), "radius": float(raw_radius),
                "last_update_frame": mapped_frame_num,
            }
            return

        dt_frames = max(0, mapped_frame_num - existing["last_update_frame"])
        dt_seconds = dt_frames / self.fps
        half_life = max(1e-6, self.flower_smoothing_half_life_seconds)
        alpha = min(1.0, max(0.0, 1.0 - 0.5 ** (dt_seconds / half_life)))

        existing["x"] += alpha * (raw_x - existing["x"])
        existing["y"] += alpha * (raw_y - existing["y"])
        existing["radius"] += alpha * (raw_radius - existing["radius"])
        existing["last_update_frame"] = mapped_frame_num
    

    def get_flower_positions_for_predictions(self, 
                                             mapped_frame_num: int) -> np.ndarray:
    
        current_flower_positions = np.empty([0,5])

        for flower in self.flower_tracks:
            _cx0 = flower[2][-1][1]
            _cy0 = flower[2][-1][2]

            if not np.isnan(_cx0):

                _past_detections = len(flower[2])
                
                if(_past_detections>=2):
                    _cx1 = float(flower[2][-2][1])
                    _cy1 = float(flower[2][-2][2])

                    
                    if np.isnan(_cx1):
                        _cx1 = _cx0 
                        _cy1 = _cy0
                        
                    else:
                        _cx1 = int(_cx1)
                        _cy1 = int(_cy1)
                        
                else:
                    _cx1=_cx0 
                    _cy1=_cy0
   
                current_flower_positions = np.vstack([current_flower_positions,(flower[0],_cx0,_cy0,_cx1,_cy1)])
            
            else:
                pass

        
        return current_flower_positions
    

    def save_flower_tracks(self) -> None:

        flower_tracks_filepath = os.path.join(self.output_directory, os.path.basename(self.output_directory)+'_flower_tracks.csv')

        with open(flower_tracks_filepath, 'w', encoding="utf-8") as f:
            f.write('flower_num, species, recorded_positions\n')
            for flower in self.flower_tracks:
                f.write(f"{flower[0]},{flower[1]},{flower[2]}\n")

        LOGGER.info(f'Completed tracking flowers. Flower tracks saved: {flower_tracks_filepath}')

        flower_positions_filepath = os.path.join(self.output_directory, os.path.basename(self.output_directory)+'_flower_positions.csv')

        with open(flower_positions_filepath, 'w', encoding="utf-8") as f:
            f.write('flower_num, species, cx, cy, radius\n')
            for flower in self.flower_tracks:
                # Exported as the smoothed position (matches what visit
                # detection and the video overlay use), not the raw last
                # detection, so this file stays consistent with visit data.
                smoothed = self.flower_smoothed.get(flower[0])
                if smoothed is not None:
                    cx, cy, radius = smoothed["x"], smoothed["y"], smoothed["radius"]
                else:
                    cx, cy, radius = flower[2][-1][1], flower[2][-1][2], flower[2][-1][3]
                f.write(f"{flower[0]},{flower[1]},{cx},{cy},{radius}\n")

        LOGGER.info(f'Completed tracking flowers. Flower positions saved: {flower_positions_filepath}')

        coverage_filename = os.path.join(
            self.output_directory,
            os.path.basename(self.output_directory) + "_flower_coverage.txt",
        )
        frame_dims = (
            f"{self.frame_width}x{self.frame_height}"
            if self.frame_width is not None and self.frame_height is not None
            else "Unknown"
        )
        frame_area = (
            float(self.frame_width * self.frame_height)
            if self.frame_width is not None and self.frame_height is not None
            else 0.0
        )
        flower_count = len(self.flower_tracks)
        overlap_thresh = max(0.0, 1.0 - float(self.iou_threshold))
        boxes = self._flower_tracks_to_boxes()
        merged = self._merge_overlaps(boxes, overlap_thresh)
        clipped = self._clip_boxes_to_frame(merged, self.frame_width, self.frame_height)
        bbox_area = self._union_area_xyxy(clipped)
        coverage_ratio = (bbox_area / frame_area) if frame_area > 0.0 else 0.0
        padded_boxes = self._flower_tracks_to_boxes(use_padding=True)
        padded_merged = self._merge_overlaps(padded_boxes, overlap_thresh)
        padded_clipped = self._clip_boxes_to_frame(padded_merged, self.frame_width, self.frame_height)
        padded_bbox_area = self._union_area_xyxy(padded_clipped)
        padded_coverage_ratio = (padded_bbox_area / frame_area) if frame_area > 0.0 else 0.0
        with open(coverage_filename, "w", encoding="utf-8") as f:
            f.write(f"FRAME_DIMENSIONS: {frame_dims}\n")
            f.write(f"FRAME_AREA: {frame_area:.0f}\n")
            f.write(f"FLOWER_NUMBER: {flower_count}\n")
            f.write(f"FLOWER_BOUNDINGBOX_AREA: {bbox_area:.0f}\n")
            f.write(f"FLOWER_COVERAGE_RATIO: {coverage_ratio:.6f}\n")
            f.write(f"BOUNDINGBOX_PADDING: {float(self.flower_border):.3f}\n")
            f.write(f"FLOWER_BOUNDINGBOX_AREA_WITH_PADDING: {padded_bbox_area:.0f}\n")
            f.write(f"FLOWER_COVERAGE_RATIO_WITH_PADDING: {padded_coverage_ratio:.6f}\n")

        LOGGER.info(f'Flower coverage saved: {coverage_filename}')
       
        return None

        
