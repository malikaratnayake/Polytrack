"""Insect track storage, output files and video annotation.

Classes
-------
VideoWriter
    Manages the OpenCV video writer, the trajectory overlay and the drawing
    helpers (flower shading, track colours, boundary edges).

Recorder
    Extends VideoWriter. Receives per-frame detections from InsectTracker
    and writes:
      - one CSV per saved insect track (position, detection method and
        confidence per frame), unverified tracks into ``unverified/``;
      - ``<video>_verification_Info.csv`` with one summary row per track;
      - a trajectory plot of all saved tracks (JPEG);
      - optional per-insect snapshot images.
"""

import collections
import csv
import cv2
import numpy as np
import os
import logging
import math
import shutil
import statistics
from pathlib import Path
from typing import TYPE_CHECKING
import matplotlib.pyplot as plt

from polytrack.track_verification import (
    DEFAULT_SPREAD_WINDOW, is_static_track, is_stationary_dl_track, track_spread,
)
from polytrack.appearance import AppearanceAccumulator

if TYPE_CHECKING:
    from polytrack.trait_classifier import TraitClassifier


LOGGER = logging.getLogger()

# EXCLUDE_BOX = [1950, 750, 2400, 1150]  # Exclude box for insect detection
# INCLUDE_BOX = [500, 500, 2500, 2500]  # Include box for insect detection

# Column contract for <video_name>_verification_Info.csv, one row per saved
# track. Shared with src/polytrack/validation/discovery.py (which reads these files
# back for the Validation UI/evaluate_annotations.py) - keep both in sync.
# confidence is the maximum DL confidence of the track (read by
# tools/analyze_run.py and the track-plot code in this module); the
# confidence_mean/median and dl_detection_count columns give the fuller picture.
VERIFICATION_COLUMNS = (
    "filename",
    "verification",
    "confidence",
    "track_length",
    "detected_frames",
    "distance",
    "displacement",
    "dl_confirmed_ratio",
    "trait_score",
    "trait_label",
    "confidence_mean",
    "confidence_median",
    "dl_detection_count",
    # Frames on which the DL detector ran while this track
    # was alive (attempts) and the subset where it found the track (hits).
    # dl_confirmed_ratio alone cannot tell "DL looked and missed" from
    # "DL never looked".
    "dl_attempts",
    "dl_hits",
    # Learned verifier (tools/train_verifier.py), blank unless
    # insect_tracking.verifier_model is set. Informational, like TRAIT: it
    # never changes which tracks are kept or the verified flag.
    "verifier_probability",
    "verifier_band",
    # How far the track strays from its own centre (90th percentile
    # of the distance of its positions from their median, pixels). Static
    # false positives (spent flowers) sit under about 5 px, so the
    # stationary_verified_min_spread rule can be re-tuned after a batch
    # from this column without re-running anything.
    "spread",
    # The same measure over windows of detected positions (largest window
    # value, see track_verification.track_spread). Used by the static-track
    # rule when stationary_verified_spread_window > 0; always written (with a
    # 250-position window when none is configured) so it can be re-tuned.
    "spread_windowed",
)


def _ensure_verification_header(info_path: str, columns: tuple) -> None:
    """
    Widen a *_verification_Info.csv written by an older Polytrack (fewer
    columns) to the current column set before appending, blank-padding old
    rows. Without this, appending a new-schema row under an old header
    shifts every field after the old header's last column - csv.DictReader
    dumps them into the None key and every downstream reader (this module,
    analyze_run.py, evaluate_annotations.py) sees garbage. Fires whenever a
    run resumes into an output directory written by an earlier version
    (e.g. --skip-existing).

    Only reads the first line unless a mismatch is found, so the common
    (already-current) case costs one readline(), not a full file parse.
    Rewrite is atomic (tmp file + os.replace).
    """
    if not os.path.exists(info_path):
        return
    with open(info_path, "r", newline="", encoding="utf-8") as f:
        first_line = f.readline()
    existing_fields = next(csv.reader([first_line]), [])
    if not existing_fields or existing_fields == list(columns):
        return

    with open(info_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tmp_path = f"{info_path}.tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    os.replace(tmp_path, info_path)


class VideoWriter:

    def __init__(self,
                 input_video_dimensions: list[int],
                 output_video_dimensions: list[int],
                 framerate: int,
                 video_source: str,
                 output_directory: str,
                 show_video_output: bool,
                 save_video_output: bool,
                 tracking_insects: list,
                 edge_pixels: int,
                 video_codec: str,
                 spatial_filtering,
                 flower_display_shape: str = "Circle",
                 show_flower_border_extension: bool = True,
                 mark_insects_on_flower: bool = True,
                 flower_species_colouring: bool = False,
                 frame_pipe: str | None = None) -> None:

        self.width, self.height, self.fps = input_video_dimensions[0], input_video_dimensions[1], framerate
        self.show_video_output = show_video_output
        self.save_video_output = save_video_output
        self.frame_pipe = frame_pipe   # path to write each annotated frame as JPEG for UI display
        self.video_codec = video_codec
        self.output_directory = output_directory
        self.video_source = video_source
        self.output_video_dimensions = output_video_dimensions
        self.tracking_insects = tracking_insects
        self.edge_pixels = edge_pixels
        self.spatial_filtering = spatial_filtering
        self.latest_flower_positions = []
        self.updated_flower_positions_recorded = True
        self.rebuild_trajectory = False
        self.flower_display_shape = flower_display_shape
        self.show_flower_border_extension = show_flower_border_extension
        self.mark_insects_on_flower = mark_insects_on_flower
        # Only colour-code flowers by species once there's more than one
        # species configured - keeps the original single-colour overlay
        # unchanged for existing single-class ("flower") setups.
        self.flower_species_colouring = flower_species_colouring

        if self.save_video_output or self.show_video_output:
            self.trajectory_frame = np.zeros((input_video_dimensions[1],input_video_dimensions[0],3), np.uint8)
            self.trajectory_frame = self.mark_boundary_edges(self.trajectory_frame, self.edge_pixels)
            if self.spatial_filtering.use_exclude_zone:
                self.trajectory_frame = self.mark_excluded_zone(self.trajectory_frame, self.spatial_filtering.exclude_zone_coord)
            if self.spatial_filtering.use_include_zone:
                self.trajectory_frame = self.mark_included_zone(self.trajectory_frame, self.spatial_filtering.include_zone_coord)
        
            self.output_video = self.setup_video_recording(output_directory, video_codec)
        
        return None
    
    def mark_boundary_edges(self,
                            frame: np.ndarray,
                            edge_pixels: int) -> None:

        cv2.rectangle(frame, (edge_pixels, edge_pixels), (self.width-edge_pixels, self.height-edge_pixels), (0, 0, 255), 2)
        
        return frame
    
    def mark_excluded_zone(self,
                        frame: np.ndarray,
                        exclude_box: list) -> np.ndarray:
        """
        Draws a red rectangle on the frame for the exclude zone,
        clipping to the frame boundaries.

        Args:
            frame (np.ndarray): Image frame.
            exclude_box (list): [x_min, y_min, x_max, y_max] defining the exclude zone.

        Returns:
            np.ndarray: Modified frame with the rectangle drawn.
        """
        x_min, y_min, x_max, y_max = exclude_box

        # Clip the coordinates to frame dimensions
        x_min = max(0, min(x_min, self.width - 1))
        y_min = max(0, min(y_min, self.height - 1))
        x_max = max(0, min(x_max, self.width - 1))
        y_max = max(0, min(y_max, self.height - 1))

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 0, 255), 6)
        return frame
    
    def mark_included_zone(self,
                        frame: np.ndarray,
                        include_box: list) -> np.ndarray:
        """
        Draws a green rectangle on the frame for the include zone,
        clipping to the frame boundaries.

        Args:
            frame (np.ndarray): Image frame.
            include_box (list): [x_min, y_min, x_max, y_max] defining the include zone.

        Returns:
            np.ndarray: Modified frame with the rectangle drawn.
        """
        x_min, y_min, x_max, y_max = include_box

        # Clip the coordinates to frame dimensions
        x_min = max(0, min(x_min, self.width - 1))
        y_min = max(0, min(y_min, self.height - 1))
        x_max = max(0, min(x_max, self.width - 1))
        y_max = max(0, min(y_max, self.height - 1))

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 6)
        return frame

    
    def setup_video_recording(self, 
                              output_directory: str,
                              video_codec: str):
        
        codec = cv2.VideoWriter_fourcc(*video_codec)
        output_filename = os.path.join(output_directory, os.path.basename(self.output_directory))+'_out.mp4'
        output_video = cv2.VideoWriter(output_filename, codec, self.fps, (self.width, self.height))
        LOGGER.info(f"Video output saved to: {output_filename}")

        return output_video
    
    def update_flower_positions(self,
                                flower_positions: np.ndarray,
                                flower_border: float) -> None:
        
        self.latest_flower_positions = flower_positions
        self.flower_border = flower_border
        self.updated_flower_positions_recorded = False

        return None

    
    def process_video_output(self, 
                            frame: np.ndarray,
                            nframe: int, 
                            mapped_frame_num: int,
                            new_insect_detections: np.ndarray, 
                            detections_for_predictions: np.ndarray,
                            dl_associated_detections: np.ndarray):
        if not (self.show_video_output or self.save_video_output):
            return None
        if self.rebuild_trajectory:
            self.trajectory_frame = self._reset_trajectory_frame()
            self._redraw_flower_positions()
            self._redraw_insect_tracks()
            self.rebuild_trajectory = False

        verified_ids = getattr(self, "dl_confirmed_tracks", set())
        dl_sources = getattr(self, "track_sources", {})

        try:
            if len(self.latest_flower_positions) > 0 and self.updated_flower_positions_recorded is False:
                for flower in self.latest_flower_positions:
                    _flower_num = int(flower[0])
                    _center_x = int(flower[1])
                    _center_y = int(flower[2])
                    _radius = int(flower[3])
                    _species = int(flower[4]) if len(flower) > 4 else 0
                    _expanded_radius = int(round(_radius * self.flower_border))
                    self._shade_flower_area((_center_x, _center_y), _radius, _expanded_radius, self._flower_colour(_species))
                    cv2.putText(self.trajectory_frame, 'F' + str(_flower_num), (_center_x + _expanded_radius, _center_y), cv2.FONT_HERSHEY_DUPLEX , 0.7, (0,255,255), 1, cv2.LINE_AA)
                self.updated_flower_positions_recorded = True
        except Exception as e:
            LOGGER.error(f'Error while updating flower positions: {e}')

        missing_ids = set(self.missing_tracks)
        for detection in detections_for_predictions:
            _insect_num, _x0, _y0, _x1, _y1 = detection[:5]
            if _insect_num in missing_ids:
                continue
            if _insect_num not in verified_ids and dl_sources.get(_insect_num) != "dl":
                continue
            is_verified = _insect_num in verified_ids
            colour = (0, 0, 255) if is_verified else self.track_colour(_insect_num)

            # Unverified tracks are de-emphasised: a thin trail line only,
            # no position marker - so they don't visually compete with
            # verified tracks in a busy scene.
            if _x0 is not None and is_verified:
                cv2.circle(self.trajectory_frame, (int(_x0), int(_y0)), 3, colour, 4)
                if self.mark_insects_on_flower and len(self.latest_flower_positions) > 0:
                    if self._in_flower_radius(int(_x0), int(_y0)):
                        self._draw_plus((int(_x0), int(_y0)), (255, 255, 255), 2)

            if _x0 is not None and _x1 is not None:
                cv2.line(self.trajectory_frame, (int(_x1),int(_y1)),(int(_x0),int(_y0)),colour,2 if is_verified else 1)


        for record in new_insect_detections:
            _insect_num,_species, _x, _y = record
            if _insect_num not in verified_ids and dl_sources.get(_insect_num) != "dl":
                continue
            colour = (0, 0, 255) if _insect_num in verified_ids else self.track_colour(_insect_num)
            cv2.circle(self.trajectory_frame, (_x, _y), 3, colour, 4)
            cv2.putText(self.trajectory_frame, str(self.tracking_insects[int(_species)])+' ' + str(_insect_num), (_x+20, _y+20), cv2.FONT_HERSHEY_DUPLEX , 0.7, colour, 1, cv2.LINE_AA) 

        if len(dl_associated_detections) > 0:
            for det in dl_associated_detections:
                _x = int(det[1])
                _y = int(det[2])
                self._draw_x((_x, _y), (0, 0, 255), 2)


        cv2.putText(frame, f"Compressed Frame: {str(nframe)} | Uncompressed Frame: {str(mapped_frame_num)}", (20, 20), cv2.FONT_HERSHEY_DUPLEX , 0.8, (255,255,255), 1, cv2.LINE_AA)
   
        output_frame = cv2.add(frame, self.trajectory_frame)



        display_frame = cv2.resize(output_frame, (self.output_video_dimensions[0], self.output_video_dimensions[1]))

        if self.show_video_output and not self.frame_pipe:
            # When a frame_pipe is set, the UI is streaming frames into its own
            # preview panel; opening a native OpenCV window too would duplicate it.
            cv2.imshow("PolyTrack - Insect Tracks only", display_frame)

        if self.frame_pipe:
            pipe_path = Path(self.frame_pipe)
            suffix = pipe_path.suffix or ".jpg"
            _tmp = pipe_path.with_name(f"{pipe_path.stem}.tmp{suffix}")
            if cv2.imwrite(str(_tmp), display_frame):
                os.replace(_tmp, pipe_path)  # atomic rename — prevents partial-read flashes
            else:
                LOGGER.warning("Could not write frame preview to %s", _tmp)

        if self.save_video_output:
            self.output_video.write(output_frame)

        return None

    def close_video_output(self) -> None:
        """
        Finalize and release the output VideoWriter so the mp4's trailer/moov
        atom is actually flushed to disk. Must run before the process exits -
        relying on garbage collection to destroy self.output_video is what
        left the saved video corrupt/unplayable whenever a run was stopped
        early. Idempotent so it's safe to call from multiple exit paths.
        """
        output_video = getattr(self, "output_video", None)
        if output_video is not None:
            output_video.release()
            self.output_video = None

    def track_colour(self, _insect_num):
            
        if (_insect_num <= 5):
            _colour_code = (_insect_num*5)%6
        else:
            _colour_code = _insect_num%6
        
    
        if(_colour_code ==0): _colour = (255,0,0)
        elif(_colour_code ==1): _colour = (0,255,0)
        elif(_colour_code ==2): _colour = (255,165,0)
        elif(_colour_code ==3): _colour = (0,255,255)
        elif(_colour_code ==4): _colour = (255,0,255)
        else: _colour = (255,255,0)
        
        return _colour

    def _draw_x(self, center: tuple[int, int], colour: tuple[int, int, int], thickness: int) -> None:
        _x, _y = center
        size = 6
        cv2.line(self.trajectory_frame, (_x - size, _y - size), (_x + size, _y + size), colour, thickness)
        cv2.line(self.trajectory_frame, (_x - size, _y + size), (_x + size, _y - size), colour, thickness)

    def _draw_plus(self, center: tuple[int, int], colour: tuple[int, int, int], thickness: int) -> None:
        _x, _y = center
        size = 6
        cv2.line(self.trajectory_frame, (_x - size, _y), (_x + size, _y), colour, thickness)
        cv2.line(self.trajectory_frame, (_x, _y - size), (_x, _y + size), colour, thickness)

    def _flower_colour(self, species: int) -> tuple[int, int, int]:
        """
        Overlay colour for a flower. With a single configured flower
        species this stays the original fixed teal/yellow so existing
        single-class setups render unchanged; with multiple species
        configured, each species gets its own colour from the same
        palette used for insect tracks so species are visually
        distinguishable in the output video.
        """
        if not self.flower_species_colouring:
            return (0, 220, 255)
        return self.track_colour(int(species))

    def _shade_flower_area(self, center: tuple[int, int], radius: int, expanded_radius: int, colour: tuple[int, int, int] = (0, 220, 255)) -> None:
        overlay = self.trajectory_frame.copy()
        shape = str(self.flower_display_shape).lower()
        if shape == "box":
            r = expanded_radius if self.show_flower_border_extension else radius
            x1 = int(center[0] - r)
            y1 = int(center[1] - r)
            x2 = int(center[0] + r)
            y2 = int(center[1] + r)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, -1)
        else:
            cv2.circle(overlay, center, radius, colour, -1)
        self.trajectory_frame = cv2.addWeighted(overlay, 0.3, self.trajectory_frame, 0.7, 0)
        if shape != "box" and self.show_flower_border_extension:
            self._draw_dotted_circle(center, expanded_radius, colour, 2)

    def _draw_dotted_circle(
        self,
        center: tuple[int, int],
        radius: int,
        colour: tuple[int, int, int],
        thickness: int,
        step_degrees: int = 12,
    ) -> None:
        if radius <= 0:
            return
        cx, cy = center
        for angle in range(0, 360, step_degrees):
            rad = math.radians(angle)
            x = int(round(cx + radius * math.cos(rad)))
            y = int(round(cy + radius * math.sin(rad)))
            cv2.circle(self.trajectory_frame, (x, y), thickness, colour, -1)

    def _in_flower_radius(self, x0: int, y0: int) -> bool:
        for flower in self.latest_flower_positions:
            cx = int(flower[1])
            cy = int(flower[2])
            radius = int(flower[3])
            expanded_radius = int(round(radius * self.flower_border))
            dx = x0 - cx
            dy = y0 - cy
            if (dx * dx + dy * dy) <= (expanded_radius * expanded_radius):
                return True
        return False

    def _flower_id_at_position(self, x0: int, y0: int) -> int | None:
        if len(self.latest_flower_positions) == 0:
            return None
        for flower in self.latest_flower_positions:
            cx = int(flower[1])
            cy = int(flower[2])
            radius = int(flower[3])
            expanded_radius = int(round(radius * self.flower_border))
            dx = x0 - cx
            dy = y0 - cy
            if (dx * dx + dy * dy) <= (expanded_radius * expanded_radius):
                return int(flower[0])
        return None

    def _reset_trajectory_frame(self) -> np.ndarray:
        frame = np.zeros((self.height, self.width, 3), np.uint8)
        frame = self.mark_boundary_edges(frame, self.edge_pixels)
        if self.spatial_filtering.use_exclude_zone:
            frame = self.mark_excluded_zone(frame, self.spatial_filtering.exclude_zone_coord)
        if self.spatial_filtering.use_include_zone:
            frame = self.mark_included_zone(frame, self.spatial_filtering.include_zone_coord)
        return frame

    def _redraw_flower_positions(self) -> None:
        if len(self.latest_flower_positions) == 0:
            return
        for flower in self.latest_flower_positions:
            _flower_num = int(flower[0])
            _center_x = int(flower[1])
            _center_y = int(flower[2])
            _radius = int(flower[3])
            _species = int(flower[4]) if len(flower) > 4 else 0
            _expanded_radius = int(round(_radius * self.flower_border))
            self._shade_flower_area((_center_x, _center_y), _radius, _expanded_radius, self._flower_colour(_species))
            cv2.putText(self.trajectory_frame, 'F' + str(_flower_num), (_center_x + _expanded_radius, _center_y), cv2.FONT_HERSHEY_DUPLEX , 0.7, (0,255,255), 1, cv2.LINE_AA)

    def _redraw_insect_tracks(self) -> None:
        if not hasattr(self, "insect_tracks"):
            return
        verified_ids = getattr(self, "dl_confirmed_tracks", set())
        dl_sources = getattr(self, "track_sources", {})
        for track in self.insect_tracks:
            _insect_num = int(track[0])
            if _insect_num not in verified_ids and dl_sources.get(_insect_num) != "dl":
                continue
            is_verified = _insect_num in verified_ids
            colour = (0, 0, 255) if is_verified else self.track_colour(_insect_num)
            records = track[3]
            prev_x = prev_y = None
            for record in records:
                x = record[1]
                y = record[2]
                method = record[5] if len(record) > 5 else None
                if x is not None and y is not None:
                    # Unverified tracks are de-emphasised: a thin trail line
                    # only, no position markers - see process_video_output.
                    if is_verified:
                        cv2.circle(self.trajectory_frame, (int(x), int(y)), 3, colour, 2)
                        if method == "dl":
                            self._draw_x((int(x), int(y)), (0, 0, 255), 2)
                    if prev_x is not None and prev_y is not None:
                        cv2.line(self.trajectory_frame, (int(prev_x), int(prev_y)), (int(x), int(y)), colour, 1)
                    prev_x, prev_y = x, y
    

   

    
class Recorder(VideoWriter):

    def __init__(self,
                 output_config: dict,
                 insect_config: dict,
                 source_config: dict,
                 flower_config: dict,
                 video_resolution: list[int],
                 framerate: int,
                 directory_config: dict,
                 frame_pipe: str | None = None) -> None:
        flower_display_shape = getattr(flower_config, "output_shape", "Circle") if flower_config is not None else "Circle"
        show_flower_border_extension = getattr(flower_config, "show_border_extension", True) if flower_config is not None else True
        mark_insects_on_flower = getattr(flower_config, "mark_insects_on_flower", True) if flower_config is not None else True
        flower_labels = getattr(flower_config, "labels", []) if flower_config is not None else []
        flower_species_colouring = len(flower_labels or []) > 1

        VideoWriter.__init__(self,
                            input_video_dimensions = video_resolution,
                            output_video_dimensions = output_config.resolution,
                            video_source = directory_config.source,
                            framerate = framerate,
                            tracking_insects= insect_config.labels,
                            output_directory = directory_config.output,
                            show_video_output = output_config.show,
                            save_video_output = output_config.save,
                            edge_pixels = insect_config.edge_analysis.edge_pixels,
                            video_codec = output_config.codec,
                            spatial_filtering = insect_config.spatial_filtering,
                            flower_display_shape = flower_display_shape,
                            show_flower_border_extension = show_flower_border_extension,
                            mark_insects_on_flower = mark_insects_on_flower,
                            flower_species_colouring = flower_species_colouring,
                            frame_pipe = frame_pipe)
        
        self.insect_tracks = []
        self.edge_pixels = insect_config.edge_analysis.edge_pixels
        self.width, self.height = video_resolution 
        self.fps = framerate
        self.max_occlusions = insect_config.max_occlusions
        self.max_occlusions_edge = insect_config.edge_analysis.max_edge_occlusions
        self.max_occlusions_on_flower = insect_config.max_occlusions_on_flower
        self.tracking_insects = insect_config.labels
        self.min_track_length = insect_config.min_track_length
        self.compressed_time_jump = insect_config.edge_analysis.compressed_video_time_jump
        self.insect_count = 0
        self.last_recorded_frame_number = 0
        self.compressed_video = source_config.compressed_video
        self.continious_edge_analysis = insect_config.edge_analysis.continious_analysis
        self.video_frame_width, self.video_frame_height = output_config.resolution[0], output_config.resolution[1]
        self.compressed_time_as_filename = output_config.compressed_time_as_filename
        self.spatial_filtering = insect_config.spatial_filtering
        self.new_track_distance_thresh = getattr(insect_config, "new_track_distance_thresh", 20)
        # A saved track is "verified" once it has at least one DL hit that
        # cleared the full detection_confidence gate AND at least this
        # fraction of its dl+fgbg evidence is DL - counting any DL
        # association that cleared detection_confidence_floor (not just the
        # stricter detection_confidence gate) - regardless of whether the
        # track originated from FGBG or DL. The full-confidence-hit
        # requirement keeps noise-only tracks (nothing but sub-threshold
        # blips accumulated while the track was actually missing) out of
        # "verified" even if their floor-inclusive ratio is high. Unlike the
        # older origin-gated dl_confirmed_tracks check (which could never
        # mark a DL-origin track verified no matter how many DL hits it
        # had), this judges every track by the same evidence-ratio bar. See
        # save_track and _dl_confirmed_ratio.
        self.verified_confidence_ratio_threshold = getattr(
            insect_config, "verified_confidence_ratio_threshold", 0.25
        )
        self.stationary_verified_max_displacement = getattr(
            insect_config, "stationary_verified_max_displacement", 6.0
        )
        # A track that stays within this many pixels of its own centre (90th
        # percentile) is never verified, whatever its DL ratio.
        # 0 = rule off.
        self.stationary_verified_min_spread = float(
            getattr(insect_config, "stationary_verified_min_spread", 0.0) or 0.0
        )
        # > 0: the static-track rule uses the windowed spread (window of this
        # many detected positions) instead of the whole-track spread, so a
        # long track that mostly sits still but moves somewhere is not static.
        self.stationary_verified_spread_window = int(
            getattr(insect_config, "stationary_verified_spread_window", 0) or 0
        )
        self.track_sources = {}
        self.dl_attempts: dict[int, int] = {}
        self.dl_hits: dict[int, int] = {}
        # track id -> class index. The tracker reads this instead of decoding
        # the id's first digit, which breaks for 10+ classes and for tracks
        # whose species changed on DL confirmation.
        self.track_species: dict[int, int] = {}
        self.species_votes: dict[int, dict[int, float]] = {}
        self.appearance = AppearanceAccumulator() if bool(getattr(insect_config, "track_appearance", False)) else None
        self.appearance_by_file: dict[str, object] = {}
        self.dl_confirmed_tracks = set()
        self.saved_track_ids = set()
        # Rebuilt on every frame; set here so a run stopped before its first frame can report.
        self.active_tracks = []
        self.missing_tracks = []
        self.saved_verified_track_ids = set()
        self.save_insect_snapshots = getattr(output_config, "save_insect_snapshots", True)
        self.record_yolo_bbox = getattr(insect_config, "record_yolo_bbox", False)
        self.insect_record_length = 11 if self.record_yolo_bbox else 7
        self.missing_counts = {}
        # id -> list of every sub-threshold DL association confidence seen
        # while the track was unconfirmed (was a running max; see
        # record_low_confidence_detections and save_track's confidence
        # aggregation below). Popped once a track is DL-confirmed (its
        # in-track "dl" records take over) or saved.
        self.low_confidence_hits = {}
        # id -> index into self.insect_tracks. insect_tracks is append-only
        # (entries are never removed once created, only saved-in-place), so
        # cached indices stay valid for the lifetime of a run and turn the
        # very hot _find_track_position lookup from O(N) into O(1).
        self.track_index: dict[int, int] = {}

        # New-track persistence gate: a "new insect" detection does not
        # immediately become a track. It is staged as a pending candidate
        # and must be re-seen (matched by proximity) for enough consecutive
        # sightings before graduating - a single-frame wind-blown leaf or
        # shadow that only ever fires once never accumulates enough hits
        # and simply expires. required_hits scales up with scene_activity_scale
        # (from InsectTracker/FGBG_Detector) so the bar rises automatically
        # during a gust and relaxes again once it passes, rather than needing
        # a fixed threshold re-tuned per video. DL-confirmed candidates need
        # fewer hits than FGBG-only ones since they already passed the model's
        # own confidence gate (and optional secondary verification).
        self.pending_candidates: dict[int, dict] = {}
        self._next_candidate_id = 0
        self.allow_fgbg_new_tracks = getattr(insect_config, "allow_fgbg_new_tracks", True)
        self.new_track_min_hits_dl = getattr(insect_config, "new_track_min_hits_dl", 1)
        self.new_track_min_hits_fgbg = getattr(insect_config, "new_track_min_hits_fgbg", 2)
        self.new_track_activity_hit_growth = getattr(insect_config, "new_track_activity_hit_growth", 3.0)
        self.new_track_reversal_max = float(getattr(insect_config, "new_track_reversal_max", 0.0) or 0.0)
        # Widen "a track is already here" by the insect's own
        # size (multiples of its blob diameter, added to
        # new_track_distance_thresh) and also count tracks that missed this
        # frame. 0 = off (a fixed few-pixel radius, and only tracks detected
        # this very frame).
        self.new_track_suppress_scale = float(getattr(insect_config, "new_track_suppress_scale", 0.0) or 0.0)
        # With False, a confident detector box starts a track on
        # its own sighting count regardless of how busy the scene is; only
        # motion-only candidates face the activity-raised bar.
        # Drop the empty rows a track carries after its last
        # detection (the occlusion allowance) when it is saved.
        self.trim_trailing_missing = bool(getattr(insect_config, "trim_trailing_missing", False))
        self.new_track_activity_applies_to_dl = bool(getattr(insect_config, "new_track_activity_applies_to_dl", True))
        # Optional (x, y) -> activity scale for the cell around a candidate
        # (set by main when fgbg_detection.local_activity is on); None = use
        # the frame-wide scale passed to record_track.
        self.activity_lookup = None
        # Counters for run_summary.json: how new tracks are born, suppressed
        # or lost, so two runs with different settings can be compared.
        self.track_stats: collections.Counter = collections.Counter()
        self._birth_header_written = False
        # Hold a finished track for this many
        # frames before writing it, so a track that restarts nearby can be
        # rejoined to it instead of becoming a second fragment. 0 = off.
        self.online_relink_frames = int(getattr(insect_config, "online_relink_frames", 0) or 0)
        self.deferred_saves: dict[int, int] = {}      # track id -> frame it ended
        self.new_track_pending_expiry_frames = getattr(insect_config, "new_track_pending_expiry_frames", 5)
        self.new_track_pending_max_age_frames = getattr(insect_config, "new_track_pending_max_age_frames", 60)
        # Base gate for matching a new detection to a pending candidate
        # across frames. This must be wide enough for a genuinely moving
        # insect to keep matching its own candidate - it is NOT the same
        # concept as new_track_distance_thresh (which suppresses a pending
        # candidate that lands on top of an *already-confirmed* track, a
        # much tighter check). Falls back to the DL jump_distance budget
        # (the same per-frame travel budget the main tracker uses) rather
        # than new_track_distance_thresh, whose default (a few px) is
        # tuned for stationary/near-stationary duplicate suppression and
        # would otherwise silently make the persistence gate select FOR
        # stationary debris and AGAINST moving insects.
        explicit_pending_distance = getattr(insect_config, "new_track_pending_match_distance", None)
        if explicit_pending_distance is not None:
            self.new_track_pending_match_distance = float(explicit_pending_distance)
        else:
            jump_distance = getattr(insect_config, "jump_distance", None)
            self.new_track_pending_match_distance = (
                float(jump_distance[0]) if jump_distance else float(self.new_track_distance_thresh)
            )
        # Further widens the gate by a candidate's own observed speed
        # (distance moved per frame between its last two hits), mirroring
        # InsectTracker._build_gate_vector's per-track speed widening for
        # the main association step - so a fast-moving candidate isn't
        # lost by the persistence gate the instant it outruns a fixed
        # pixel budget.
        self.new_track_pending_speed_multiplier = getattr(
            insect_config, "new_track_pending_speed_multiplier", 2.0
        )

        self.trait_classifier = self._build_trait_classifier(getattr(insect_config, "trait", None))
        self.verifier_model, self.verifier_bands = self._load_verifier(getattr(insect_config, "verifier_model", None))

        return None

    def _build_trait_classifier(self, trait_config) -> "TraitClassifier | None":
        """
        Optional, non-invasive scoring of saved tracks with TRAIT (a
        trajectory-shape insect/not-insect classifier trained on a separate
        camera-trap dataset - see src/polytrack/trait_classifier.py). Disabled unless
        insect_config.trait.enabled is set. Any failure to load (missing
        xgboost, missing/unreadable model file) logs a warning and disables
        scoring for the run rather than aborting it.
        """
        if trait_config is None or not getattr(trait_config, "enabled", False):
            return None
        try:
            from polytrack.trait_classifier import TraitClassifier
            from polytrack.resources import trait_model
            default_model_path = str(trait_model())
            model_path = getattr(trait_config, "model_path", default_model_path)
            threshold = getattr(trait_config, "threshold", 0.53)
            return TraitClassifier(model_path, threshold=threshold)
        except Exception as e:
            LOGGER.warning(f"TRAIT classifier unavailable ({e}); trait_score will be left blank.")
            return None

    def plot_track_summary(self) -> None:
        video_name = Path(self.video_source).stem if self.video_source else Path(self.output_directory).name
        info_path = os.path.join(self.output_directory, f"{video_name}_verification_Info.csv")
        if not os.path.exists(info_path):
            LOGGER.info("Verification info not found; skipping track plot.")
            return
        if self.width <= 0 or self.height <= 0:
            LOGGER.info("Invalid video dimensions; skipping track plot.")
            return

        verified_files = set()
        low_conf_files = set()
        with open(info_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("filename")
                if not filename:
                    continue
                if row.get("verification") == "True":
                    verified_files.add(filename)
                    continue
                confidence = row.get("confidence", "")
                if confidence and confidence.lower() not in ("nan", "none"):
                    low_conf_files.add(filename)

        if not verified_files and not low_conf_files:
            LOGGER.info("No verified tracks found; skipping track plot.")
            return

        aspect_ratio = self.width / self.height if self.height else 1.0
        fig_height = 6.0
        fig_width = max(6.0, fig_height * aspect_ratio)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        def _plot_track(filename: str, linestyle: str, alpha: float, annotate: bool, verified: bool) -> None:
            track_path = os.path.join(self.output_directory, filename)
            if not os.path.exists(track_path):
                return
            insect_num = Path(filename).stem.split("_")[-1]
            xs = []
            ys = []
            with open(track_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) < 3:
                        continue
                    x_val = row[1]
                    y_val = row[2]
                    if x_val == "" or y_val == "":
                        continue
                    try:
                        xs.append(float(x_val))
                        ys.append(float(y_val))
                    except ValueError:
                        continue
            if xs and ys:
                # Unverified tracks are de-emphasised: a thin line only, no
                # scatter markers - so a plot dense with low-confidence
                # tracks doesn't visually drown out the verified ones.
                ax.plot(xs, ys, linewidth=1.0 if verified else 0.5, alpha=alpha, linestyle=linestyle)
                if verified:
                    ax.scatter(xs, ys, s=8, alpha=max(0.3, alpha - 0.1))
                if annotate:
                    ax.annotate(insect_num, (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, -4), fontsize=8)

        for filename in verified_files:
            _plot_track(filename, linestyle="-", alpha=0.7, annotate=True, verified=True)
        for filename in low_conf_files:
            if filename in verified_files:
                continue
            _plot_track(filename, linestyle="--", alpha=0.5, annotate=False, verified=False)

        flower_positions_path = os.path.join(
            self.output_directory,
            os.path.basename(self.output_directory) + "_flower_positions.csv",
        )
        flower_border = getattr(self, "flower_border", 1.0)
        if os.path.exists(flower_positions_path):
            with open(flower_positions_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) < 5:
                        continue
                    try:
                        cx = float(row[2])
                        cy = float(row[3])
                        radius = float(row[4]) * float(flower_border)
                    except ValueError:
                        continue
                    circle = plt.Circle((cx, cy), radius, fill=False, edgecolor="orange", linewidth=1.5)
                    ax.add_patch(circle)

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"{video_name} verified tracks")

        output_path = os.path.join(self.output_directory, f"{video_name}-track_plot.jpg")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info(f"Track plot saved: {output_path}")

    
    def record_track(self,
                     frame: np.ndarray,
                     nframe: int,
                     mapped_frame_num: int,
                     fgbg_associated_detections: np.ndarray,
                     dl_associated_detections: np.ndarray,
                     missing_insects:np.ndarray,
                     new_insects: np.ndarray,
                     new_insects_fgbg: np.ndarray,
                     low_conf_associated_detections: np.ndarray,
                     scene_activity_scale: float = 1.0,
                     dl_ran: bool = False) -> np.ndarray:

        if dl_ran:
            # Every track alive going into this frame had a DL attempt;
            # those the detector associated this frame also had a hit.
            for track_id in set(self.active_tracks) | set(self.missing_tracks):
                self.dl_attempts[track_id] = self.dl_attempts.get(track_id, 0) + 1
            for det in dl_associated_detections:
                track_id = int(det[0])
                self.dl_hits[track_id] = self.dl_hits.get(track_id, 0) + 1

        self.active_tracks = []
        self.missing_tracks = []

        if len(dl_associated_detections) > 0 and len(fgbg_associated_detections) > 0:
            dl_ids = set(int(det[0]) for det in dl_associated_detections)
            fgbg_associated_detections = np.array(
                [det for det in fgbg_associated_detections if int(det[0]) not in dl_ids]
            )

        self.record_FGBG_detections(mapped_frame_num, fgbg_associated_detections)
        self.record_DL_detections(mapped_frame_num, dl_associated_detections)
        self.record_low_confidence_detections(low_conf_associated_detections)
        self.record_missing(mapped_frame_num, missing_insects)

        # New tracks are not created directly from a single frame's
        # detections. They are staged as pending candidates (matched across
        # frames by proximity) and only graduate into a real track once
        # they accumulate enough hits - see _graduate_pending_candidates.
        self._stage_new_candidates(new_insects, nframe, mapped_frame_num, source="dl")
        self._stage_new_candidates(new_insects_fgbg, nframe, mapped_frame_num, source="fgbg")
        new_insect_detections = self._graduate_pending_candidates(frame, nframe, mapped_frame_num, scene_activity_scale)

        detections_for_predictions, current_insect_positions = self.get_insect_positions_for_predictions(mapped_frame_num)

        if self.appearance is not None and frame is not None:
            for row in current_insect_positions:
                self.appearance.observe(nframe, frame, int(row[0]), float(row[1]), float(row[2]))

        if self.show_video_output or self.save_video_output:
            self.process_video_output(frame, nframe, mapped_frame_num, new_insect_detections, detections_for_predictions, dl_associated_detections)

        self.last_recorded_frame_number = mapped_frame_num
        self.flush_deferred_saves(mapped_frame_num)

        return detections_for_predictions, current_insect_positions
    

    def check_time_jump(self,
                        mapped_frame_num: int) -> bool:
        
        if (mapped_frame_num - self.last_recorded_frame_number) > self.compressed_time_jump:
            return True
        else:
            return False
        


    def record_FGBG_detections(self, 
                             mapped_frame_num: int, 
                             fgbg_associated_detections: np.ndarray) -> np.ndarray:

        recorded_info = []
        
        for detection in fgbg_associated_detections:
            _insect_num = int((detection[0]))
            _x = int((detection[1]))
            _y = int((detection[2]))
            _flower = self._flower_id_at_position(_x, _y)
            _area = int(detection[3]) if len(detection) > 3 else None
            box_w = float(detection[6]) if len(detection) > 6 else None
            box_h = float(detection[7]) if len(detection) > 7 else None
            insect_position = self._find_track_position(_insect_num)
            if insect_position is None:
                continue  # track already saved/removed; skip silently

            if self.compressed_video:
                if self.continious_edge_analysis and self.check_compressed_video_jump(mapped_frame_num, _insect_num):
                    continue

                if self.check_time_jump(mapped_frame_num):
                    if not self.evaluate_missing_insect(_insect_num, mapped_frame_num, insect_position):
                        continue

            recorded_info.append([_insect_num, _x, _y,])
            yolo_x, yolo_y, yolo_w, yolo_h = self._yolo_bbox_from_detection(_x, _y, box_w, box_h)
            method = "flow" if _insect_num in getattr(self, "flow_track_ids", ()) else "fgbg"
            confidence = None
            if _insect_num in getattr(self, "lowconf_track_ids", ()):
                method, confidence = "dl_low", float(detection[5])
            insect_record = [mapped_frame_num, _x, _y, _flower, _area, method, confidence]
            if self.record_yolo_bbox:
                insect_record.extend([yolo_x, yolo_y, yolo_w, yolo_h])
            self.insect_tracks[insect_position][3].append(insect_record)
            self.active_tracks.append(_insect_num)
            self.missing_counts[_insect_num] = 0

        return None
    

    
    def check_compressed_video_jump(self,
                                     mapped_frame_num: int,
                                     insect_num: int) -> bool:

        if self.check_time_jump(mapped_frame_num):
            insect_position = self._find_track_position(insect_num)
            if insect_position is None:
                return False
            insect_detections = self.insect_tracks[insect_position][3]
            last_detected_frame_position = self.find_last_detected_frame(insect_detections)
            _, last_x, last_y, _ = insect_detections[last_detected_frame_position][:4]

            if self.detected_on_edge(last_x, last_y) is True:
                self.save_track(insect_position)
                LOGGER.info(f'Insect {insect_num} was detected on the edge. Insect track saved')
                return True
            else:
                return False
        else:
            return False
     

    def record_DL_detections(self, 
                             mapped_frame_num: int, 
                             dl_associated_detections: np.ndarray) -> np.ndarray:

        recorded_info = []

        

        for detection in dl_associated_detections:
            
            _insect_num = int((detection[0]))
            _x = int((detection[1]))
            _y = int((detection[2]))
            _species = int(detection[4])
            _flower = self._flower_id_at_position(_x, _y)
            _area = int(detection[3]) if len(detection) > 3 else None
            box_w = float(detection[6]) if len(detection) > 6 else None
            box_h = float(detection[7]) if len(detection) > 7 else None
            insect_position = self._find_track_position(_insect_num)
            if insect_position is None:
                continue  # track already saved/removed; skip silently
            if self.track_sources.get(_insect_num) == "fgbg" and _insect_num not in self.dl_confirmed_tracks:
                self.insect_tracks[insect_position][2] = self.tracking_insects[_species]
                self.track_species[_insect_num] = _species
                self.dl_confirmed_tracks.add(_insect_num)
                self.low_confidence_hits.pop(_insect_num, None)
                self.rebuild_trajectory = True
                LOGGER.info(f'{_insect_num} track verified')

            self._vote_species(_insect_num, insect_position, _species, float(detection[5]))

            if self.compressed_video:
                if self.continious_edge_analysis and self.check_compressed_video_jump(mapped_frame_num, _insect_num):
                    continue

                if self.check_time_jump(mapped_frame_num):
                    if not self.evaluate_missing_insect(_insect_num, mapped_frame_num, insect_position):
                        continue

            recorded_info.append([_insect_num, _x, _y,])
            # Re-fetch position in case the list was modified by evaluate_missing_insect.
            insect_position = self._find_track_position(_insect_num)
            if insect_position is None:
                continue
            yolo_x, yolo_y, yolo_w, yolo_h = self._yolo_bbox_from_detection(_x, _y, box_w, box_h)
            insect_record = [mapped_frame_num, _x, _y, _flower, _area, "dl", float(detection[5])]
            if self.record_yolo_bbox:
                insect_record.extend([yolo_x, yolo_y, yolo_w, yolo_h])
            self.insect_tracks[insect_position][3].append(insect_record)
            self.active_tracks.append(_insect_num)
            self.missing_counts[_insect_num] = 0

        return None

    def _vote_species(self, insect_num: int, insect_position: int, species: int, confidence: float) -> None:
        """Track-level species by confidence-weighted vote over every DL hit.
        One early misclassification does not fix a track's species for life: the class with the most accumulated confidence
        wins, and the tracker's species map follows it. The id encoded in
        the filename keeps the species it was born with."""
        votes = self.species_votes.setdefault(insect_num, {})
        votes[species] = votes.get(species, 0.0) + max(0.0, confidence)
        winner = max(votes, key=votes.get)
        if self.track_species.get(insect_num) != winner and 0 <= winner < len(self.tracking_insects):
            self.track_species[insect_num] = winner
            self.insect_tracks[insect_position][2] = self.tracking_insects[winner]

    def record_low_confidence_detections(self, 
                                         low_conf_associated_detections: np.ndarray) -> None:
        if low_conf_associated_detections is None or len(low_conf_associated_detections) == 0:
            return
        for detection in low_conf_associated_detections:
            _insect_num = int(detection[0])
            if _insect_num in self.dl_confirmed_tracks:
                continue
            if _insect_num in getattr(self, "lowconf_track_ids", ()):
                continue   # already written as a "dl_low" row this frame; do not count it twice
            conf = float(detection[5]) if len(detection) > 5 and detection[5] is not None else None
            if conf is None:
                continue
            self.low_confidence_hits.setdefault(_insect_num, []).append(conf)

        return None
    

    def record_missing(self,
                       mapped_frame_num: int, 
                       missing_insects:np.ndarray) -> None:
        
        for insect in missing_insects:
            _insect_num = int(insect)
            insect_position = self._find_track_position(_insect_num)
            if insect_position is None:
                continue  # already saved/removed; nothing to update

            active_but_missing = self.evaluate_missing_insect(_insect_num, mapped_frame_num, insect_position)
            if active_but_missing:
                self.missing_tracks.append(_insect_num)

            # Re-check position: evaluate_missing_insect may have called save_track
            # which removes the record, making the old index stale.
            insect_position = self._find_track_position(_insect_num)
            if insect_position is None:
                continue

            insect_record = [mapped_frame_num, None, None, None, None, None, None]
            if self.record_yolo_bbox:
                insect_record.extend([None, None, None, None])
            self.insect_tracks[insect_position][3].append(insect_record)
            self.missing_counts[_insect_num] = self.missing_counts.get(_insect_num, 0) + 1

        return None
    
    def evaluate_missing_insect(self, 
                                insect_num: int,
                                mapped_frame_num: int, 
                                insect_position: int):

        active_but_missing = False

        
        insect_detections = self.insect_tracks[insect_position][3]
        last_detected_frame_position = self.find_last_detected_frame(insect_detections)
        last_detected_frame, last_x, last_y, last_flower = insect_detections[last_detected_frame_position][:4]

        last_detected_along_edge = self.detected_on_edge(last_x, last_y)
        no_of_missing_frames = self.missing_counts.get(insect_num, mapped_frame_num - last_detected_frame)

        
        if ((last_detected_along_edge is True) and (no_of_missing_frames > self.max_occlusions_edge)):
            self.save_track(insect_position)

        elif (no_of_missing_frames > self.max_occlusions) and (last_flower is None):
            self.save_track(insect_position)

        elif (no_of_missing_frames > self.max_occlusions_on_flower) and (last_flower is not None):
            self.save_track(insect_position)
        else:
            active_but_missing = True
            # self.missing_tracks.append(insect_num)
            
        return active_but_missing
    
    def _find_track_position(self, track_id: int) -> int | None:
        """
        Return the index of *track_id* inside ``self.insect_tracks``, or
        ``None`` if the track cannot be found.

        Using this helper instead of the raw ``next(..., None)`` + ``int()``
        pattern avoids a ``TypeError: int() argument must be a string, a
        bytes-like object or a real number, not 'NoneType'`` crash whenever
        a track ID is referenced that has already been saved/removed.

        Backed by ``self.track_index`` for O(1) lookups on the common path.
        insect_tracks is append-only within a run, so a cached index never
        goes stale; the linear scan below only runs as a defensive fallback
        (e.g. if the cache and list ever drift) and re-syncs the cache.
        """
        index = self.track_index.get(track_id)
        if index is not None and 0 <= index < len(self.insect_tracks) and self.insect_tracks[index][0] == track_id:
            return index

        for i, record in enumerate(self.insect_tracks):
            if record[0] == track_id:
                self.track_index[track_id] = i
                return i
        LOGGER.warning(f"Track ID {track_id} not found in insect_tracks.")
        return None

    def find_last_detected_frame(self, insect_detections: list) -> int:
        """
        Iterate backwards over *insect_detections* and return the index of the
        last record that has valid (non-``None``) x and y coordinates.

        If no valid record is found (e.g. every frame in the track is a
        missing-frame placeholder), index 0 is returned as a safe fallback and
        a warning is logged.
        """
        for i in range(len(insect_detections) - 1, -1, -1):
            nested_list = insect_detections[i]
            if len(nested_list) >= 3 and nested_list[1] is not None and nested_list[2] is not None:
                return i
        # Fallback: no valid frame found — return 0 to avoid a None-index crash.
        LOGGER.warning(
            "find_last_detected_frame: no record with valid (x, y) found; "
            "falling back to index 0."
        )
        return 0
            
    def is_valid_position(self, x, y):
        """
        Returns True if (x, y) passes the include/exclude box filters:

        Args:
            x (float): X-coordinate of the point.
            y (float): Y-coordinate of the point.
            include_box (list): [x_min, y_min, x_max, y_max] for inclusion.
            exclude_box (list): [x_min, y_min, x_max, y_max] for exclusion.
            use_include_box (bool): Enable/disable include filtering.
            use_exclude_box (bool): Enable/disable exclude filtering.

        Returns:
            bool: True if point is valid based on filters, False otherwise.
        """
        # Check include box
        if self.spatial_filtering.use_include_zone:
            x_min, y_min, x_max, y_max = self.spatial_filtering.include_zone_coord
            if not (x_min <= x <= x_max and y_min <= y <= y_max):
                LOGGER.debug(f"Point ({x}, {y}) is outside the include box.")
                return False  # Outside include zone

        # Check exclude box
        if self.spatial_filtering.use_exclude_zone:
            x_min, y_min, x_max, y_max = self.spatial_filtering.exclude_zone_coord
            if x_min <= x <= x_max and y_min <= y <= y_max:
                LOGGER.debug(f"Point ({x}, {y}) is inside the exclude box.")
                return False  # Inside exclude zone

        return True

    def _yolo_bbox_from_detection(self, center_x, center_y, box_w, box_h):
        if not self.record_yolo_bbox:
            return None, None, None, None
        if box_w is None or box_h is None or self.width <= 0 or self.height <= 0:
            return None, None, None, None
        return (
            float(center_x) / float(self.width),
            float(center_y) / float(self.height),
            float(box_w) / float(self.width),
            float(box_h) / float(self.height),
        )
            
    
    def _stage_new_candidates(self,
                              new_insect_detections: np.ndarray,
                              nframe: int,
                              mapped_frame_num: int,
                              source: str = "dl") -> None:
        """
        Record this frame's "new insect" detections as pending candidates
        rather than creating tracks immediately. A detection either matches
        an existing pending candidate by proximity (incrementing its hit
        count) or starts a new one with hits=1. Positions still covered by
        an already-active track are dropped here, same as the old
        record_new_insect did, so a real track's own re-detections never
        spawn a shadow pending candidate next to it.
        """
        for detection in new_insect_detections:
            _x = float(detection[0])
            _y = float(detection[1])

            if not self.is_valid_position(_x, _y):
                continue
            if (self.active_tracks or self.missing_tracks) and self._is_near_existing_track(_x, _y):
                self.track_stats[f"cand_suppressed_{source}"] += 1
                if self.new_track_suppress_scale > 0 and not (self.active_tracks and self._is_near_existing_track(_x, _y, legacy=True)):
                    self.track_stats[f"cand_suppressed_{source}_by_suppress_scale"] += 1
                continue

            hit = self._candidate_hit_from_detection(detection, nframe, mapped_frame_num, source)

            match_id = self._find_pending_match(_x, _y)
            if match_id is not None:
                candidate = self.pending_candidates[match_id]
                same_frame = nframe == candidate["last_seen_frame"]
                if same_frame:
                    if self._candidate_hit_preferred(hit, candidate["history"][-1]):
                        old_source = candidate["history"][-1]["source"]
                        candidate["x"], candidate["y"] = _x, _y
                        candidate["area"] = hit["area"]
                        candidate["confidence"] = hit["confidence"]
                        candidate["box_w"] = hit["box_w"]
                        candidate["box_h"] = hit["box_h"]
                        candidate["history"][-1] = hit
                        if old_source != source:
                            candidate[f"{old_source}_hits"] = max(0, candidate.get(f"{old_source}_hits", 0) - 1)
                            candidate[f"{source}_hits"] = candidate.get(f"{source}_hits", 0) + 1
                else:
                    # Track observed speed (px/frame) from this hit before
                    # overwriting position, so the gate can widen for a
                    # candidate that is genuinely moving (see
                    # new_track_pending_speed_multiplier above).
                    frame_gap = max(1, nframe - candidate["last_seen_frame"])
                    dist_moved = math.hypot(_x - candidate["x"], _y - candidate["y"])
                    candidate["speed"] = dist_moved / frame_gap
                    candidate["x"], candidate["y"] = _x, _y
                    candidate["hits"] += 1
                    candidate["last_seen_frame"] = nframe
                    candidate["area"] = hit["area"]
                    candidate["confidence"] = hit["confidence"]
                    candidate["box_w"] = hit["box_w"]
                    candidate["box_h"] = hit["box_h"]
                    candidate["history"].append(hit)
                    candidate[f"{source}_hits"] = candidate.get(f"{source}_hits", 0) + 1
                # A DL sighting is stronger evidence than an FGBG one; let
                # it upgrade a pending candidate that started from FGBG
                # alone rather than being dropped as "already pending".
                if source == "dl":
                    candidate["source"] = "dl"
                    candidate["species"] = hit["species"]
            else:
                self._next_candidate_id += 1
                self.track_stats[f"cand_started_{source}"] += 1
                self.pending_candidates[self._next_candidate_id] = {
                    "x": _x, "y": _y, "species": hit["species"], "source": source,
                    "hits": 1, "last_seen_frame": nframe, "speed": 0.0,
                    "first_nframe": nframe, "first_mapped_frame_num": mapped_frame_num,
                    "area": hit["area"], "confidence": hit["confidence"],
                    "box_w": hit["box_w"], "box_h": hit["box_h"],
                    "history": [hit],
                    "dl_hits": 1 if source == "dl" else 0,
                    "fgbg_hits": 1 if source == "fgbg" else 0,
                }

        return None

    def _candidate_hit_from_detection(self,
                                      detection: np.ndarray,
                                      nframe: int,
                                      mapped_frame_num: int,
                                      source: str) -> dict:
        return {
            "nframe": int(nframe),
            "mapped_frame_num": int(mapped_frame_num),
            "x": float(detection[0]),
            "y": float(detection[1]),
            "species": 0 if len(detection) == 3 else int(detection[3]),
            "area": float(detection[2]) if len(detection) > 2 else None,
            "confidence": float(detection[4]) if len(detection) > 4 else None,
            "box_w": float(detection[5]) if len(detection) > 5 else None,
            "box_h": float(detection[6]) if len(detection) > 6 else None,
            "source": source,
        }

    def _candidate_hit_preferred(self, new_hit: dict, old_hit: dict) -> bool:
        source_rank = {"fgbg": 0, "dl": 1}
        new_rank = source_rank.get(new_hit["source"], 0)
        old_rank = source_rank.get(old_hit["source"], 0)
        if new_rank != old_rank:
            return new_rank > old_rank

        new_conf = new_hit.get("confidence")
        old_conf = old_hit.get("confidence")
        if new_conf is not None or old_conf is not None:
            return (new_conf or 0.0) > (old_conf or 0.0)

        return (new_hit.get("area") or 0.0) > (old_hit.get("area") or 0.0)

    def _pending_gate(self, candidate: dict) -> float:
        speed = candidate.get("speed", 0.0)
        return self.new_track_pending_match_distance + self.new_track_pending_speed_multiplier * speed

    def _find_pending_match(self, x: float, y: float) -> int | None:
        best_id, best_dist = None, None
        for candidate_id, candidate in self.pending_candidates.items():
            dist = math.hypot(x - candidate["x"], y - candidate["y"])
            if dist <= self._pending_gate(candidate) and (best_dist is None or dist < best_dist):
                best_id, best_dist = candidate_id, dist
        return best_id

    @staticmethod
    def reversal_fraction(points: list) -> float | None:
        """Share of consecutive step pairs that turn back on themselves
        (angle between steps over about 107 degrees). Steps under one pixel
        are noise and skipped. None when there are fewer than two usable
        pairs, so a short history is never judged."""
        steps = []
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            dx, dy = x1 - x0, y1 - y0
            if math.hypot(dx, dy) >= 1.0:
                steps.append((dx, dy))
        pairs = list(zip(steps, steps[1:]))
        if len(pairs) < 2:
            return None
        back = sum(1 for (ax, ay), (bx, by) in pairs
                   if ax * bx + ay * by < -0.3 * math.hypot(ax, ay) * math.hypot(bx, by))
        return back / len(pairs)

    def _reverses_too_often(self, candidate: dict) -> bool:
        limit = getattr(self, "new_track_reversal_max", 0.0)
        if not limit or candidate.get("source") != "fgbg":
            return False
        history = candidate.get("history", [])
        if len(history) < 4:
            return False
        fraction = self.reversal_fraction([(h["x"], h["y"]) for h in history])
        return fraction is not None and fraction > limit

    def _base_hits(self, source: str) -> int:
        return self.new_track_min_hits_dl if source == "dl" else self.new_track_min_hits_fgbg

    def _required_hits(self, source: str, scene_activity_scale: float) -> int:
        base = self._base_hits(source)
        if source == "dl" and not self.new_track_activity_applies_to_dl:
            return max(1, base)
        extra = round(max(0.0, scene_activity_scale - 1.0) * self.new_track_activity_hit_growth)
        return max(1, base + extra)

    def _candidate_activity(self, candidate: dict, scene_activity_scale: float) -> float:
        """Activity scale used for this candidate: the cell around it when
        local activity is on, otherwise the frame-wide figure."""
        if self.activity_lookup is not None and candidate.get("source") == "fgbg":
            try:
                return float(self.activity_lookup(candidate["x"], candidate["y"]))
            except Exception:
                return scene_activity_scale
        return scene_activity_scale

    def _graduate_pending_candidates(self,
                                     frame: np.ndarray,
                                     nframe: int,
                                     mapped_frame_num: int,
                                     scene_activity_scale: float) -> list:
        """
        Promote pending candidates that have accumulated enough hits into
        real tracks, and drop ones that haven't been re-matched recently
        (they simply never become a track - the actual false-positive
        suppression). required_hits rises with scene_activity_scale, so a
        wind gust raises the bar for what counts as "persistent enough"
        without ever hard-zeroing new-track creation the way the old
        max_fgbg_candidates guard did.
        """
        graduated_info = []
        resolved_ids = []

        for candidate_id, candidate in self.pending_candidates.items():
            activity = self._candidate_activity(candidate, scene_activity_scale)
            expired = (nframe - candidate["last_seen_frame"]) > self.new_track_pending_expiry_frames
            if not expired and self.new_track_pending_max_age_frames is not None:
                expired = (nframe - candidate["first_nframe"]) > self.new_track_pending_max_age_frames
            if expired:
                src = candidate["source"]
                hits_now = candidate.get(f"{src}_hits", candidate["hits"])
                self.track_stats[f"cand_expired_{src}"] += 1
                if self._base_hits(src) <= hits_now < self._required_hits(src, activity):
                    # Seen often enough for a calm scene; the activity-raised
                    # bar is what lost it. The cost of the busy-scene rule.
                    self.track_stats[f"cand_lost_to_activity_bar_{src}"] += 1
                resolved_ids.append(candidate_id)
                continue

            required = self._required_hits(candidate["source"], activity)
            if candidate["source"] == "fgbg" and not self.allow_fgbg_new_tracks:
                continue
            source_hits = candidate.get(f"{candidate['source']}_hits", candidate["hits"])
            if source_hits >= required:
                if self._reverses_too_often(candidate):
                    self.track_stats[f"cand_rejected_reversal_{candidate['source']}"] += 1
                    resolved_ids.append(candidate_id)      # foliage-like: never becomes a track
                    continue
                candidate["_birth"] = {"required": required, "base": self._base_hits(candidate["source"]),
                                       "activity": activity, "frame_activity": scene_activity_scale,
                                       "graduated_nframe": nframe}
                info = self._create_track_from_candidate(frame, mapped_frame_num, candidate)
                if info is not None:
                    graduated_info.append(info)
                resolved_ids.append(candidate_id)

        for candidate_id in resolved_ids:
            del self.pending_candidates[candidate_id]

        return graduated_info

    def _create_track_from_candidate(self, frame: np.ndarray, mapped_frame_num: int, candidate: dict) -> list | None:
        _x, _y = int(round(candidate["x"])), int(round(candidate["y"]))

        # Re-check against active tracks at graduation time too: a real
        # track may have appeared/moved into range during the frames this
        # candidate spent pending.
        if (self.active_tracks or self.missing_tracks) and self._is_near_existing_track(_x, _y):
            self.track_stats[f"cand_dropped_at_graduation_{candidate['source']}"] += 1
            return None

        if self.online_relink_frames > 0 and self.deferred_saves:
            _hist = candidate.get("history") or []
            _rows = sorted((self._track_record_from_candidate_hit(h) for h in _hist), key=lambda r: r[0])
            if _rows:
                resumed = self._try_relink_to_deferred(mapped_frame_num, candidate, _rows)
                if resumed is not None:
                    self.track_stats["tracks_relinked_online"] += 1
                    return resumed

        self.insect_count += 1
        _species = candidate["species"]
        _species_name = self.tracking_insects[_species]

        if self.compressed_video is True and self.compressed_time_as_filename is False:
            _insect_num = self.generate_insect_num(mapped_frame_num, _species)
        else:
            _insect_num = self.generate_insect_num(candidate["first_nframe"], _species)

        LOGGER.info(
            f'New {_species_name} detected: {_insect_num} '
            f'(confirmed after {candidate["hits"]} sighting(s))'
        )
        if self.save_insect_snapshots:
            self.manual_verification(frame, _insect_num, [_x, _y], _species_name)

        history = candidate.get("history") or [{
            "mapped_frame_num": mapped_frame_num,
            "x": candidate["x"],
            "y": candidate["y"],
            "area": candidate["area"],
            "source": candidate["source"],
            "confidence": candidate["confidence"],
            "box_w": candidate["box_w"],
            "box_h": candidate["box_h"],
        }]
        records = [self._track_record_from_candidate_hit(hit) for hit in history]
        records.sort(key=lambda row: row[0])
        insect_record_new = [_insect_num, records[0][0], _species_name, records]
        self._log_track_birth(_species_name, _insect_num, records[0][0], candidate)
        self.insect_tracks.append(insect_record_new)
        self.track_index[_insect_num] = len(self.insect_tracks) - 1
        self.active_tracks.append(_insect_num)
        self.track_sources[_insect_num] = candidate["source"]
        self.track_species[_insect_num] = int(_species)
        self.missing_counts[_insect_num] = 0

        return [_insect_num, _species, _x, _y]

    def _log_track_birth(self, species_name: str, insect_num: int, first_frame, candidate: dict) -> None:
        """One row per new track in <video>_track_birth.csv, plus the run
        counters: how the track started (source, sightings needed vs seen,
        activity at the time). Written when the track is created, so tracks
        later discarded for being short are included too."""
        birth = candidate.get("_birth") or {}
        src = candidate["source"]
        seen = candidate.get(f"{src}_hits", candidate.get("hits"))
        self.track_stats[f"tracks_born_{src}"] += 1
        extra = max(0, int(birth.get("required", 0)) - int(birth.get("base", 0)))
        if extra:
            self.track_stats[f"tracks_born_{src}_after_extra_hits"] += 1
        row = [f"{species_name}_{insect_num}", first_frame, birth.get("graduated_nframe", ""), src,
               seen, birth.get("base", ""), birth.get("required", ""),
               round(float(birth.get("activity", 1.0)), 3), round(float(birth.get("frame_activity", 1.0)), 3)]
        try:
            video_name = Path(self.video_source).stem if self.video_source else Path(self.output_directory).name
            path = os.path.join(self.output_directory, f"{video_name}_track_birth.csv")
            new_file = not self._birth_header_written and not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["track", "first_frame", "graduated_frame", "source", "sightings",
                                "sightings_base", "sightings_required", "activity_local", "activity_frame"])
                w.writerow(row)
            self._birth_header_written = True
        except OSError as exc:  # diagnostics only
            LOGGER.debug(f"Could not write track birth row: {exc}")

    def settings_snapshot(self) -> dict:
        """The optional tracking rules in force, for run_summary.json."""
        return {
            "new_track_suppress_scale": self.new_track_suppress_scale,
            "new_track_activity_applies_to_dl": self.new_track_activity_applies_to_dl,
            "trim_trailing_missing": self.trim_trailing_missing,
            "local_activity": self.activity_lookup is not None,
            "new_track_min_hits_dl": self.new_track_min_hits_dl,
            "new_track_min_hits_fgbg": self.new_track_min_hits_fgbg,
            "new_track_activity_hit_growth": self.new_track_activity_hit_growth,
            "new_track_reversal_max": self.new_track_reversal_max,
            "new_track_pending_expiry_frames": self.new_track_pending_expiry_frames,
            "online_relink_frames": self.online_relink_frames,
            "min_track_length": self.min_track_length,
            "verified_confidence_ratio_threshold": self.verified_confidence_ratio_threshold,
            "stationary_verified_max_displacement": self.stationary_verified_max_displacement,
            "stationary_verified_min_spread": self.stationary_verified_min_spread,
            "stationary_verified_spread_window": self.stationary_verified_spread_window,
        }

    def flush_deferred_saves(self, current_frame: int | None, everything: bool = False) -> None:
        """Write held tracks whose relink window has passed (or all of them,
        at the end of a video)."""
        for track_id, ended in list(self.deferred_saves.items()):
            if everything or current_frame - ended > self.online_relink_frames:
                del self.deferred_saves[track_id]
                position = self._find_track_position(track_id)
                if position is not None and track_id not in self.saved_track_ids:
                    self.save_track(position, _force=True)

    def _try_relink_to_deferred(self, mapped_frame_num: int, candidate: dict, history_rows: list) -> list | None:
        """If a track that just ended is close
        enough to where this new candidate starts (same species, within the
        window, within roughly one and a half jump distances), carry on that
        track instead of starting a new one. The gap becomes missing rows,
        exactly as if it had been a long occlusion. Returns the same info
        row a new track would, or None for no match."""
        if not self.deferred_saves:
            return None
        first = history_rows[0]
        best = None
        for track_id in self.deferred_saves:
            position = self._find_track_position(track_id)
            if position is None:
                continue
            rows = self.insect_tracks[position][3]
            last_idx = self.find_last_detected_frame(rows)
            last = rows[last_idx]
            if last[1] is None:
                continue
            gap = first[0] - last[0]
            if gap <= 0 or gap > self.online_relink_frames + self.max_occlusions:
                continue
            if self.track_species.get(track_id) != candidate["species"]:
                continue
            distance = float(np.hypot(first[1] - last[1], first[2] - last[2]))
            if distance <= self.new_track_pending_match_distance * 1.5 and (best is None or distance < best[0]):
                best = (distance, track_id, position, last[0])
        if best is None:
            return None
        _, track_id, position, last_frame = best
        rows = self.insect_tracks[position][3]
        existing_last_row_frame = rows[-1][0]
        width = len(rows[-1])
        for frame_no in range(int(existing_last_row_frame) + 1, int(first[0])):
            if first[0] - existing_last_row_frame > 5000:
                break
            rows.append([frame_no] + [None] * (width - 1))
        rows.extend(history_rows)
        del self.deferred_saves[track_id]
        self.active_tracks.append(track_id)
        self.missing_counts[track_id] = 0
        self.rebuild_trajectory = True
        LOGGER.info(f"Track {track_id} resumed after {int(first[0] - last_frame)} frames (online relink)")
        return [track_id, int(candidate["species"]), int(round(candidate["x"])), int(round(candidate["y"]))]

    def _track_record_from_candidate_hit(self, hit: dict) -> list:
        _x, _y = int(round(hit["x"])), int(round(hit["y"]))
        yolo_x, yolo_y, yolo_w, yolo_h = self._yolo_bbox_from_detection(
            _x, _y, hit.get("box_w"), hit.get("box_h")
        )
        record = [
            hit["mapped_frame_num"],
            _x,
            _y,
            None,
            hit.get("area"),
            hit.get("source"),
            hit.get("confidence"),
        ]
        if self.record_yolo_bbox:
            record.extend([yolo_x, yolo_y, yolo_w, yolo_h])
        return record

    # A track that has missed more frames than this no longer blocks new
    # tracks beside its last position (it may be a different insect by now).
    SUPPRESS_MAX_MISSING_FRAMES = 10

    def _suppress_radius(self, area, scale: float | None = None) -> float:
        """Radius around a track within which a new candidate is a duplicate:
        the fixed new_track_distance_thresh, plus (when new_track_suppress_scale
        is set) that many equivalent blob diameters of the track's own insect."""
        radius = float(self.new_track_distance_thresh)
        scale = self.new_track_suppress_scale if scale is None else scale
        if scale > 0 and area is not None:
            try:
                area = float(area)
            except (TypeError, ValueError):
                return radius
            if area > 0:
                radius += scale * 2.0 * math.sqrt(area / math.pi)
        return radius

    def _is_near_existing_track(self, x: int, y: int, legacy: bool = False) -> bool:
        """legacy=True applies the basic rule (fixed radius, tracks detected
        this frame only), used to count how many candidates the wider
        new_track_suppress_scale rule suppressed on top of it."""
        scale = 0.0 if legacy else self.new_track_suppress_scale
        for insect_id in self.active_tracks:
            insect_position = self._find_track_position(insect_id)
            if insect_position is None:
                continue
            rows = self.insect_tracks[insect_position][3]
            last_record = rows[-1]
            last_x, last_y = last_record[1], last_record[2]
            if last_x is None or last_y is None:
                continue
            area = last_record[4] if len(last_record) > 4 else None
            if area is None and scale > 0:
                area = rows[self.find_last_detected_frame(rows)][4]
            if math.hypot(x - last_x, y - last_y) <= self._suppress_radius(area, scale):
                return True
        if scale > 0:
            # Tracks that missed this frame still own the insect they were on.
            for insect_id in self.missing_tracks:
                if self.missing_counts.get(insect_id, 0) > self.SUPPRESS_MAX_MISSING_FRAMES:
                    continue
                insect_position = self._find_track_position(insect_id)
                if insect_position is None:
                    continue
                rows = self.insect_tracks[insect_position][3]
                last = rows[self.find_last_detected_frame(rows)]
                if last[1] is None or last[2] is None:
                    continue
                area = last[4] if len(last) > 4 else None
                if math.hypot(x - last[1], y - last[2]) <= self._suppress_radius(area, scale):
                    return True
        return False


    def generate_insect_num(self,
                            nframe: int,
                            species: int) -> int:
        
        """
        Encodes the insect number based on recording time, species, and insect count.
        The number is structured to allow sorting in ascending order based on recording time.

        Args:
            nframe (int): The frame number of the recording.
            species (int): The species identifier (0-indexed).

        Returns:
            int: The encoded insect number.
        """
        # Calculate time from frame number
        current_time = int(nframe / self.fps)  # Time in seconds
        hours = current_time // 3600
        minutes = (current_time % 3600) // 60
        seconds = current_time % 60

        # Format each component
        time_str = f"{hours:02d}{minutes:02d}{seconds:02d}"  # HHMMSS
        species_str = f"{species+1:01d}"  # SS (species)
        count_str = f"{self.insect_count:05d}"  # CCCC (insect count)

        # Concatenate to form the encoded insect number
        return int(f"{species_str}{count_str}{time_str}")
  

    def manual_verification(self, 
                            frame: np.ndarray, 
                            insect_num: int, 
                            coords: list,
                            species: str)-> None:
        
        _insect_image = frame[max(coords[1]-50,1):min(coords[1]+50,self.height-1), max(coords[0]-50,1):min(coords[0]+50,self.width-1)]
        _filename= str(species)+'_'+str(insect_num)+'_img.png'
        cv2.imwrite(os.path.join(self.output_directory, os.path.basename(self.output_directory))+'_'+str(_filename), _insect_image)
        LOGGER.info(f'New {species} was detected. Insect image saved: {_filename}')

        return None
   
    

    def save_track(self,
                   insect_position: int,
                   _force: bool = False) -> None:

        insect_record = self.insect_tracks[insect_position]
        insect_num = str(insect_record[0])
        insect_species = insect_record[2]
        insect_track = insect_record[3]
        track_id = int(insect_record[0])

        if track_id in self.saved_track_ids:
            # insect_tracks is append-only (never pruned), so the same track
            # can be reached twice in one run — e.g. save_track() is called
            # from evaluate_missing_insect() once its occlusion budget is
            # exceeded, and again from save_inprogress_tracks() at end of
            # video if the caller doesn't already know it was saved. Without
            # this guard the second call re-writes the CSV and appends a
            # second row to verification_Info.csv for the same track.
            LOGGER.debug(f'Track {insect_species}_{insect_num} already saved; skipping duplicate save.')
            return None

        if self.online_relink_frames > 0 and not _force:
            # Hold the finished track; flush_deferred_saves() writes it once
            # the window has passed with no track restarting beside it.
            self.deferred_saves.setdefault(track_id, self.last_recorded_frame_number)
            return None

        LOGGER.info(f'Saving insect track: {insect_species}_{insect_num}')

        detected_positions = len([record[1] for record in insect_track if record[1] is not None])
        # min_track_length counts frames something actually detected the insect.
        # A "dl_low" row (lowconf_fill) is a position carried by a weak box
        # beside the expected spot, not evidence: at most lowconf_fill_max_frames
        # of them in a row could otherwise let a short blip reach the minimum.
        real_detections = sum(1 for record in insect_track
                              if record[1] is not None and not (len(record) > 5 and record[5] == "dl_low"))
        if self.trim_trailing_missing and detected_positions:
            last_valid = max(i for i, record in enumerate(insect_track) if record[1] is not None)
            self.track_stats["trailing_rows_trimmed"] += len(insect_track) - 1 - last_valid
            insect_track = insect_track[:last_valid + 1]
        if real_detections >= self.min_track_length:
            filename = str(insect_species)+'_'+str(insect_num)

            # Verification status has to be known before we pick where to
            # write the track, so it can be routed into an "unverified"
            # subfolder rather than the main output folder. Indices 1/5/6
            # (position/detection_method/confidence) are unaffected by the
            # yolo-bbox padding below, so this is safe to compute first.
            dl_confirmed_ratio = self._dl_confirmed_ratio(insect_track, track_id)
            track_length, detected_frames, distance, displacement = self._track_metrics(insect_track)
            # dl_confirmed_ratio's numerator/denominator both include
            # floor-cleared low-confidence hits, which accumulate against a
            # track's *missing* frames too (see low_conf_associated_detections
            # in insect_tracker.py) - a track can rack up dozens of these
            # while lost and never once clear detection_confidence. Requiring
            # at least one real (>=detection_confidence) DL hit keeps such
            # noise-only tracks out of "verified" regardless of ratio.
            has_confirmed_dl_hit = bool(self._dl_confidence_values(insect_track))
            spread = self._track_spread(insect_track)
            spread_windowed = self._track_spread(
                insect_track, self.stationary_verified_spread_window or DEFAULT_SPREAD_WINDOW)
            verified_before_spread_rule = (
                has_confirmed_dl_hit
                and bool(dl_confirmed_ratio)
                and dl_confirmed_ratio >= self.verified_confidence_ratio_threshold
                and not self._stationary_full_dl_ratio_track(dl_confirmed_ratio, displacement)
            )
            static = is_static_track(
                spread_windowed if self.stationary_verified_spread_window > 0 else spread,
                self.stationary_verified_min_spread)
            verified = verified_before_spread_rule and not static
            if verified_before_spread_rule and static:
                self.track_stats["verified_blocked_static"] += 1

            if verified:
                save_directory = self.output_directory
            else:
                save_directory = os.path.join(self.output_directory, 'unverified')
                os.makedirs(save_directory, exist_ok=True)

            output_filepath = os.path.join(save_directory, os.path.basename(self.output_directory))+'_'+str(filename)+'.csv'
            insect_track = [
                record + [None] * (self.insect_record_length - len(record))
                if len(record) < self.insect_record_length
                else record
                for record in insect_track
            ]

            with open(output_filepath, 'w', encoding="utf-8") as f:
                if self.record_yolo_bbox:
                    f.write('nframe,x,y,flower,insect_area,detection_method,confidence,yolo_x,yolo_y,yolo_w,yolo_h\n')
                else:
                    f.write('nframe,x,y,flower,insect_area,detection_method,confidence\n')
                for record in insect_track:
                    if self.record_yolo_bbox:
                        f.write(
                            f"{record[0]},{record[1]},{record[2]},{record[3]},{record[4]},{record[5]},{record[6]},"
                            f"{record[7]},{record[8]},{record[9]},{record[10]}\n"
                        )
                    else:
                        f.write(f"{record[0]},{record[1]},{record[2]},{record[3]},{record[4]},{record[5]},{record[6]}\n")

            if self.compressed_video is True:
                interpolated_output_filepath = os.path.join(save_directory, os.path.basename(self.output_directory))+'_'+str(filename)+'-post_processed.csv'

                with open(interpolated_output_filepath, 'w', encoding="utf-8") as f:
                    insect_track = self.process_and_interpolate_track(insect_track)
                    if self.record_yolo_bbox:
                        f.write('nframe,x,y,flower,insect_area,detection_method,confidence,yolo_x,yolo_y,yolo_w,yolo_h\n')
                    else:
                        f.write('nframe,x,y,flower,insect_area,detection_method,confidence\n')
                    for record in insect_track:
                        if self.record_yolo_bbox:
                            f.write(
                                f"{record[0]},{record[1]},{record[2]},{record[3]},{record[4]},{record[5]},{record[6]},"
                                f"{record[7]},{record[8]},{record[9]},{record[10]}\n"
                            )
                        else:
                            f.write(f"{record[0]},{record[1]},{record[2]},{record[3]},{record[4]},{record[5]},{record[6]}\n")

            


            LOGGER.info(f'Completed tracking {insect_species}_{insect_num}. Insect track saved: {filename}')
            # Union of (a) DL confidences recorded into the track's own
            # frames and (b) sub-threshold DL associations held aside while
            # the track was unconfirmed. For a verified track (b) is empty
            # (popped in record_DL_detections once confirmed); for an
            # unconfirmed FGBG-sourced track (a) is empty (fgbg records
            # carry confidence=None); for an unconfirmed DL-sourced track
            # (source can be "dl" - see graduate_new_track/track_sources)
            # (a) also holds real confidences. dl_detection_count therefore means "DL detections
            # associated with this track", on every path.
            conf_values = self._dl_confidence_values(insect_track)
            conf_values += self.low_confidence_hits.pop(track_id, None) or []
            conf_values += [float(r[6]) for r in insect_track if len(r) > 6 and r[5] == "dl_low" and r[6] is not None]
            if conf_values:
                max_conf = max(conf_values)
                confidence_mean = statistics.fmean(conf_values)
                confidence_median = statistics.median(conf_values)
                dl_detection_count = len(conf_values)
            else:
                max_conf = confidence_mean = confidence_median = None
                dl_detection_count = 0
            trait_score, trait_label = self._trait_score(insect_track)
            dl_attempts_n = self.dl_attempts.pop(track_id, 0)
            dl_hits_n = self.dl_hits.pop(track_id, 0)
            track_filename = (
                os.path.basename(output_filepath) if verified
                else 'unverified/' + os.path.basename(output_filepath)     # the same on every system
            )
            self._append_verification_info(
                track_filename,
                verified,
                max_conf,
                track_length,
                detected_frames,
                distance,
                displacement,
                dl_confirmed_ratio,
                trait_score,
                trait_label,
                confidence_mean,
                confidence_median,
                dl_detection_count,
                dl_attempts_n,
                dl_hits_n,
                spread,
                *self._verifier_score({
                    "dl_confirmed_ratio": dl_confirmed_ratio, "dl_attempts": dl_attempts_n, "dl_hits": dl_hits_n,
                    "track_length": track_length, "detected_frames": detected_frames,
                    "distance": distance, "displacement": displacement,
                    "confidence_mean": confidence_mean, "dl_detection_count": dl_detection_count,
                }),
                spread_windowed=spread_windowed,
            )
            if self.appearance is not None:
                vec = self.appearance.mean(track_id)
                if vec is not None:
                    self.appearance_by_file[Path(output_filepath).stem] = vec
                self.appearance.forget(track_id)
            self.saved_track_ids.add(track_id)
            if verified:
                self.saved_verified_track_ids.add(track_id)
            else:
                # manual_verification() wrote the snapshot into the flat
                # output directory at track-graduation time, before
                # verification status was known - relocate it alongside the
                # unverified track CSV so per-track outputs stay together.
                snapshot_filename = os.path.basename(self.output_directory)+'_'+str(insect_species)+'_'+str(insect_num)+'_img.png'
                old_snapshot_path = os.path.join(self.output_directory, snapshot_filename)
                if os.path.exists(old_snapshot_path):
                    shutil.move(old_snapshot_path, os.path.join(save_directory, snapshot_filename))

        else:
            if detected_positions >= self.min_track_length:
                # Long enough only because weak-box fills counted.
                self.track_stats["dropped_short_without_fills"] += 1
            LOGGER.info(f'Insect {insect_species}_{insect_num} was not tracked long enough. Insect track not saved')
            image_filepath = os.path.join(self.output_directory, os.path.basename(self.output_directory))+'_'+(str(insect_species)+'_'+str(insect_num)+'_img.png')
            if os.path.exists(image_filepath):
                os.remove(image_filepath)

        

        return None
        
    

    def process_and_interpolate_track(self, data, max_none_gap=3):
        # Ensure data is sorted by frame
        data.sort(key=lambda row: row[0])

        # Find the first and last frame with non-None x, y values
        valid_frames = [row for row in data if row[1] is not None and row[2] is not None]
        if not valid_frames:
            return []  # Return empty if no valid frames exist
        
        start_frame, end_frame = valid_frames[0][0], valid_frames[-1][0]

        # Filter data to only include frames within the valid range
        data = [row for row in data if start_frame <= row[0] <= end_frame]

        # Create a dictionary for fast lookup and fill missing frames
        frame_dict = {row[0]: row[1:] for row in data}
        interpolated_data = []

        for frame in range(start_frame, end_frame + 1):
            if frame in frame_dict:
                interpolated_data.append([frame] + frame_dict[frame])
            else:
                interpolated_data.append([frame] + [None] * (self.insect_record_length - 1))

        # Interpolate x and y values only for missing frames (not explicitly None in original data)
        for i in range(len(interpolated_data)):
            if interpolated_data[i][0] not in frame_dict:  # Missing frame, interpolate x and y
                prev = next((interpolated_data[j] for j in range(i - 1, -1, -1) if interpolated_data[j][1] is not None and interpolated_data[j][0] in frame_dict), None)
                next_ = next((interpolated_data[j] for j in range(i + 1, len(interpolated_data)) if interpolated_data[j][1] is not None and interpolated_data[j][0] in frame_dict), None)

                if prev and next_:
                    interpolated_data[i][1] = prev[1] + (next_[1] - prev[1]) * (i - interpolated_data.index(prev)) / (interpolated_data.index(next_) - interpolated_data.index(prev))
                    interpolated_data[i][2] = prev[2] + (next_[2] - prev[2]) * (i - interpolated_data.index(prev)) / (interpolated_data.index(next_) - interpolated_data.index(prev))
                elif prev:
                    interpolated_data[i][1] = prev[1]
                    interpolated_data[i][2] = prev[2]
                elif next_:
                    interpolated_data[i][1] = next_[1]
                    interpolated_data[i][2] = next_[2]


        # Fill flower values
        for i in range(len(interpolated_data)):
            # If the flower value is explicitly None in the original data, keep it as None
            if interpolated_data[i][0] in frame_dict and frame_dict[interpolated_data[i][0]][2] is None:
                interpolated_data[i][3] = None
                continue

            if interpolated_data[i][3] is None:
                prev_flower_index = next((j for j in range(i - 1, -1, -1) if interpolated_data[j][3] is not None), None)
                next_flower_index = next((j for j in range(i + 1, len(interpolated_data)) if interpolated_data[j][3] is not None), None)

                if prev_flower_index is not None and next_flower_index is not None:
                    if interpolated_data[prev_flower_index][3] == interpolated_data[next_flower_index][3]:
                        interpolated_data[i][3] = interpolated_data[prev_flower_index][3]
                    else:
                        interpolated_data[i][3] = None
                elif prev_flower_index is not None:
                    interpolated_data[i][3] = interpolated_data[prev_flower_index][3]
                elif next_flower_index is not None:
                    interpolated_data[i][3] = None

        # Additional processing: Fill short gaps with preceding flower value
        i = 0
        while i < len(interpolated_data):
            if interpolated_data[i][3] is None:
                # Identify the start and end of the gap
                gap_start = i
                while i < len(interpolated_data) and interpolated_data[i][3] is None:
                    i += 1
                gap_end = i

                # Check if the gap length is within the threshold and the preceding/succeeding flower values match
                if gap_end - gap_start <= max_none_gap:
                    prev_flower_index = next((j for j in range(gap_start - 1, -1, -1) if interpolated_data[j][3] is not None), None)
                    next_flower_index = next((j for j in range(gap_end, len(interpolated_data)) if interpolated_data[j][3] is not None), None)

                    if prev_flower_index is not None and next_flower_index is not None:
                        if interpolated_data[prev_flower_index][3] == interpolated_data[next_flower_index][3]:
                            for k in range(gap_start, gap_end):
                                interpolated_data[k][3] = interpolated_data[prev_flower_index][3]
                    elif prev_flower_index is not None:
                        for k in range(gap_start, gap_end):
                            interpolated_data[k][3] = interpolated_data[prev_flower_index][3]

            i += 1

        # Convert x, y, and flower to integers where applicable
        for row in interpolated_data:
            if row[1] is not None:
                row[1] = int(round(row[1]))
            if row[2] is not None:
                row[2] = int(round(row[2]))

        return interpolated_data

    def _dl_confidence_values(self, insect_track: list) -> list[float]:
        """Every DL-detection confidence recorded into this track's own
        per-frame records (i.e. frames written by record_DL_detections /
        the new-track graduation path), in frame order."""
        return [
            float(record[6]) for record in insect_track
            if len(record) > 6 and record[5] == "dl" and record[6] is not None
        ]

    def _max_dl_confidence(self, insect_track: list) -> float | None:
        confidences = self._dl_confidence_values(insect_track)
        return max(confidences) if confidences else None

    def _dl_confirmed_ratio(self, insect_track: list, track_id: int | None = None) -> float | None:
        """
        dl / (dl + fgbg) evidence ratio for the track, where "dl" counts
        every DL association whose confidence cleared
        detector_properties.dl_detection.detection_confidence_floor -
        i.e. in-track "dl" records (which already cleared the stricter
        detection_confidence gate) plus the sub-threshold hits parked in
        low_confidence_hits by __process_dl_detections/
        record_low_confidence_detections. Those low-confidence hits never
        become per-frame track records, so they're added to both the
        numerator and denominator here rather than counted against
        detected's existing frame set. This is what save_track compares
        against verified_confidence_ratio_threshold to decide `verified`.
        A track built almost entirely from FGBG blobs with little DL
        agreement (even at the floor) is far more likely to be wind-blown
        debris than a real insect. Cheap to compute (one pass) and
        available for every saved track regardless of whether
        secondary_verification or TRAIT are enabled.
        """
        detected = [r for r in insect_track if len(r) > 5 and r[1] is not None and r[5] is not None]
        # "dl_low" rows (lowconf_fill) are positions, not evidence: they stay in
        # the denominator but never in the numerator. Counting them verified
        # 473 static detector hot-spot tracks on site A day 1 (2 of them insects).
        dl_hits = sum(1 for r in detected if r[5] == "dl")
        low_conf_count = len(self.low_confidence_hits.get(track_id, [])) if track_id is not None else 0
        total = len(detected) + low_conf_count
        if total == 0:
            return None
        return (dl_hits + low_conf_count) / total

    @staticmethod
    def _load_verifier(path):
        """(model, bands) from tools/train_verifier.py's JSON, or (None, None).
        A bad path warns and disables the column rather than stopping a run."""
        if not path:
            return None, None
        try:
            from polytrack.validation import verifier
            return verifier.load(path)
        except Exception as e:
            LOGGER.warning(f"Verifier model unavailable ({e}); verifier columns will be left blank.")
            return None, None

    def _verifier_score(self, row: dict) -> tuple[float | None, str | None]:
        if getattr(self, "verifier_model", None) is None:
            return None, None
        try:
            from polytrack.validation import verifier
            p = float(verifier.predict(self.verifier_model, [row])[0])
            return p, verifier.band(p, self.verifier_bands)
        except Exception as e:
            LOGGER.warning(f"Verifier scoring failed ({e}); left blank for this track.")
            return None, None

    def _trait_score(self, insect_track: list) -> tuple[float | None, str | None]:
        """
        Score a saved track with TRAIT, if enabled (see
        _build_trait_classifier). Purely informational: any failure is
        logged and scored as blank rather than affecting the save.
        """
        if self.trait_classifier is None:
            return None, None
        try:
            return self.trait_classifier.score_track(insect_track, self.fps)
        except Exception as e:
            LOGGER.warning(f"TRAIT scoring failed: {e}")
            return None, None

    @staticmethod
    def _track_spread(insect_track: list, window: int = 0) -> float | None:
        rows = [r for r in insect_track if r[1] is not None and r[2] is not None]
        return track_spread([r[1] for r in rows], [r[2] for r in rows], window)

    def _stationary_full_dl_ratio_track(
        self,
        dl_confirmed_ratio: float | None,
        displacement: float | None,
    ) -> bool:
        return is_stationary_dl_track(
            dl_confirmed_ratio, displacement, self.stationary_verified_max_displacement)

    def _append_verification_info(
        self,
        track_filename: str,
        verified: bool,
        confidence: float | None,
        track_length: int,
        detected_frames: int,
        distance: float | None,
        displacement: float | None,
        dl_confirmed_ratio: float | None = None,
        trait_score: float | None = None,
        trait_label: str | None = None,
        confidence_mean: float | None = None,
        confidence_median: float | None = None,
        dl_detection_count: int | None = None,
        dl_attempts: int | None = None,
        dl_hits: int | None = None,
        spread: float | None = None,
        verifier_probability: float | None = None,
        verifier_band: str | None = None,
        spread_windowed: float | None = None,
    ) -> None:
        video_name = Path(self.video_source).stem if self.video_source else Path(self.output_directory).name
        info_path = os.path.join(self.output_directory, f"{video_name}_verification_Info.csv")
        _ensure_verification_header(info_path, VERIFICATION_COLUMNS)
        should_write_header = not os.path.exists(info_path)

        def _fmt(value, digits=6):
            return "" if value is None else f"{value:.{digits}f}"

        row = {
            "filename": track_filename,
            "verification": str(verified),
            "confidence": _fmt(confidence),
            "track_length": track_length,
            "detected_frames": detected_frames,
            "distance": _fmt(distance, 3),
            "displacement": _fmt(displacement, 3),
            "dl_confirmed_ratio": _fmt(dl_confirmed_ratio),
            "trait_score": _fmt(trait_score),
            "trait_label": "" if trait_label is None else trait_label,
            "confidence_mean": _fmt(confidence_mean),
            "confidence_median": _fmt(confidence_median),
            "dl_detection_count": "" if dl_detection_count is None else str(dl_detection_count),
            "dl_attempts": "" if dl_attempts is None else str(dl_attempts),
            "dl_hits": "" if dl_hits is None else str(dl_hits),
            "verifier_probability": _fmt(verifier_probability, 4),
            "verifier_band": "" if verifier_band is None else verifier_band,
            "spread": _fmt(spread, 3),
            "spread_windowed": _fmt(spread_windowed, 3),
        }
        with open(info_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=VERIFICATION_COLUMNS)
            if should_write_header:
                writer.writeheader()
            writer.writerow(row)

    def _track_metrics(self, insect_track: list) -> tuple[int, int, float | None, float | None]:
        valid_positions = [r for r in insect_track if r[1] is not None and r[2] is not None]
        if not valid_positions:
            return 0, 0, None, None

        first_frame = valid_positions[0][0]
        last_frame = valid_positions[-1][0]
        track_length = int(last_frame - first_frame + 1)
        detected_frames = len(valid_positions)

        first_x, first_y = valid_positions[0][1], valid_positions[0][2]
        last_x, last_y = valid_positions[-1][1], valid_positions[-1][2]
        displacement = float(math.hypot(last_x - first_x, last_y - first_y))

        interpolated = self.process_and_interpolate_track([row[:] for row in insect_track])
        distance = 0.0
        prev = None
        for row in interpolated:
            x, y = row[1], row[2]
            if x is None or y is None:
                continue
            if prev is not None:
                distance += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)

        return track_length, detected_frames, distance, displacement

    def detected_on_edge(self, 
                                     last_x: int,
                                     last_y: int) -> np.ndarray:

        if ((last_x < self.edge_pixels) or (last_x > (self.width-self.edge_pixels))):
            return True
        
        elif ((last_y < self.edge_pixels) or (last_y > (self.height-self.edge_pixels))):
            return True
        
        else:
            return False

    

    def get_insect_positions_for_predictions(self,
                                             _mapped_frame_num: int) -> np.ndarray:
        """
        Build the [id, x0, y0, x1, y1, is_missing] rows consumed by
        TrackInsects.predict_next(). The trailing is_missing flag (0 for
        active_tracks rows, 1 for missing_tracks rows) tells predict_next()
        whether x0/y0 is a genuine new detection or a frozen last-known
        position, so it knows whether to correct its Kalman filter / update
        the stored velocity this frame - as opposed to inferring it from
        "x0 == x1", which would also misfire for an insect that is genuinely
        active but briefly stationary.
        """

        current_insect_positions = np.empty([0,6])
        insect_positions_for_predictions = current_insect_positions

        for insect in self.active_tracks:
            insect_position = self._find_track_position(insect)
            if insect_position is None:
                continue

            rows = self.insect_tracks[insect_position][3]
            _x0 = rows[-1][1]
            _y0 = rows[-1][2]
            _x1, _y1 = _x0, _y0

            # Velocity comes from the last two *detected* rows, scaled to
            # one frame, so a track re-acquired after a dropout keeps its
            # speed instead of restarting at zero.
            if _x0 is not None:
                prev = None
                for earlier in range(len(rows) - 2, -1, -1):
                    if rows[earlier][1] is not None and rows[earlier][2] is not None:
                        prev = rows[earlier]
                        break
                if prev is not None:
                    gap = max(1, int(rows[-1][0]) - int(prev[0]))
                    _x1 = _x0 - (_x0 - prev[1]) / gap
                    _y1 = _y0 - (_y0 - prev[2]) / gap

            current_insect_positions = np.vstack([current_insect_positions,(insect,_x0,_y0,_x1,_y1,0)])
            insect_positions_for_predictions = current_insect_positions

        for insect in self.missing_tracks:
            insect_position = self._find_track_position(insect)
            if insect_position is None:
                continue
            last_detected_frame_position = self.find_last_detected_frame(self.insect_tracks[insect_position][3])
            _, last_x, last_y, _ = self.insect_tracks[insect_position][3][last_detected_frame_position][:4]

            _x0 = _x1 = last_x
            _y0 = _y1 = last_y

            insect_positions_for_predictions = np.vstack([insect_positions_for_predictions,(insect,_x0,_y0,_x1,_y1,1)])


        return insect_positions_for_predictions, current_insect_positions
    

    def save_inprogress_tracks(self, 
                               predicted_position: np.ndarray):
        
        self.flush_deferred_saves(None, everything=True)
        if predicted_position is None or len(predicted_position) == 0:
            _tracking_insects = [int(record[0]) for record in self.insect_tracks]
        else:
            _tracking_insects = [int(i[0]) for i in predicted_position]

        for _insect in _tracking_insects:
            if _insect in self.saved_track_ids:
                continue  # already saved earlier in this run
            insect_position = self._find_track_position(_insect)
            if insect_position is None:
                continue
            self.save_track(insect_position, _force=True)
            if _insect in self.saved_track_ids:
                LOGGER.info(f'In-progress track written at end of video: {_insect}')
            else:
                LOGGER.debug(f'In-progress track {_insect} not written (too short)')

    def write_appearance(self) -> None:
        """appearance.npz beside the verification info, for the stitcher."""
        if self.appearance_by_file:
            from polytrack import appearance
            appearance.save(os.path.join(self.output_directory, appearance.FILENAME), self.appearance_by_file)

    def get_unverified_track_ids(self) -> list[int]:
        # Saved (finished) tracks are excluded: insect_tracks and
        # track_sources are never pruned, so without this check every FGBG
        # track that ended unverified would keep forcing the DL detector to
        # run on every later frame for the rest of the video.
        return [track_id for track_id, source in self.track_sources.items()
                if source == "fgbg"
                and track_id not in self.dl_confirmed_tracks
                and track_id not in self.saved_track_ids
                and track_id not in self.deferred_saves]

    def get_tracking_stats(self) -> tuple[int, int, int, int]:
        # Tracks still being followed, not every track ever created.
        tracking_count = len(set(self.active_tracks) | set(self.missing_tracks))
        verified_count = len(self.dl_confirmed_tracks & (set(self.active_tracks) | set(self.missing_tracks)))
        saved_count = len(self.saved_track_ids)
        saved_verified = len(self.saved_verified_track_ids)
        return tracking_count, verified_count, saved_count, saved_verified


    



    
    
    

# Divide to n number of pices based on missing n frames
