"""
tracking_methods.py
===================
Core tracking algorithms and motion prediction for Polytrack.

This module provides:
  - ExtendedKalmanFilter  – non-linear Kalman filter (position + velocity state)
  - KalmanFilter          – standard linear Kalman filter
  - TrackingMethods       – mixin that bundles prediction, assignment, and
                            compressed-video frame-mapping utilities

The class hierarchy is deliberately kept flat so that InsectTracker and
FlowerTracker can compose these capabilities through multiple inheritance
without carrying heavy per-instance state here.
"""

import os
import numpy as np
import csv
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import logging

LOGGER = logging.getLogger()


PREDICTION_ALIASES = {
    "KalmanFilter": "Kalman",
    "ExtendedKalmanFilter": "ExtendedKalman",
    "EKF": "ExtendedKalman",
}

# Per-frame decay applied to the stored velocity while a track is missing.
MISSING_VELOCITY_DECAY = 0.9


class ExtendedKalmanFilter:
    """
    Non-linear Extended Kalman Filter for 2-D position tracking.

    State vector: [x, y, vx, vy]
    Measurement:  [x, y]

    Although the state-transition model used here is linear (constant
    velocity), the EKF formulation is retained so that a non-linear
    transition can be substituted without changing the interface.
    """

    def __init__(self, initial_state, initial_covariance, process_noise, observation_noise):
        self.state = initial_state
        self.covariance = initial_covariance
        self.process_noise = process_noise
        self.observation_noise = observation_noise
    
    def predict(self, dt):
        # State transition function (non-linear)
        x, y, vx, vy = self.state
        predicted_state = np.array([
            x + vx * dt,
            y + vy * dt,
            vx,
            vy
        ])
        
        # State transition Jacobian (partial derivatives of state transition function)
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Predict next state using non-linear state transition
        self.state = predicted_state
        self.covariance = np.dot(F, np.dot(self.covariance, F.T)) + self.process_noise
    
    def update(self, measurement):
        # Measurement function (non-linear)
        x, y, vx, vy = self.state
        predicted_measurement = np.array([x, y])
        
        # Measurement Jacobian (partial derivatives of measurement function)
        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Kalman gain calculation
        S = np.dot(H, np.dot(self.covariance, H.T)) + self.observation_noise
        K = np.dot(self.covariance, np.dot(H.T, np.linalg.inv(S)))
        
        # Update state estimate using non-linear measurement update
        self.state = self.state + np.dot(K, (measurement - predicted_measurement))
        self.covariance = np.dot((np.eye(self.covariance.shape[0]) - np.dot(K, H)), self.covariance)



class KalmanFilter:
    """
    Standard linear Kalman Filter for 2-D position tracking.

    State vector: [x, y, vx, vy]
    Measurement:  [x, y]
    """

    def __init__(self, initial_state, initial_covariance, process_noise_covariance, observation_noise_covariance):
        self.state = initial_state
        self.covariance = initial_covariance
        self.process_noise_covariance = process_noise_covariance
        self.observation_noise_covariance = observation_noise_covariance

    def predict(self, F):
        """Propagate state and covariance forward one time step using transition matrix F."""
        self.state = np.dot(F, self.state)
        self.covariance = np.dot(F, np.dot(self.covariance, F.T)) + self.process_noise_covariance

    def update(self, measurement, H):
        """Correct the predicted state with a new measurement via the Kalman gain."""
        S = np.dot(H, np.dot(self.covariance, H.T)) + self.observation_noise_covariance
        K = np.dot(self.covariance, np.dot(H.T, np.linalg.inv(S)))
        self.state = self.state + np.dot(K, (measurement - np.dot(H, self.state)))
        self.covariance = np.dot((np.eye(self.covariance.shape[0]) - np.dot(K, H)), self.covariance)



class TrackingMethods(KalmanFilter, ExtendedKalmanFilter):
    """
    Mixin providing prediction and assignment algorithms used by both
    InsectTracker and FlowerTracker.

    Supported prediction methods (set via config):
      - "ConstantVelocity"  (default) – simple linear extrapolation
      - "Kalman"            – linear Kalman filter
      - "ExtendedKalman"    – extended Kalman filter

    Supported assignment methods:
      - "HungarianMethod"   (default) – optimal linear sum assignment
      - "ABP"               – greedy association by proximity
    """

    def __init__(self, prediction_method: str) -> None:
        # prediction_method arrives as a list from YAML config; take the first entry.
        try:
            self.prediction_method = prediction_method[0]
        except (TypeError, IndexError, AttributeError):
            # Malformed config — fall back to a safe default rather than crashing.
            LOGGER.warning(
                "Could not read prediction_method from config; defaulting to 'ConstantVelocity'."
            )
            self.prediction_method = "ConstantVelocity"
        # The schema, the Setup screen and the shipped site configs spell the
        # filters KalmanFilter / ExtendedKalmanFilter, but the predictor
        # below tests for Kalman / ExtendedKalman, so a config written by
        # the UI silently ran ConstantVelocity (report B17).
        self.prediction_method = PREDICTION_ALIASES.get(self.prediction_method, self.prediction_method)

        # actual_nframe tracks the de-compressed frame counter used throughout
        # the pipeline. It must be initialised here so that map_frame_number()
        # can safely increment it (self.actual_nframe += 1) before the first
        # successful frame-number lookup in a compressed video.
        self.actual_nframe: int = 0

        # Persistent per-track Kalman/EKF filter state, keyed by track id.
        # predict_next() used to build a brand-new filter from scratch every
        # frame (seeded from only the last two positions), which meant the
        # covariance and velocity estimate were thrown away each call -
        # "Kalman" prediction was barely distinguishable from ConstantVelocity.
        # Keeping the filter alive across frames lets velocity keep
        # propagating through occlusion instead of freezing, and lets
        # covariance grow (reflecting real uncertainty) while a track is
        # missing. Pruned in predict_next() to the ids seen in that call.
        self.track_filters: dict[int, "KalmanFilter | ExtendedKalmanFilter"] = {}

        # Last-known per-track velocity (vx, vy), updated on every genuine
        # detection and held steady ("coasted") while a track is missing.
        # Computed uniformly for all three prediction methods (not just
        # Kalman) so that InsectTracker's speed-adaptive association gate
        # benefits users on the ConstantVelocity default too.
        self.track_velocities: dict[int, tuple[float, float]] = {}
        self.track_missing_frames: dict[int, int] = {}
        # Switching model state: id -> [P(moving), last prediction if moving, last prediction if hovering]
        self.track_switching: dict[int, list] = {}

        # Default Kalman/EKF tuning - hoisted out of predict_next() so a
        # filter's covariance/process/observation noise persist across calls
        # instead of being rebuilt (and silently reset) every frame. Callers
        # may override these as plain instance attributes after __init__
        # (e.g. InsectTracker reads optional config overrides).
        self.kalman_initial_covariance: float = 1000.0
        self._kalman_process_noise = np.eye(4) * 0.1
        self._kalman_observation_noise = np.eye(2) * 30.0
        self._kalman_F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        self._kalman_H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)

        self._ekf_process_noise = np.eye(4) * 0.01
        self._ekf_process_noise[2, 2] = 0.1
        self._ekf_process_noise[3, 3] = 0.1
        self._ekf_observation_noise = np.eye(2) * 0.1

        LOGGER.info(f"Prediction method: {self.prediction_method}")
    
    def calculate_distance(self, x: float, y: float, px: float, py: float) -> float:

        # Optimized calculation using vectorized operations
        squared_distance = np.square(x - px) + np.square(y - py)

        # Return distance as float for improved accuracy (if needed)
        return np.sqrt(squared_distance)
    
    def Hungarian_method(self, detections, predictions, cost_threshold=None):
        num_detections, num_predictions = len(detections), len(predictions)
        if num_detections == 0 or num_predictions == 0:
            return []

        cost_matrix = np.zeros((num_predictions, num_detections))
        for p in np.arange(num_predictions):
            for d in np.arange(num_detections):
                cost_matrix[p][d] = self.calculate_distance(
                    predictions[p][1],
                    predictions[p][2],
                    detections[d][0],
                    detections[d][1],
                )

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assignments = []
        for pred_idx, det_idx in zip(row_ind, col_ind):
            if cost_threshold is None or cost_matrix[pred_idx][det_idx] <= cost_threshold:
                assignments.append((det_idx, pred_idx))

        return assignments
    
    def _resolve_thresholds(self, cost_threshold, count: int) -> np.ndarray:
        """
        Normalize cost_threshold into a per-prediction-index array of length
        ``count``. Accepts a plain scalar (broadcast to every prediction -
        the historical behaviour) or a per-prediction array/list (one gate
        per prediction row, e.g. from InsectTracker's speed-adaptive gate).
        """
        arr = np.asarray(cost_threshold, dtype=float)
        if arr.ndim == 0:
            return np.full(count, float(arr))
        if arr.shape[0] != count:
            raise ValueError(
                f"cost_threshold vector length {arr.shape[0]} does not match prediction count {count}"
            )
        return arr

    def hungarian_assignment(self, detections, predictions, cost_threshold=0.0):
        """
        Assigns detections to predicted tracks using the Hungarian algorithm.

        Args:
            detections (list): List of detection coordinates (2D numpy array).
            predictions (list): List of predicted track coordinates (2D numpy array).
            cost_threshold (float | array-like): Cost threshold to filter
                assignments. Either a single scalar applied to every
                prediction, or a per-prediction array (indexed the same as
                ``predictions``) so different tracks can have different gates.

        Returns:
            list: List of tuples representing assignments (detection_index, prediction_index).
        """

        # Calculate pairwise distances (or costs) between detections and predictions.
        # Vectorized with cdist instead of a Python double-loop; also keeps float
        # precision (the previous int-typed cost_matrix truncated every distance).
        num_detections = len(detections)
        num_predictions = len(predictions)
        if num_detections == 0 or num_predictions == 0:
            return []

        det_xy = np.asarray(detections, dtype=float)[:, 0:2]
        pred_xy = np.asarray(predictions, dtype=float)[:, 1:3]
        cost_matrix = cdist(det_xy, pred_xy)
        thresholds = self._resolve_thresholds(cost_threshold, num_predictions)

        # Gate BEFORE solving (report item 13). Solving first and filtering
        # afterwards lets an out-of-gate pair take a detection that an
        # in-gate pair needed, losing a valid match. Out-of-gate pairs get a
        # cost larger than any real alternative, so they are chosen only
        # when nothing else is left, and the filter below then drops them.
        gated_cost = np.where(cost_matrix <= thresholds[None, :], cost_matrix,
                              cost_matrix.max() + 1e6)
        detection_indices, prediction_indices = linear_sum_assignment(gated_cost)

        # Filter assignments based on each prediction's own cost threshold
        assignments = []
        for det_idx, pred_idx in zip(detection_indices, prediction_indices):
            if cost_matrix[det_idx][pred_idx] <= thresholds[pred_idx]:
                assignments.append((det_idx, pred_idx))

        return assignments

    def assign_by_proximity(self, detections, predictions, cost_threshold=0.0):
        """
        Assigns detections to predicted tracks using association by proximity.

        Args:
            detections (list): List of detection coordinates (2D numpy array).
            predictions (list): List of predicted track coordinates (2D numpy array).
            cost_threshold (float | array-like): Cost threshold to filter
                assignments. Either a single scalar applied to every
                prediction, or a per-prediction array (indexed the same as
                ``predictions``) so different tracks can have different gates.

        Returns:
            list: List of tuples representing assignments (detection_index, prediction_index).
        """

        num_detections = len(detections)
        num_predictions = len(predictions)

        if num_detections == 0 or num_predictions == 0:
            return []

        LOGGER.debug(f"Number of detections: {num_detections}, Number of predictions: {num_predictions}")

        # Calculate pairwise distances (or costs) between detections and predictions.
        # Vectorized with cdist; unmatched entries are masked back to np.inf below.
        det_xy = np.asarray(detections, dtype=float)[:, 0:2]
        pred_xy = np.asarray(predictions, dtype=float)[:, 1:3]
        cost_matrix = cdist(det_xy, pred_xy)
        thresholds = self._resolve_thresholds(cost_threshold, num_predictions)

        assignments = []
        unmatched_detections = list(range(num_detections))
        unmatched_predictions = list(range(num_predictions))

        while True:
            # Check if all elements in the cost_matrix are np.inf
            if np.all(cost_matrix == np.inf):
                break

            # Find the minimum value in the cost_matrix
            min_dist_idx = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            min_dist = cost_matrix[min_dist_idx]
            det_idx, pred_idx = min_dist_idx

            # With per-prediction thresholds, the smallest remaining cost can
            # still exceed *that* prediction's own gate while a costlier pair
            # elsewhere is within a wider gate. So a failing pair only rules
            # itself out (invalidate the cell and keep scanning) rather than
            # ending the whole loop - unlike the old single-scalar version,
            # where the global minimum failing the one shared threshold did
            # mean nothing else could pass either.
            if min_dist > thresholds[pred_idx]:
                cost_matrix[det_idx, pred_idx] = np.inf
                continue

            assignments.append((det_idx, pred_idx))

            # Remove the assigned detection and prediction from further consideration
            unmatched_detections.remove(det_idx)
            unmatched_predictions.remove(pred_idx)

            # Invalidate this match to prevent it from being reused
            cost_matrix[det_idx, :] = np.inf
            cost_matrix[:, pred_idx] = np.inf

        LOGGER.debug(f"Assignments: {assignments}")
        LOGGER.debug(f"Unmatched detections: {unmatched_detections}")
        LOGGER.debug(f"Unmatched predictions: {unmatched_predictions}")

        return assignments
    


    
    def map_frame_number(self, nframe: int, compressed_video:bool) -> int:

        if compressed_video:
            if nframe in self.video_frame_num:
                _frame_number_pos = self.video_frame_num.index(nframe)
                self.actual_nframe = self.actual_frame_num[_frame_number_pos]
            else:
                self.actual_nframe += 1

        else:
            self.actual_nframe = nframe

        return self.actual_nframe
    

    def get_compression_details(self, video_filepath: str, info_filename: str) -> tuple:
        """
        Parse the CSV sidecar that maps compressed-video frame indices to their
        original (uncompressed) frame numbers.

        Expected CSV columns (no header row is consumed):
          col 0 – video frame number  (int)
          col 1 – actual frame number (int)
          col 2 – full-frame flag     (int, may be empty)

        Args:
            video_filepath: Path to the video file *or* the directory that
                            contains the sidecar when info_filename is given.
            info_filename:  Name of the sidecar CSV.  Pass an empty string or
                            None to use the default "<video_stem>_video_info.csv"
                            naming convention.

        Returns:
            (video_frame_number_list, actual_frame_number_list, full_frame_number_list)

        Raises:
            FileNotFoundError: If the sidecar CSV cannot be found.
            ValueError: If the CSV is empty or cannot be parsed.
        """
        if not info_filename:
            info_filename = None

        if info_filename is not None:
            compression_details_file = os.path.join(
                video_filepath, os.path.splitext(info_filename)[0]
            )
        else:
            compression_details_file = os.path.splitext(video_filepath)[0] + "_video_info.csv"

        if not os.path.isfile(compression_details_file):
            raise FileNotFoundError(
                f"Compression sidecar not found: '{compression_details_file}'. "
                "Check that source.compression_info points to the correct file, "
                "or set compressed_video: False in the config."
            )

        video_frame_number_list: list[int] = []
        actual_frame_number_list: list[int] = []
        full_frame_number_list: list[int] = []

        try:
            with open(compression_details_file, "r", encoding="utf-8") as csv_file:
                csv_reader = csv.reader(csv_file)
                next(csv_reader)  # skip header row
                for row in csv_reader:
                    video_frame_number_list.append(int(row[0]))
                    actual_frame_number_list.append(int(row[1]))
                    if len(row) > 2 and row[2] != "":
                        full_frame_number_list.append(int(row[2]))
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"Failed to parse compression sidecar '{compression_details_file}': {exc}"
            ) from exc

        if not video_frame_number_list:
            raise ValueError(
                f"Compression sidecar '{compression_details_file}' contains no data rows."
            )

        LOGGER.info(
            f"Loaded compression details: {len(video_frame_number_list)} frames, "
            f"{len(full_frame_number_list)} full frames."
        )
        return video_frame_number_list, actual_frame_number_list, full_frame_number_list
    

    SWITCH_SIGMA_PX = 3.0      # how far a model may be off, in pixels, and still be "right"
    SWITCH_STAY = 0.9          # chance an insect keeps its current behaviour from one frame to the next

    def _predict_switching(self, insect_num: int, x0: float, y0: float, vx: float, vy: float,
                           is_missing: bool, dt: float = 1.0) -> tuple[float, float]:
        """Two motion models weighted by how well each has been predicting
        (feature N6): "moving" carries on at the last velocity, "hovering"
        stays put. An insect that stops on a flower is then predicted to
        stay, instead of overshooting by a full step every frame, and one
        that takes off is predicted to go. A two-model simplification of the
        interacting-multiple-model filter: weights follow each model's
        recent error through a sticky transition (SWITCH_STAY)."""
        state = self.track_switching.get(insect_num)
        if state is None:
            state = [0.5, None, None]
            self.track_switching[insect_num] = state
        mu, last_moving, last_hover = state
        if not is_missing and last_moving is not None:
            sigma2 = 2 * self.SWITCH_SIGMA_PX ** 2
            l_move = np.exp(-((x0 - last_moving[0]) ** 2 + (y0 - last_moving[1]) ** 2) / sigma2)
            l_hover = np.exp(-((x0 - last_hover[0]) ** 2 + (y0 - last_hover[1]) ** 2) / sigma2)
            prior = self.SWITCH_STAY * mu + (1 - self.SWITCH_STAY) * (1 - mu)
            num = prior * l_move
            den = num + (1 - prior) * l_hover
            mu = float(num / den) if den > 1e-12 else 0.5
        moving = (x0 + vx * dt, y0 + vy * dt)
        hover = (x0, y0)
        state[0], state[1], state[2] = mu, moving, hover
        return mu * moving[0] + (1 - mu) * hover[0], mu * moving[1] + (1 - mu) * hover[1]

    def _kalman_F_for(self, dt: float) -> np.ndarray:
        """Constant-velocity transition for a step of dt frames (report item
        13): position advances by velocity x dt. dt == 1 is the matrix used
        before. Process noise is not rescaled; the filter's own covariance
        growth over a longer step comes from F."""
        if dt == 1.0:
            return self._kalman_F
        F = self._kalman_F.copy()
        F[0, 2] = F[1, 3] = float(dt)
        return F

    def _predict_kalman(self, insect_num: int, x0: float, y0: float, vx: float, vy: float, is_missing: bool, dt: float = 1.0) -> tuple[float, float]:
        kf = self.track_filters.get(insect_num)
        if kf is None:
            kf = KalmanFilter(
                initial_state=np.array([x0, y0, vx, vy], dtype=float),
                initial_covariance=np.eye(4) * self.kalman_initial_covariance,
                process_noise_covariance=self._kalman_process_noise,
                observation_noise_covariance=self._kalman_observation_noise,
            )
            self.track_filters[insect_num] = kf
        elif not is_missing:
            # Correct the filter's own forward prediction with this frame's
            # real detection. Skipped while missing so there is no
            # measurement to correct with - the filter coasts on velocity
            # alone and its covariance grows, reflecting genuine uncertainty.
            kf.update(np.array([x0, y0], dtype=float), self._kalman_H)

        kf.predict(self._kalman_F_for(dt))
        return float(kf.state[0]), float(kf.state[1])

    def _predict_extended_kalman(self, insect_num: int, x0: float, y0: float, vx: float, vy: float, is_missing: bool, dt: float = 1.0) -> tuple[float, float]:
        ekf = self.track_filters.get(insect_num)
        if ekf is None:
            ekf = ExtendedKalmanFilter(
                initial_state=np.array([x0, y0, vx, vy], dtype=float),
                initial_covariance=np.eye(4) * self.kalman_initial_covariance,
                process_noise=self._ekf_process_noise,
                observation_noise=self._ekf_observation_noise,
            )
            self.track_filters[insect_num] = ekf
        elif not is_missing:
            ekf.update(np.array([x0, y0], dtype=float))

        ekf.predict(dt=float(dt))
        return float(ekf.state[0]), float(ekf.state[1])

    def _prune_stale_tracks(self, current_ids: set) -> None:
        """
        Drop filter/velocity state for ids that did not appear in this call's
        for_predictions. Safe because for_predictions always carries every
        currently-tracked id (active + missing); once an id is saved/evicted
        by the Recorder it simply stops appearing here.
        """
        for store in (self.track_filters, self.track_velocities, self.track_missing_frames, self.track_switching):
            for stale_id in [tid for tid in store if tid not in current_ids]:
                del store[stale_id]

    def predict_next(self, for_predictions, dt: float = 1.0):
        """
        Predict each track's next position from its current/previous
        position(s) in for_predictions: rows of
        ``[id, x0, y0, x1, y1]`` or ``[id, x0, y0, x1, y1, is_missing]``.

        When present, is_missing marks a row whose x0/y0 is a frozen
        last-known position (the track has no detection this frame) rather
        than a genuine new measurement; when absent it is inferred as
        ``x0 == x1 and y0 == y1``, matching how Recorder.
        get_insect_positions_for_predictions() has always encoded a missing
        track. This distinction feeds both the persistent Kalman filters
        (skip the correction step while missing) and track_velocities
        (coast on the last real velocity instead of collapsing to zero).
        """
        predicted = []
        current_ids: set = set()

        for row in for_predictions:
            insect_num = int(row[0])
            x0, y0 = float(row[1]), float(row[2])
            x1, y1 = float(row[3]), float(row[4])
            is_missing = bool(row[5]) if len(row) > 5 else (x0 == x1 and y0 == y1)
            current_ids.add(insect_num)

            if not is_missing:
                self.track_velocities[insect_num] = (x0 - x1, y0 - y1)
                self.track_missing_frames[insect_num] = 0
            else:
                self.track_missing_frames[insect_num] = self.track_missing_frames.get(insect_num, 0) + 1
            vx, vy = self.track_velocities.get(insect_num, (0.0, 0.0))

            if self.prediction_method == 'Switching':
                predicted_x, predicted_y = self._predict_switching(insect_num, x0, y0, vx, vy, is_missing, dt)
            elif self.prediction_method == 'Kalman':
                predicted_x, predicted_y = self._predict_kalman(insect_num, x0, y0, vx, vy, is_missing, dt)
            elif self.prediction_method == 'ExtendedKalman':
                predicted_x, predicted_y = self._predict_extended_kalman(insect_num, x0, y0, vx, vy, is_missing, dt)
            else:
                if is_missing:
                    # x0/y0 is frozen at the last detection, so keep moving
                    # along the last velocity, damped so a long dropout does
                    # not run away (report B3).
                    missed = self.track_missing_frames[insect_num]
                    travel = sum(MISSING_VELOCITY_DECAY ** i for i in range(1, missed + 1))
                    predicted_x, predicted_y = x0 + vx * travel, y0 + vy * travel
                else:
                    # Constant-velocity extrapolation: x0 + (x0 - x1).
                    # dt > 1 on compressed video: the next frame is dt real frames away.
                    predicted_x, predicted_y = x0 + (x0 - x1) * dt, y0 + (y0 - y1) * dt

            predicted.append([insect_num, predicted_x, predicted_y])

        self._prune_stale_tracks(current_ids)
        return predicted
