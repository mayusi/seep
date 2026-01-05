"""
Face tracking with temporal smoothing.

Tracks faces across frames and applies Kalman filtering to reduce jitter.
"""
import numpy as np
from typing import List, Optional, Dict
import logging
from dataclasses import dataclass, field
from collections import deque

from .retinaface import DetectedFace

logger = logging.getLogger(__name__)


@dataclass
class TrackedFace:
    """A tracked face with history and smoothing."""
    id: int
    face: DetectedFace
    age: int = 0  # Frames since last detection
    hits: int = 1  # Total detection count
    history: deque = field(default_factory=lambda: deque(maxlen=10))

    # Kalman filter states for landmarks
    kps_smoothed: Optional[np.ndarray] = None
    kps_velocity: Optional[np.ndarray] = None


class KalmanFilter1D:
    """
    Enhanced 1D Kalman filter for face landmark smoothing.

    Tuned for reducing jitter while maintaining responsiveness.
    Lower process_noise = more smoothing (slower response)
    Higher measurement_noise = more smoothing (trust prediction more)
    """

    def __init__(self, process_noise: float = 0.03, measurement_noise: float = 2.5):
        # Default values tuned for face tracking:
        # - process_noise=0.03: Face doesn't change position too rapidly
        # - measurement_noise=2.5: Detection has some noise, trust prediction more
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.estimate = None
        self.error_estimate = 1.0
        self.velocity = 0.0  # Track velocity for prediction

    def update(self, measurement: float) -> float:
        if self.estimate is None:
            self.estimate = measurement
            self.velocity = 0.0
            return self.estimate

        # Prediction with velocity model (predicts movement direction)
        predicted_velocity = self.velocity * 0.8  # Decay velocity
        prediction = self.estimate + predicted_velocity
        prediction_error = self.error_estimate + self.process_noise

        # Update
        kalman_gain = prediction_error / (prediction_error + self.measurement_noise)
        new_estimate = prediction + kalman_gain * (measurement - prediction)

        # Update velocity estimate
        self.velocity = (new_estimate - self.estimate) * 0.5 + self.velocity * 0.5

        self.estimate = new_estimate
        self.error_estimate = (1 - kalman_gain) * prediction_error

        return self.estimate

    def reset(self):
        """Reset filter state for scene changes."""
        self.estimate = None
        self.error_estimate = 1.0
        self.velocity = 0.0


class ExponentialMovingAverage:
    """
    Exponential Moving Average for additional landmark smoothing.

    Provides temporal smoothing across multiple frames.
    """

    def __init__(self, alpha: float = 0.3):
        """
        Args:
            alpha: Smoothing factor (0-1). Lower = more smoothing.
                   0.3 means 30% new value, 70% history.
        """
        self.alpha = alpha
        self.value = None

    def update(self, measurement: float) -> float:
        if self.value is None:
            self.value = measurement
        else:
            self.value = self.alpha * measurement + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class FaceTracker:
    """
    Multi-face tracker with temporal smoothing.

    Features:
    - Track multiple faces across frames
    - IoU-based matching
    - Kalman filtering for landmark smoothing
    - Automatic track management (creation/deletion)
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 10,
        min_hits: int = 2,
        smoothing_factor: float = 0.85,
        ema_alpha: float = 0.25
    ):
        """
        Initialize face tracker with enhanced smoothing for jitter reduction.

        Args:
            iou_threshold: Minimum IoU for matching
            max_age: Max frames before track deletion
            min_hits: Min detections before track is confirmed (reduced for faster lock)
            smoothing_factor: Kalman smoothing (0=none, 1=full). Default 0.85 for strong smoothing
            ema_alpha: EMA alpha (lower = more smoothing). Default 0.25 for temporal stability
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.smoothing_factor = smoothing_factor
        self.ema_alpha = ema_alpha

        self._tracks: Dict[int, TrackedFace] = {}
        self._next_id = 0
        self._kps_filters: Dict[int, List[List[KalmanFilter1D]]] = {}
        self._ema_filters: Dict[int, List[List[ExponentialMovingAverage]]] = {}

    def update(self, faces: List[DetectedFace]) -> List[TrackedFace]:
        """
        Update tracker with new detections.

        Args:
            faces: List of detected faces

        Returns:
            List of tracked faces (with smoothed landmarks)
        """
        if not faces:
            # Age all tracks
            self._age_tracks()
            return list(self._tracks.values())

        # Match detections to existing tracks
        matched, unmatched_dets, unmatched_tracks = self._match_tracks(faces)

        # Update matched tracks
        for track_id, det_idx in matched:
            self._update_track(track_id, faces[det_idx])

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            self._create_track(faces[det_idx])

        # Age unmatched tracks
        for track_id in unmatched_tracks:
            self._tracks[track_id].age += 1

        # Remove old tracks
        self._remove_old_tracks()

        # Return confirmed tracks
        return [t for t in self._tracks.values() if t.hits >= self.min_hits]

    def get_track(self, track_id: int) -> Optional[TrackedFace]:
        """Get a specific track by ID."""
        return self._tracks.get(track_id)

    def reset(self):
        """Reset all tracks and filters."""
        self._tracks.clear()
        self._kps_filters.clear()
        self._ema_filters.clear()
        self._next_id = 0

    def _match_tracks(
        self,
        faces: List[DetectedFace]
    ) -> tuple:
        """
        Match detections to existing tracks using IoU.

        Returns:
            (matched_pairs, unmatched_detections, unmatched_tracks)
        """
        if not self._tracks:
            return [], list(range(len(faces))), []

        track_ids = list(self._tracks.keys())
        track_bboxes = np.array([self._tracks[tid].face.bbox for tid in track_ids])
        det_bboxes = np.array([f.bbox for f in faces])

        # Compute IoU matrix
        iou_matrix = self._compute_iou_matrix(track_bboxes, det_bboxes)

        # Greedy matching
        matched = []
        used_dets = set()
        used_tracks = set()

        # Sort by IoU (highest first)
        indices = np.unravel_index(np.argsort(-iou_matrix, axis=None), iou_matrix.shape)

        for t_idx, d_idx in zip(indices[0], indices[1]):
            if t_idx in used_tracks or d_idx in used_dets:
                continue

            if iou_matrix[t_idx, d_idx] >= self.iou_threshold:
                matched.append((track_ids[t_idx], d_idx))
                used_tracks.add(t_idx)
                used_dets.add(d_idx)

        unmatched_dets = [i for i in range(len(faces)) if i not in used_dets]
        unmatched_tracks = [track_ids[i] for i in range(len(track_ids)) if i not in used_tracks]

        return matched, unmatched_dets, unmatched_tracks

    def _compute_iou_matrix(
        self,
        boxes1: np.ndarray,
        boxes2: np.ndarray
    ) -> np.ndarray:
        """Compute IoU between two sets of boxes."""
        n1, n2 = len(boxes1), len(boxes2)
        iou_matrix = np.zeros((n1, n2))

        for i in range(n1):
            for j in range(n2):
                iou_matrix[i, j] = self._compute_iou(boxes1[i], boxes2[j])

        return iou_matrix

    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def _create_track(self, face: DetectedFace) -> int:
        """Create a new track for a detection with enhanced smoothing filters."""
        track_id = self._next_id
        self._next_id += 1

        track = TrackedFace(
            id=track_id,
            face=face,
            kps_smoothed=face.kps.copy()
        )
        track.history.append(face.kps.copy())

        self._tracks[track_id] = track

        # Create Kalman filters for each landmark coordinate
        # Tuned for face tracking: low process noise, higher measurement noise
        self._kps_filters[track_id] = [
            [KalmanFilter1D(process_noise=0.03, measurement_noise=2.5) for _ in range(2)]
            for _ in range(5)  # 5 landmarks
        ]

        # Create EMA filters for additional temporal smoothing
        self._ema_filters[track_id] = [
            [ExponentialMovingAverage(alpha=self.ema_alpha) for _ in range(2)]
            for _ in range(5)  # 5 landmarks
        ]

        return track_id

    def _update_track(self, track_id: int, face: DetectedFace):
        """
        Update track with new detection and apply dual-layer smoothing.

        Smoothing pipeline:
        1. Kalman filter: Reduces high-frequency jitter
        2. EMA: Provides temporal stability across frames
        """
        track = self._tracks[track_id]
        track.face = face
        track.age = 0
        track.hits += 1
        track.history.append(face.kps.copy())

        # Apply dual-layer smoothing to landmarks
        if self.smoothing_factor > 0 and track_id in self._kps_filters:
            smoothed_kps = face.kps.copy()

            for i in range(5):  # 5 landmarks
                for j in range(2):  # x, y
                    raw_value = face.kps[i, j]

                    # Layer 1: Kalman filter for jitter reduction
                    kalman_filtered = self._kps_filters[track_id][i][j].update(raw_value)

                    # Blend Kalman output with raw based on smoothing factor
                    blended = (
                        self.smoothing_factor * kalman_filtered +
                        (1 - self.smoothing_factor) * raw_value
                    )

                    # Layer 2: EMA for temporal stability
                    if track_id in self._ema_filters:
                        ema_smoothed = self._ema_filters[track_id][i][j].update(blended)
                        smoothed_kps[i, j] = ema_smoothed
                    else:
                        smoothed_kps[i, j] = blended

            track.kps_smoothed = smoothed_kps
            # Update face with smoothed landmarks
            track.face.kps = smoothed_kps

    def _age_tracks(self):
        """Age all tracks by one frame."""
        for track in self._tracks.values():
            track.age += 1

    def _remove_old_tracks(self):
        """Remove tracks that haven't been seen recently."""
        to_remove = [
            tid for tid, track in self._tracks.items()
            if track.age > self.max_age
        ]

        for tid in to_remove:
            del self._tracks[tid]
            if tid in self._kps_filters:
                del self._kps_filters[tid]
            if tid in self._ema_filters:
                del self._ema_filters[tid]

    @property
    def track_count(self) -> int:
        """Get number of active tracks."""
        return len(self._tracks)
