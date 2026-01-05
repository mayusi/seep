"""
Advanced face stabilization for jitter-free face swapping.

Features:
- Optical flow-based motion compensation
- Confidence-weighted landmark averaging
- Scene change detection
- Temporal IIR filtering
"""
import cv2
import numpy as np
from typing import Optional, List, Tuple
from collections import deque
import logging

logger = logging.getLogger(__name__)


class AdvancedFaceStabilizer:
    """
    Advanced face stabilization using multiple techniques.

    Combines:
    1. Optical flow for motion prediction
    2. Confidence-weighted landmark averaging
    3. Temporal IIR filtering
    4. Scene change detection
    """

    def __init__(
        self,
        history_size: int = 5,
        smoothing_strength: float = 0.7,
        motion_threshold: float = 50.0,
        scene_change_threshold: float = 0.3
    ):
        """
        Initialize stabilizer.

        Args:
            history_size: Number of frames to keep in history
            smoothing_strength: Temporal smoothing (0=none, 1=max)
            motion_threshold: Max motion before resetting (pixels)
            scene_change_threshold: Threshold for scene change detection
        """
        self.history_size = history_size
        self.smoothing_strength = smoothing_strength
        self.motion_threshold = motion_threshold
        self.scene_change_threshold = scene_change_threshold

        # History buffers
        self.landmark_history: deque = deque(maxlen=history_size)
        self.bbox_history: deque = deque(maxlen=history_size)
        self.confidence_history: deque = deque(maxlen=history_size)
        self.frame_history: deque = deque(maxlen=2)  # For optical flow

        # IIR filter state
        self.iir_landmarks: Optional[np.ndarray] = None
        self.iir_bbox: Optional[np.ndarray] = None

        # Optical flow
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_points: Optional[np.ndarray] = None

    def stabilize(
        self,
        landmarks: np.ndarray,
        bbox: np.ndarray,
        confidence: float,
        frame: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stabilize face landmarks and bounding box.

        Args:
            landmarks: 5-point face landmarks (5, 2)
            bbox: Face bounding box [x1, y1, x2, y2]
            confidence: Detection confidence (0-1)
            frame: Current frame for optical flow (optional)

        Returns:
            (stabilized_landmarks, stabilized_bbox)
        """
        # Check for scene change
        if frame is not None and self._detect_scene_change(frame):
            self.reset()
            logger.debug("Scene change detected, resetting stabilizer")

        # Check for large motion (face moved too much)
        if self.iir_landmarks is not None:
            motion = np.linalg.norm(landmarks - self.iir_landmarks)
            if motion > self.motion_threshold:
                self.reset()
                logger.debug(f"Large motion detected ({motion:.1f}px), resetting")

        # Add to history
        self.landmark_history.append(landmarks.copy())
        self.bbox_history.append(bbox.copy())
        self.confidence_history.append(confidence)

        # Apply optical flow compensation if available
        if frame is not None and self.prev_gray is not None:
            landmarks = self._apply_optical_flow(landmarks, frame)

        # Confidence-weighted averaging
        if len(self.landmark_history) >= 2:
            landmarks = self._confidence_weighted_average(landmarks)

        # IIR temporal filtering
        landmarks = self._iir_filter(landmarks, 'landmarks')
        bbox = self._iir_filter(bbox, 'bbox')

        # Update optical flow state
        if frame is not None:
            self._update_optical_flow_state(frame, landmarks)

        return landmarks, bbox

    def _confidence_weighted_average(
        self,
        current_landmarks: np.ndarray
    ) -> np.ndarray:
        """Average landmarks weighted by detection confidence."""
        if len(self.landmark_history) < 2:
            return current_landmarks

        # Convert to arrays
        landmarks_array = np.array(list(self.landmark_history))
        confidences = np.array(list(self.confidence_history))

        # Normalize confidences
        confidences = confidences / (confidences.sum() + 1e-6)

        # Weight recent frames more heavily
        recency_weights = np.linspace(0.5, 1.0, len(confidences))
        weights = confidences * recency_weights
        weights = weights / (weights.sum() + 1e-6)

        # Weighted average
        stabilized = np.sum(
            landmarks_array * weights[:, np.newaxis, np.newaxis],
            axis=0
        )

        # Blend with current based on smoothing strength
        result = (
            self.smoothing_strength * stabilized +
            (1 - self.smoothing_strength) * current_landmarks
        )

        return result

    def _iir_filter(
        self,
        current: np.ndarray,
        filter_type: str
    ) -> np.ndarray:
        """
        Apply IIR (Infinite Impulse Response) temporal filter.

        Simple exponential smoothing: y[n] = alpha * x[n] + (1-alpha) * y[n-1]
        """
        alpha = 1.0 - self.smoothing_strength * 0.8  # 0.2 to 1.0

        if filter_type == 'landmarks':
            if self.iir_landmarks is None:
                self.iir_landmarks = current.copy()
            else:
                self.iir_landmarks = (
                    alpha * current + (1 - alpha) * self.iir_landmarks
                )
            return self.iir_landmarks.copy()

        elif filter_type == 'bbox':
            if self.iir_bbox is None:
                self.iir_bbox = current.copy()
            else:
                self.iir_bbox = (
                    alpha * current + (1 - alpha) * self.iir_bbox
                )
            return self.iir_bbox.copy()

        return current

    def _apply_optical_flow(
        self,
        landmarks: np.ndarray,
        frame: np.ndarray
    ) -> np.ndarray:
        """
        Compensate for camera/head motion using optical flow.

        Uses sparse optical flow on landmark points.
        """
        if self.prev_gray is None or self.prev_points is None:
            return landmarks

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Calculate optical flow
            new_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray,
                self.prev_points.astype(np.float32),
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    30, 0.01
                )
            )

            if new_points is not None and status is not None:
                # Compute motion vector from tracked points
                valid = status.flatten() == 1
                if np.sum(valid) >= 3:
                    old_valid = self.prev_points[valid]
                    new_valid = new_points[valid]
                    motion = np.mean(new_valid - old_valid, axis=0)

                    # Apply motion compensation (subtle)
                    compensation = motion * 0.3
                    landmarks = landmarks + compensation

        except Exception as e:
            logger.debug(f"Optical flow failed: {e}")

        return landmarks

    def _update_optical_flow_state(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray
    ):
        """Update state for next optical flow calculation."""
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_points = landmarks.reshape(-1, 1, 2).astype(np.float32)

    def _detect_scene_change(self, frame: np.ndarray) -> bool:
        """
        Detect scene changes using histogram comparison.

        Returns True if scene change detected.
        """
        if len(self.frame_history) == 0:
            self.frame_history.append(frame)
            return False

        prev_frame = self.frame_history[-1]
        self.frame_history.append(frame)

        # Compare histograms
        try:
            # Resize for faster comparison
            small_curr = cv2.resize(frame, (64, 64))
            small_prev = cv2.resize(prev_frame, (64, 64))

            # Convert to HSV and compute histogram
            hsv_curr = cv2.cvtColor(small_curr, cv2.COLOR_BGR2HSV)
            hsv_prev = cv2.cvtColor(small_prev, cv2.COLOR_BGR2HSV)

            hist_curr = cv2.calcHist([hsv_curr], [0, 1], None, [8, 8], [0, 180, 0, 256])
            hist_prev = cv2.calcHist([hsv_prev], [0, 1], None, [8, 8], [0, 180, 0, 256])

            # Normalize
            cv2.normalize(hist_curr, hist_curr)
            cv2.normalize(hist_prev, hist_prev)

            # Compare
            similarity = cv2.compareHist(hist_curr, hist_prev, cv2.HISTCMP_CORREL)

            return similarity < (1.0 - self.scene_change_threshold)

        except Exception:
            return False

    def reset(self):
        """Reset stabilizer state."""
        self.landmark_history.clear()
        self.bbox_history.clear()
        self.confidence_history.clear()
        self.frame_history.clear()
        self.iir_landmarks = None
        self.iir_bbox = None
        self.prev_gray = None
        self.prev_points = None


class BBoxStabilizer:
    """
    Simple bounding box stabilizer for smoother face tracking.

    Uses exponential moving average for stability.
    """

    def __init__(self, alpha: float = 0.3):
        """
        Args:
            alpha: Smoothing factor (lower = more smoothing)
        """
        self.alpha = alpha
        self.ema_bbox: Optional[np.ndarray] = None

    def stabilize(self, bbox: np.ndarray) -> np.ndarray:
        """Stabilize bounding box using EMA."""
        if self.ema_bbox is None:
            self.ema_bbox = bbox.copy().astype(np.float32)
        else:
            self.ema_bbox = (
                self.alpha * bbox.astype(np.float32) +
                (1 - self.alpha) * self.ema_bbox
            )
        return self.ema_bbox.astype(bbox.dtype)

    def reset(self):
        """Reset stabilizer."""
        self.ema_bbox = None
