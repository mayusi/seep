"""
Face quality assessment.

Evaluates face quality for optimal swap results.
"""
import cv2
import numpy as np
from typing import Optional, Dict
import logging
from dataclasses import dataclass

from ..detection.retinaface import DetectedFace

logger = logging.getLogger(__name__)


@dataclass
class FaceQuality:
    """Face quality assessment results."""
    overall_score: float  # 0-1, higher is better
    sharpness: float
    brightness: float
    contrast: float
    face_size: float  # Relative to image
    yaw: float  # Head rotation left/right
    pitch: float  # Head rotation up/down
    is_frontal: bool
    has_occlusion: bool
    details: Dict[str, float]


class FaceQualityAnalyzer:
    """
    Analyze face quality for swap suitability.

    Checks:
    - Image sharpness (blur detection)
    - Brightness and contrast
    - Face size relative to image
    - Head pose (frontal vs profile)
    - Potential occlusions
    """

    def __init__(
        self,
        min_face_ratio: float = 0.05,
        max_yaw: float = 45.0,
        max_pitch: float = 30.0
    ):
        """
        Initialize quality analyzer.

        Args:
            min_face_ratio: Minimum face area ratio to image
            max_yaw: Maximum acceptable yaw angle
            max_pitch: Maximum acceptable pitch angle
        """
        self.min_face_ratio = min_face_ratio
        self.max_yaw = max_yaw
        self.max_pitch = max_pitch

    def analyze(
        self,
        image: np.ndarray,
        face: DetectedFace
    ) -> FaceQuality:
        """
        Analyze face quality.

        Args:
            image: BGR image array
            face: DetectedFace with landmarks

        Returns:
            FaceQuality assessment
        """
        try:
            # Get face crop
            x1, y1, x2, y2 = face.bbox.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            face_crop = image[y1:y2, x1:x2]

            if face_crop.size == 0:
                return self._empty_quality()

            # Compute metrics
            sharpness = self._compute_sharpness(face_crop)
            brightness = self._compute_brightness(face_crop)
            contrast = self._compute_contrast(face_crop)
            face_size = self._compute_face_size(face.bbox, image.shape[:2])
            yaw, pitch = self._estimate_pose(face.kps)

            # Determine quality flags
            is_frontal = abs(yaw) <= self.max_yaw and abs(pitch) <= self.max_pitch
            has_occlusion = self._detect_occlusion(face_crop, face.kps, face.bbox)

            # Compute overall score
            overall = self._compute_overall_score(
                sharpness, brightness, contrast, face_size,
                yaw, pitch, is_frontal, has_occlusion
            )

            return FaceQuality(
                overall_score=overall,
                sharpness=sharpness,
                brightness=brightness,
                contrast=contrast,
                face_size=face_size,
                yaw=yaw,
                pitch=pitch,
                is_frontal=is_frontal,
                has_occlusion=has_occlusion,
                details={
                    'sharpness_raw': sharpness,
                    'brightness_raw': brightness,
                    'contrast_raw': contrast,
                }
            )

        except Exception as e:
            logger.error(f"Quality analysis failed: {e}")
            return self._empty_quality()

    def _compute_sharpness(self, face_crop: np.ndarray) -> float:
        """
        Compute image sharpness using Laplacian variance.

        Returns:
            Sharpness score 0-1
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        # Normalize to 0-1 (typical range 0-1000+)
        score = min(1.0, variance / 500.0)
        return score

    def _compute_brightness(self, face_crop: np.ndarray) -> float:
        """
        Compute average brightness.

        Returns:
            Brightness score 0-1 (0.5 is optimal)
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        mean_brightness = gray.mean() / 255.0

        # Convert to quality score (0.5 is optimal)
        score = 1.0 - abs(mean_brightness - 0.5) * 2
        return max(0, score)

    def _compute_contrast(self, face_crop: np.ndarray) -> float:
        """
        Compute image contrast.

        Returns:
            Contrast score 0-1
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        std = gray.std()

        # Normalize (typical std range 20-80)
        score = min(1.0, std / 60.0)
        return score

    def _compute_face_size(
        self,
        bbox: np.ndarray,
        image_size: tuple
    ) -> float:
        """
        Compute face size relative to image.

        Returns:
            Size ratio 0-1
        """
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        image_area = image_size[0] * image_size[1]
        ratio = face_area / image_area

        # Normalize (ideal is ~0.1-0.3)
        if ratio < self.min_face_ratio:
            return ratio / self.min_face_ratio
        elif ratio > 0.5:
            return 1.0 - (ratio - 0.5)
        else:
            return 1.0

    def _estimate_pose(self, landmarks: np.ndarray) -> tuple:
        """
        Estimate head pose from landmarks.

        Returns:
            (yaw, pitch) in degrees
        """
        if landmarks is None or len(landmarks) < 5:
            return 0.0, 0.0

        # Use eye and nose positions to estimate pose
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]

        # Eye center
        eye_center = (left_eye + right_eye) / 2

        # Eye distance
        eye_dist = np.linalg.norm(right_eye - left_eye)

        if eye_dist < 1:
            return 0.0, 0.0

        # Yaw: nose offset from eye center (normalized)
        nose_offset_x = (nose[0] - eye_center[0]) / eye_dist
        yaw = nose_offset_x * 45.0  # Rough conversion to degrees

        # Pitch: nose position relative to eyes (normalized)
        nose_offset_y = (nose[1] - eye_center[1]) / eye_dist
        pitch = (nose_offset_y - 0.5) * 30.0  # Rough conversion

        return float(yaw), float(pitch)

    def _detect_occlusion(
        self,
        face_crop: np.ndarray,
        landmarks: np.ndarray,
        bbox: np.ndarray
    ) -> bool:
        """
        Detect potential face occlusion.

        Returns:
            True if occlusion detected
        """
        if landmarks is None:
            return True

        # Check if landmarks are within expected regions
        # (basic heuristic - proper occlusion needs parsing)

        # Get face dimensions
        face_w = bbox[2] - bbox[0]
        face_h = bbox[3] - bbox[1]

        if face_w < 10 or face_h < 10:
            return True

        # Check landmark spread (should be reasonable)
        lm_spread_x = (landmarks[:, 0].max() - landmarks[:, 0].min()) / face_w
        lm_spread_y = (landmarks[:, 1].max() - landmarks[:, 1].min()) / face_h

        # If landmarks are too compressed, might indicate occlusion
        if lm_spread_x < 0.3 or lm_spread_y < 0.3:
            return True

        return False

    def _compute_overall_score(
        self,
        sharpness: float,
        brightness: float,
        contrast: float,
        face_size: float,
        yaw: float,
        pitch: float,
        is_frontal: bool,
        has_occlusion: bool
    ) -> float:
        """Compute weighted overall quality score."""
        # Weights for each metric
        weights = {
            'sharpness': 0.25,
            'brightness': 0.15,
            'contrast': 0.15,
            'face_size': 0.15,
            'frontal': 0.20,
            'no_occlusion': 0.10,
        }

        # Pose score (1.0 for frontal, decreasing for angles)
        pose_score = max(0, 1.0 - (abs(yaw) / 90.0 + abs(pitch) / 90.0))

        score = (
            weights['sharpness'] * sharpness +
            weights['brightness'] * brightness +
            weights['contrast'] * contrast +
            weights['face_size'] * face_size +
            weights['frontal'] * pose_score +
            weights['no_occlusion'] * (0 if has_occlusion else 1)
        )

        return min(1.0, max(0.0, score))

    def _empty_quality(self) -> FaceQuality:
        """Return empty quality result."""
        return FaceQuality(
            overall_score=0.0,
            sharpness=0.0,
            brightness=0.0,
            contrast=0.0,
            face_size=0.0,
            yaw=0.0,
            pitch=0.0,
            is_frontal=False,
            has_occlusion=True,
            details={}
        )

    def is_suitable_for_swap(
        self,
        quality: FaceQuality,
        min_score: float = 0.5
    ) -> bool:
        """
        Check if face quality is suitable for swapping.

        Args:
            quality: FaceQuality from analyze()
            min_score: Minimum acceptable score

        Returns:
            True if suitable
        """
        return (
            quality.overall_score >= min_score and
            quality.is_frontal and
            not quality.has_occlusion
        )
