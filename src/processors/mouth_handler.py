"""
Advanced mouth handling for natural face swap results.

Features:
- 106-point landmark mouth detection
- Open mouth/tongue preservation
- Lip shape blending
- Mouth interior handling
"""
import cv2
import numpy as np
from typing import Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

# 106-point landmark indices for mouth regions
OUTER_MOUTH_INDICES = list(range(52, 72))  # Outer lip contour (20 points)
INNER_MOUTH_INDICES = list(range(72, 88))  # Inner lip contour (16 points)
UPPER_LIP_INDICES = [52, 53, 54, 55, 56, 57, 58, 59, 60, 61]  # Upper lip
LOWER_LIP_INDICES = [62, 63, 64, 65, 66, 67, 68, 69, 70, 71]  # Lower lip


class MouthHandler:
    """
    Advanced mouth handling for face swap.

    Solves issues with:
    - Unnatural tongue appearance
    - Lip shape mismatch
    - Open mouth artifacts
    """

    def __init__(
        self,
        preserve_interior: bool = True,
        blend_lips: bool = True,
        tongue_detection: bool = True,
        feather_amount: int = 15
    ):
        """
        Initialize mouth handler.

        Args:
            preserve_interior: Preserve mouth interior (tongue/teeth) from target
            blend_lips: Blend lip shape from target with source texture
            tongue_detection: Enable tongue detection and special handling
            feather_amount: Feathering for smooth mask edges
        """
        self.preserve_interior = preserve_interior
        self.blend_lips = blend_lips
        self.tongue_detection = tongue_detection
        self.feather_amount = feather_amount

    def create_mouth_mask(
        self,
        face: Any,
        frame_shape: Tuple[int, int],
        mask_type: str = "full"
    ) -> Tuple[np.ndarray, float]:
        """
        Create accurate mouth mask using 106-point landmarks.

        Args:
            face: Face object with landmarks
            frame_shape: (height, width) of frame
            mask_type: "full" (entire mouth), "outer" (lips only), "inner" (interior)

        Returns:
            (mouth_mask, mouth_open_ratio)
        """
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        mouth_open_ratio = 0.0

        # Get 106-point landmarks
        landmarks_106 = getattr(face, 'landmark_2d_106', None)

        if landmarks_106 is not None and len(landmarks_106) >= 88:
            # Use 106-point landmarks for accurate mouth contour
            outer_mouth = landmarks_106[OUTER_MOUTH_INDICES].astype(np.int32)
            inner_mouth = landmarks_106[INNER_MOUTH_INDICES].astype(np.int32)

            # Calculate mouth open ratio
            outer_area = cv2.contourArea(outer_mouth)
            inner_area = cv2.contourArea(inner_mouth)
            mouth_open_ratio = inner_area / max(outer_area, 1)

            if mask_type == "full":
                cv2.fillPoly(mask, [outer_mouth], 1.0)
            elif mask_type == "outer":
                # Lips only (outer minus inner)
                cv2.fillPoly(mask, [outer_mouth], 1.0)
                cv2.fillPoly(mask, [inner_mouth], 0.0)
            elif mask_type == "inner":
                cv2.fillPoly(mask, [inner_mouth], 1.0)

        else:
            # Fallback to 5-point landmarks
            landmarks_5 = getattr(face, 'kps', None)
            if landmarks_5 is not None and len(landmarks_5) >= 5:
                mask, mouth_open_ratio = self._create_mouth_mask_5point(
                    landmarks_5, frame_shape
                )

        # Apply feathering
        if self.feather_amount > 0:
            k = self.feather_amount * 2 + 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)

        return mask, mouth_open_ratio

    def _create_mouth_mask_5point(
        self,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, float]:
        """Create mouth mask from 5-point landmarks (fallback)."""
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)

        # 5-point: [left_eye, right_eye, nose, left_mouth, right_mouth]
        left_mouth = landmarks[3]
        right_mouth = landmarks[4]
        nose = landmarks[2]

        # Estimate mouth region
        mouth_center = (left_mouth + right_mouth) / 2
        mouth_width = np.linalg.norm(right_mouth - left_mouth) * 1.5
        mouth_height = np.linalg.norm(mouth_center - nose) * 0.6

        # Create ellipse
        center = tuple(mouth_center.astype(int))
        axes = (int(mouth_width / 2), int(mouth_height / 2))

        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

        # Can't accurately detect open mouth with 5 points
        return mask, 0.0

    def apply_mouth_preservation(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        face: Any,
        color_correct: bool = True
    ) -> np.ndarray:
        """
        Apply mouth preservation to swapped face.

        Preserves tongue/teeth from original when mouth is open.

        Args:
            swapped: Swapped face frame
            original: Original frame
            face: Face object with landmarks
            color_correct: Apply color correction to mouth area

        Returns:
            Frame with preserved mouth
        """
        # Create mouth masks
        full_mask, mouth_open_ratio = self.create_mouth_mask(
            face, original.shape[:2], "full"
        )

        # Determine preservation strategy based on mouth state
        if mouth_open_ratio > 0.15:  # Mouth is open
            # Preserve interior (tongue/teeth) from target
            inner_mask, _ = self.create_mouth_mask(
                face, original.shape[:2], "inner"
            )
            preservation_mask = inner_mask
        else:
            # Mouth closed - minimal preservation
            preservation_mask = full_mask * 0.3

        if preservation_mask.max() < 0.01:
            return swapped

        # Ensure mask is 3-channel
        mask_3ch = np.stack([preservation_mask] * 3, axis=-1)

        # Color correct the original mouth to match swapped face
        mouth_region = preservation_mask > 0.3
        if color_correct and np.sum(mouth_region) > 100:
            original = self._color_correct_mouth(
                swapped, original, mouth_region
            )

        # Blend: preservation_mask * original + (1 - preservation_mask) * swapped
        result = (
            mask_3ch * original.astype(np.float32) +
            (1 - mask_3ch) * swapped.astype(np.float32)
        ).astype(np.uint8)

        return result

    def _color_correct_mouth(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        mouth_region: np.ndarray
    ) -> np.ndarray:
        """Color correct original mouth to match swapped face."""
        try:
            # Convert to LAB
            original_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
            swapped_lab = cv2.cvtColor(swapped, cv2.COLOR_BGR2LAB).astype(np.float32)

            for i in range(3):
                orig_pixels = original_lab[:, :, i][mouth_region]
                swap_pixels = swapped_lab[:, :, i][mouth_region]

                if len(orig_pixels) < 10:
                    continue

                orig_mean = np.mean(orig_pixels)
                swap_mean = np.mean(swap_pixels)

                # Shift original mouth color toward swapped (50% strength)
                shift = (swap_mean - orig_mean) * 0.5
                original_lab[:, :, i] = np.clip(
                    original_lab[:, :, i] + shift * mouth_region.astype(np.float32),
                    0, 255
                )

            return cv2.cvtColor(original_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        except Exception as e:
            logger.warning(f"Mouth color correction failed: {e}")
            return original

    def detect_tongue(
        self,
        frame: np.ndarray,
        face: Any
    ) -> Tuple[np.ndarray, bool]:
        """
        Detect tongue region using color segmentation.

        Args:
            frame: BGR frame
            face: Face object with landmarks

        Returns:
            (tongue_mask, tongue_visible)
        """
        h, w = frame.shape[:2]
        tongue_mask = np.zeros((h, w), dtype=np.float32)

        # Get mouth region
        mouth_mask, mouth_open_ratio = self.create_mouth_mask(
            face, frame.shape[:2], "inner"
        )

        if mouth_open_ratio < 0.15:
            return tongue_mask, False

        # Get mouth bounding box
        mask_bool = mouth_mask > 0.5
        if not np.any(mask_bool):
            return tongue_mask, False

        y_indices, x_indices = np.where(mask_bool)
        x1, y1 = x_indices.min(), y_indices.min()
        x2, y2 = x_indices.max(), y_indices.max()

        # Extract mouth region
        mouth_roi = frame[y1:y2, x1:x2]
        mouth_mask_roi = mouth_mask[y1:y2, x1:x2]

        if mouth_roi.size == 0:
            return tongue_mask, False

        # Tongue color detection in HSV
        # Tongue is typically pinkish-red
        hsv = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2HSV)

        # Tongue color range (pinkish-red)
        lower1 = np.array([0, 50, 80], dtype=np.uint8)
        upper1 = np.array([15, 200, 255], dtype=np.uint8)
        lower2 = np.array([160, 50, 80], dtype=np.uint8)
        upper2 = np.array([180, 200, 255], dtype=np.uint8)

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        color_mask = cv2.bitwise_or(mask1, mask2)

        # Apply mouth mask
        color_mask = (color_mask.astype(np.float32) / 255.0) * mouth_mask_roi

        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        color_mask = cv2.morphologyEx(
            (color_mask * 255).astype(np.uint8),
            cv2.MORPH_OPEN, kernel
        ).astype(np.float32) / 255.0

        # Place back in full frame
        tongue_mask[y1:y2, x1:x2] = color_mask

        # Check if tongue is visible (significant area)
        tongue_visible = np.sum(tongue_mask > 0.5) > 100

        return tongue_mask, tongue_visible


def create_adaptive_mouth_mask(
    face: Any,
    frame: np.ndarray,
    feather: int = 15
) -> Tuple[np.ndarray, float, bool]:
    """
    Create adaptive mouth mask based on mouth state.

    Convenience function for quick mouth mask creation.

    Returns:
        (mouth_mask, mouth_open_ratio, preserve_interior)
    """
    handler = MouthHandler(feather_amount=feather)

    # Create full mouth mask
    mouth_mask, mouth_open_ratio = handler.create_mouth_mask(
        face, frame.shape[:2], "full"
    )

    # Determine if interior should be preserved
    preserve_interior = mouth_open_ratio > 0.15

    return mouth_mask, mouth_open_ratio, preserve_interior
