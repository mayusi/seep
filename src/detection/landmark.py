"""
106-point facial landmark detector.

Provides high-accuracy facial landmark detection for precise face alignment.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import logging

from .retinaface import DetectedFace

logger = logging.getLogger(__name__)


class LandmarkDetector:
    """
    106-point facial landmark detector.

    Provides detailed facial landmarks for:
    - Precise face alignment
    - Expression analysis
    - Face region segmentation
    """

    # 106-point to 5-point mapping indices
    # Based on InsightFace landmark ordering (from landmark_param.h)
    # Reference: https://github.com/deepinsight/insightface/blob/master/cpp-package/inspireface/cpp/inspireface/track_module/landmark/landmark_param.h
    LANDMARK_106_TO_5 = {
        'left_eye': 38,      # Left eye center (average of eye points)
        'right_eye': 88,     # Right eye center (average of eye points)
        'nose': 86,          # Nose tip
        'left_mouth': 52,    # Left mouth corner
        'right_mouth': 61,   # Right mouth corner
    }

    # Alternative mapping from InsightFace C++ implementation
    # These are semantic indices that may differ from the eye-average approach
    LANDMARK_106_TO_5_ALT = {
        'left_eye': 67,      # Left eye center (semantic)
        'right_eye': 68,     # Right eye center (semantic)
        'nose': 100,         # Nose corner
        'left_mouth': 104,   # Left mouth corner
        'right_mouth': 105,  # Right mouth corner
    }

    def __init__(
        self,
        model_path: Path,
        session_manager,
        input_size: int = 192
    ):
        """
        Initialize landmark detector.

        Args:
            model_path: Path to 2d106det.onnx model
            session_manager: SessionManager instance
            input_size: Model input size
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.input_size = input_size
        self.session_id = "landmark_106"
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the detector by loading the model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load 106-point landmark model")
            return False

        # Get input name
        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_name = input_info[0]['name']
            logger.info(f"Landmark detector input: {input_info[0]}")

        self._initialized = True
        logger.info("106-point landmark detector initialized")
        return True

    def detect(
        self,
        image: np.ndarray,
        face: DetectedFace
    ) -> Optional[np.ndarray]:
        """
        Detect 106-point landmarks for a face.

        Args:
            image: BGR image array
            face: DetectedFace with bounding box

        Returns:
            106x2 landmark array or None
        """
        if not self._initialized:
            logger.warning("Landmark detector not initialized")
            return None

        try:
            # Crop and align face region
            face_crop, transform = self._crop_face(image, face.bbox)

            # Preprocess
            input_blob = self._preprocess(face_crop)

            # Run inference
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_name: input_blob}
            )

            if outputs is None:
                return None

            # Post-process
            landmarks = self._postprocess(outputs[0], transform)

            return landmarks

        except ValueError as e:
            # Skip invalid/small bboxes quietly
            logger.debug(f"Landmark detection skipped: {e}")
            return None
        except Exception as e:
            logger.warning(f"Landmark detection failed: {e}")
            return None

    def detect_and_update(
        self,
        image: np.ndarray,
        face: DetectedFace,
        update_kps: bool = False
    ) -> DetectedFace:
        """
        Detect landmarks and update face object.

        Args:
            image: BGR image array
            face: DetectedFace to update
            update_kps: Whether to overwrite kps with 106-point derived landmarks.
                        Default False because RetinaFace's 5-point kps are more
                        accurate for face alignment than converted 106-point landmarks.

        Returns:
            Updated DetectedFace with 106-point landmarks
        """
        landmarks_106 = self.detect(image, face)

        if landmarks_106 is not None:
            face.landmarks_106 = landmarks_106
            # Only update kps if explicitly requested
            # RetinaFace's native 5-point kps are optimized for face alignment
            # and should NOT be overwritten by 106-point derived landmarks
            if update_kps:
                face.kps = self.convert_106_to_5(landmarks_106)

        return face

    def convert_106_to_5(self, landmarks_106: np.ndarray) -> np.ndarray:
        """
        Convert 106-point landmarks to 5-point.

        Args:
            landmarks_106: 106x2 landmark array

        Returns:
            5x2 landmark array [left_eye, right_eye, nose, left_mouth, right_mouth]
        """
        kps = np.array([
            landmarks_106[self.LANDMARK_106_TO_5['left_eye']],
            landmarks_106[self.LANDMARK_106_TO_5['right_eye']],
            landmarks_106[self.LANDMARK_106_TO_5['nose']],
            landmarks_106[self.LANDMARK_106_TO_5['left_mouth']],
            landmarks_106[self.LANDMARK_106_TO_5['right_mouth']],
        ], dtype=np.float32)

        return kps

    def _crop_face(
        self,
        image: np.ndarray,
        bbox: np.ndarray
    ) -> tuple:
        """
        Crop face region with padding.

        Returns:
            (face_crop, transform_matrix)
        """
        x1, y1, x2, y2 = bbox.astype(int)
        w, h = x2 - x1, y2 - y1

        # Validate bbox size - skip invalid bboxes
        if w <= 5 or h <= 5:
            raise ValueError(f"Invalid bbox size: {w}x{h}")

        # Add padding (20% on each side)
        pad = int(max(w, h) * 0.2)
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(image.shape[1], x2 + pad)
        y2 = min(image.shape[0], y2 + pad)

        # Crop
        face_crop = image[y1:y2, x1:x2]

        # Validate crop is not empty
        crop_h, crop_w = face_crop.shape[:2]
        if crop_h <= 5 or crop_w <= 5:
            raise ValueError(f"Face crop too small: {crop_w}x{crop_h}")

        # Resize to input size
        scale = self.input_size / max(crop_h, crop_w)
        new_w = max(1, int(crop_w * scale))
        new_h = max(1, int(crop_h * scale))

        face_resized = cv2.resize(face_crop, (new_w, new_h))

        # Pad to square
        padded = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = face_resized

        # Store transform for mapping landmarks back
        transform = {
            'crop_x': x1,
            'crop_y': y1,
            'crop_w': crop_w,
            'crop_h': crop_h,
            'scale': scale,
            'pad_x': pad_x,
            'pad_y': pad_y,
        }

        return padded, transform

    def _preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """Preprocess face crop for inference."""
        blob = face_crop.astype(np.float32)
        blob = blob.transpose(2, 0, 1)  # HWC -> CHW
        blob = np.expand_dims(blob, 0)  # Add batch dim
        return blob

    def _postprocess(
        self,
        output: np.ndarray,
        transform: dict
    ) -> np.ndarray:
        """
        Post-process model output to get landmarks in original image coords.

        Args:
            output: Model output (1, 212) or (1, 106, 2)
            transform: Crop transform info

        Returns:
            106x2 landmark array in original image coordinates
        """
        # Reshape output
        if output.ndim == 2 and output.shape[1] == 212:
            landmarks = output.reshape(-1, 106, 2)[0]
        else:
            landmarks = output.reshape(106, 2)

        # Landmarks are normalized to input_size, convert back
        landmarks = landmarks * self.input_size

        # Remove padding offset
        landmarks[:, 0] -= transform['pad_x']
        landmarks[:, 1] -= transform['pad_y']

        # Remove scale
        landmarks = landmarks / transform['scale']

        # Add crop offset
        landmarks[:, 0] += transform['crop_x']
        landmarks[:, 1] += transform['crop_y']

        return landmarks.astype(np.float32)

    @property
    def is_initialized(self) -> bool:
        """Check if detector is initialized."""
        return self._initialized
