"""
MediaPipe Pose detection for body tracking.

Detects 33 body landmarks for pose-driven avatar animation.
Runs at 30+ FPS on CPU.
"""
import numpy as np
from typing import Optional, List, Tuple, NamedTuple
import logging
import threading
import cv2

logger = logging.getLogger(__name__)

# Singleton instance
_POSE_DETECTOR = None
_LOCK = threading.Lock()


class PoseLandmark(NamedTuple):
    """Single pose landmark with 3D coordinates and visibility."""
    x: float  # Normalized x (0-1)
    y: float  # Normalized y (0-1)
    z: float  # Depth estimate (relative)
    visibility: float  # Confidence (0-1)


class PoseResult(NamedTuple):
    """Full pose detection result."""
    landmarks: List[PoseLandmark]  # 33 landmarks
    world_landmarks: Optional[List[PoseLandmark]]  # 3D world coordinates
    segmentation_mask: Optional[np.ndarray]  # Body segmentation mask


# MediaPipe Pose landmark indices
class PoseLandmarkIndex:
    """MediaPipe Pose landmark indices."""
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


class PoseDetector:
    """
    MediaPipe Pose detector for real-time body tracking.

    Features:
    - 33 body landmarks
    - 30+ FPS on CPU
    - Optional body segmentation mask
    """

    def __init__(
        self,
        static_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize pose detector.

        Args:
            static_mode: If True, treat each image independently
            model_complexity: 0 (lite), 1 (full), 2 (heavy)
            smooth_landmarks: Smooth landmarks across frames
            enable_segmentation: Enable body segmentation mask
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        self.static_mode = static_mode
        self.model_complexity = model_complexity
        self.smooth_landmarks = smooth_landmarks
        self.enable_segmentation = enable_segmentation
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._pose = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize MediaPipe Pose model."""
        if self._initialized:
            return True

        try:
            import mediapipe as mp

            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._mp_drawing_styles = mp.solutions.drawing_styles

            self._pose = self._mp_pose.Pose(
                static_image_mode=self.static_mode,
                model_complexity=self.model_complexity,
                smooth_landmarks=self.smooth_landmarks,
                enable_segmentation=self.enable_segmentation,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )

            self._initialized = True
            logger.info(f"MediaPipe Pose initialized (complexity={self.model_complexity})")
            return True

        except ImportError:
            logger.error("MediaPipe not installed. Run: pip install mediapipe")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Pose: {e}")
            return False

    def detect(self, image: np.ndarray) -> Optional[PoseResult]:
        """
        Detect pose in image.

        Args:
            image: BGR image

        Returns:
            PoseResult or None if no pose detected
        """
        if not self._initialized:
            if not self.initialize():
                return None

        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Process
            results = self._pose.process(image_rgb)

            if not results.pose_landmarks:
                return None

            # Extract landmarks
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.append(PoseLandmark(
                    x=lm.x,
                    y=lm.y,
                    z=lm.z,
                    visibility=lm.visibility
                ))

            # Extract world landmarks if available
            world_landmarks = None
            if results.pose_world_landmarks:
                world_landmarks = []
                for lm in results.pose_world_landmarks.landmark:
                    world_landmarks.append(PoseLandmark(
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility
                    ))

            # Get segmentation mask if enabled
            segmentation_mask = None
            if self.enable_segmentation and results.segmentation_mask is not None:
                segmentation_mask = results.segmentation_mask

            return PoseResult(
                landmarks=landmarks,
                world_landmarks=world_landmarks,
                segmentation_mask=segmentation_mask
            )

        except Exception as e:
            logger.warning(f"Pose detection failed: {e}")
            return None

    def draw_landmarks(
        self,
        image: np.ndarray,
        pose_result: PoseResult,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        Draw pose landmarks on image.

        Args:
            image: BGR image
            pose_result: Detection result
            draw_connections: Draw skeleton connections

        Returns:
            Image with landmarks drawn
        """
        if not self._initialized or pose_result is None:
            return image

        try:
            import mediapipe as mp

            # Create landmark proto
            landmark_proto = mp.framework.formats.landmark_pb2.NormalizedLandmarkList()
            for lm in pose_result.landmarks:
                landmark_proto.landmark.add(
                    x=lm.x,
                    y=lm.y,
                    z=lm.z,
                    visibility=lm.visibility
                )

            result_image = image.copy()

            self._mp_drawing.draw_landmarks(
                result_image,
                landmark_proto,
                self._mp_pose.POSE_CONNECTIONS if draw_connections else None,
                landmark_drawing_spec=self._mp_drawing_styles.get_default_pose_landmarks_style()
            )

            return result_image

        except Exception as e:
            logger.warning(f"Failed to draw landmarks: {e}")
            return image

    def get_landmark_coords(
        self,
        pose_result: PoseResult,
        image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Get landmark pixel coordinates.

        Args:
            pose_result: Detection result
            image_shape: (height, width) of image

        Returns:
            Array of (x, y) pixel coordinates for each landmark
        """
        h, w = image_shape
        coords = np.zeros((len(pose_result.landmarks), 2), dtype=np.int32)

        for i, lm in enumerate(pose_result.landmarks):
            coords[i] = (int(lm.x * w), int(lm.y * h))

        return coords

    def get_body_bbox(
        self,
        pose_result: PoseResult,
        image_shape: Tuple[int, int],
        padding: float = 0.1
    ) -> Tuple[int, int, int, int]:
        """
        Get bounding box around body.

        Args:
            pose_result: Detection result
            image_shape: (height, width) of image
            padding: Padding as fraction of bbox size

        Returns:
            (x1, y1, x2, y2) bounding box
        """
        coords = self.get_landmark_coords(pose_result, image_shape)

        # Filter by visibility
        visible_coords = coords[[
            lm.visibility > 0.5 for lm in pose_result.landmarks
        ]]

        if len(visible_coords) == 0:
            return (0, 0, image_shape[1], image_shape[0])

        x1, y1 = visible_coords.min(axis=0)
        x2, y2 = visible_coords.max(axis=0)

        # Add padding
        w, h = x2 - x1, y2 - y1
        pad_x = int(w * padding)
        pad_y = int(h * padding)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(image_shape[1], x2 + pad_x)
        y2 = min(image_shape[0], y2 + pad_y)

        return (x1, y1, x2, y2)

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def close(self):
        """Release resources."""
        if self._pose:
            self._pose.close()
            self._pose = None
        self._initialized = False


def get_pose_detector(
    enable_segmentation: bool = False,
    model_complexity: int = 1
) -> PoseDetector:
    """Get or create the global pose detector instance."""
    global _POSE_DETECTOR

    with _LOCK:
        if _POSE_DETECTOR is None:
            _POSE_DETECTOR = PoseDetector(
                enable_segmentation=enable_segmentation,
                model_complexity=model_complexity
            )

    return _POSE_DETECTOR
