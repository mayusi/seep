"""
Face detection using MediaPipe Tasks API or OpenCV fallback.
"""
import cv2
import numpy as np
from typing import List, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Face:
    """Detected face data."""
    bbox: np.ndarray  # [x1, y1, x2, y2]
    kps: np.ndarray  # 5-point landmarks
    det_score: float
    embedding: Optional[np.ndarray] = None
    normed_embedding: Optional[np.ndarray] = None


class FaceDetector:
    """Face detection using MediaPipe Tasks API or OpenCV Haar cascade."""

    def __init__(self, det_thresh: float = 0.5):
        """
        Initialize face detector.

        Args:
            det_thresh: Detection confidence threshold
        """
        self.det_thresh = det_thresh
        self.detector = None
        self.cascade = None
        self._use_opencv = False
        self._initialized = False

    def initialize(self, providers: List[tuple] = None) -> bool:
        """
        Initialize the detector.

        Args:
            providers: Ignored for MediaPipe/OpenCV (kept for compatibility)

        Returns:
            True if successful
        """
        # Try MediaPipe Tasks API first
        if self._initialize_mediapipe():
            return True

        # Fallback to OpenCV Haar cascade
        return self._initialize_opencv_fallback()

    def _initialize_mediapipe(self) -> bool:
        """Initialize MediaPipe Tasks API face detector."""
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            # Get or download model
            model_path = self._get_model_path()

            # Create detector options
            base_options = python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                min_detection_confidence=self.det_thresh
            )

            self.detector = vision.FaceDetector.create_from_options(options)
            self._use_opencv = False
            self._initialized = True
            logger.info("Face detector initialized with MediaPipe Tasks API")
            return True

        except Exception as e:
            logger.warning(f"MediaPipe Tasks API not available: {e}")
            return False

    def _get_model_path(self):
        """Get or download the MediaPipe face detection model."""
        from pathlib import Path
        import urllib.request

        models_dir = Path(__file__).parent.parent.parent / "models"
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / "blaze_face_short_range.tflite"

        if not model_path.exists():
            logger.info("Downloading MediaPipe face detection model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
            urllib.request.urlretrieve(url, model_path)
            logger.info(f"Downloaded to {model_path}")

        return model_path

    def _initialize_opencv_fallback(self) -> bool:
        """Initialize OpenCV Haar cascade as fallback."""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.cascade = cv2.CascadeClassifier(cascade_path)
            if self.cascade.empty():
                raise RuntimeError("Failed to load Haar cascade")

            self._use_opencv = True
            self._initialized = True
            logger.info("Using OpenCV Haar cascade for face detection (fallback)")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize OpenCV fallback: {e}")
            return False

    def detect(self, image: np.ndarray, max_faces: int = 1) -> List[Face]:
        """
        Detect faces in image.

        Args:
            image: BGR image array
            max_faces: Maximum number of faces to return

        Returns:
            List of detected Face objects
        """
        if not self._initialized:
            logger.warning("Detector not initialized")
            return []

        if self._use_opencv:
            return self._detect_opencv(image, max_faces)
        else:
            return self._detect_mediapipe(image, max_faces)

    def _detect_mediapipe(self, image: np.ndarray, max_faces: int) -> List[Face]:
        """Detect faces using MediaPipe Tasks API."""
        try:
            import mediapipe as mp

            h, w = image.shape[:2]

            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

            # Detect faces
            result = self.detector.detect(mp_image)

            if not result.detections:
                return []

            faces = []
            for detection in result.detections:
                score = detection.categories[0].score
                if score < self.det_thresh:
                    continue

                # Get bounding box
                bbox = detection.bounding_box
                x1 = bbox.origin_x
                y1 = bbox.origin_y
                x2 = x1 + bbox.width
                y2 = y1 + bbox.height

                # Clamp to image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                bbox_arr = np.array([x1, y1, x2, y2], dtype=np.float32)

                # Get keypoints and convert to 5-point format
                kps = self._get_5_point_landmarks(detection.keypoints, w, h)

                face = Face(
                    bbox=bbox_arr,
                    kps=kps,
                    det_score=score
                )
                faces.append(face)

            # Sort by face size (largest first)
            faces = sorted(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True
            )

            return faces[:max_faces]

        except Exception as e:
            logger.error(f"MediaPipe face detection failed: {e}")
            return []

    def _detect_opencv(self, image: np.ndarray, max_faces: int) -> List[Face]:
        """Detect faces using OpenCV Haar cascade."""
        try:
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            detections = self.cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            faces = []
            for (x, y, fw, fh) in detections:
                bbox = np.array([x, y, x + fw, y + fh], dtype=np.float32)

                # Estimate 5-point landmarks from bbox
                kps = self._estimate_landmarks_from_bbox(bbox)

                face = Face(
                    bbox=bbox,
                    kps=kps,
                    det_score=0.9  # Fixed confidence for cascade
                )
                faces.append(face)

            # Sort by face size
            faces = sorted(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True
            )

            return faces[:max_faces]

        except Exception as e:
            logger.error(f"OpenCV detection failed: {e}")
            return []

    def _estimate_landmarks_from_bbox(self, bbox: np.ndarray) -> np.ndarray:
        """Estimate 5-point landmarks from bounding box."""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        # Estimate landmark positions based on typical face proportions
        left_eye = [x1 + w * 0.3, y1 + h * 0.35]
        right_eye = [x1 + w * 0.7, y1 + h * 0.35]
        nose = [x1 + w * 0.5, y1 + h * 0.55]
        left_mouth = [x1 + w * 0.35, y1 + h * 0.75]
        right_mouth = [x1 + w * 0.65, y1 + h * 0.75]

        return np.array([left_eye, right_eye, nose, left_mouth, right_mouth], dtype=np.float32)

    def _get_5_point_landmarks(self, keypoints, w: int, h: int) -> np.ndarray:
        """
        Convert MediaPipe keypoints to 5-point landmarks.

        MediaPipe provides:
        0: right eye, 1: left eye, 2: nose tip, 3: mouth center,
        4: right ear, 5: left ear

        We need for face swap:
        0: left eye, 1: right eye, 2: nose, 3: left mouth, 4: right mouth
        """
        # Extract keypoints
        points = []
        for kp in keypoints:
            points.append([kp.x * w, kp.y * h])
        points = np.array(points)

        # Map to 5-point format
        left_eye = points[1] if len(points) > 1 else points[0]
        right_eye = points[0]
        nose = points[2] if len(points) > 2 else (left_eye + right_eye) / 2
        mouth_center = points[3] if len(points) > 3 else nose + np.array([0, 20])

        # Estimate mouth corners from mouth center and eye positions
        eye_dist = np.linalg.norm(right_eye - left_eye)
        mouth_width = eye_dist * 0.5

        left_mouth = mouth_center.copy()
        left_mouth[0] -= mouth_width / 2
        right_mouth = mouth_center.copy()
        right_mouth[0] += mouth_width / 2

        kps = np.array([
            left_eye,
            right_eye,
            nose,
            left_mouth,
            right_mouth
        ], dtype=np.float32)

        return kps

    def detect_single(self, image: np.ndarray) -> Optional[Face]:
        """
        Detect single (largest) face in image.

        Args:
            image: BGR image array

        Returns:
            Face object or None
        """
        faces = self.detect(image, max_faces=1)
        return faces[0] if faces else None

    def close(self) -> None:
        """Release resources."""
        if self.detector:
            self.detector.close()
            self.detector = None
        self.cascade = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """Check if detector is initialized."""
        return self._initialized
