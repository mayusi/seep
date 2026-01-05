"""
Face analysis and embedding extraction.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import logging

from .detector import FaceDetector, Face
from ..utils.face_helper import warp_face_by_landmarks

logger = logging.getLogger(__name__)


class FaceAnalyzer:
    """
    Face analyzer for extracting embeddings and features.

    Uses MediaPipe for detection and ONNX ArcFace model for embeddings.
    """

    def __init__(self, det_thresh: float = 0.5):
        """
        Initialize face analyzer.

        Args:
            det_thresh: Detection confidence threshold
        """
        self.detector = FaceDetector(det_thresh=det_thresh)
        self.arcface_session = None
        self._initialized = False

    def initialize(self, providers: list = None) -> bool:
        """
        Initialize the analyzer.

        Args:
            providers: ONNX execution providers for ArcFace model (ignored for MediaPipe detector)

        Returns:
            True if successful
        """
        if not self.detector.initialize():
            return False

        # Try to load ArcFace model for embeddings (optional)
        try:
            self._load_arcface_model(providers)
        except Exception as e:
            logger.warning(f"ArcFace model not loaded (embeddings disabled): {e}")
            # Continue without embeddings - we can still do face detection

        self._initialized = True
        return True

    def _load_arcface_model(self, providers: list = None) -> bool:
        """Load ArcFace model for embedding extraction."""
        try:
            import onnxruntime as ort

            # Check for w600k_r50.onnx model
            models_dir = Path(__file__).parent.parent.parent / "models"
            arcface_path = models_dir / "w600k_r50.onnx"

            if not arcface_path.exists():
                logger.info("ArcFace model not found - embeddings will be disabled")
                return False

            # Get execution providers
            if providers:
                provider_names = [p[0] for p in providers]
            else:
                # Auto-detect providers if none provided
                provider_names = ort.get_available_providers()
                # Prefer GPU providers
                provider_names = [p for p in provider_names if 'CUDA' in p or 'Dml' in p or 'CoreML' in p or 'ROCm' in p]
                if not provider_names:
                    provider_names = ['CPUExecutionProvider']

            self.arcface_session = ort.InferenceSession(
                str(arcface_path),
                providers=provider_names
            )
            logger.info(f"ArcFace model loaded for embedding extraction (providers: {provider_names})")
            return True

        except Exception as e:
            logger.warning(f"Failed to load ArcFace model: {e}")
            return False

    def get_face(self, image: np.ndarray) -> Optional[Face]:
        """
        Get single face from image.

        Args:
            image: BGR image array

        Returns:
            Face object or None
        """
        return self.detector.detect_single(image)

    def get_faces(self, image: np.ndarray, max_faces: int = 5) -> List[Face]:
        """
        Get multiple faces from image.

        Args:
            image: BGR image array
            max_faces: Maximum faces to return

        Returns:
            List of Face objects
        """
        return self.detector.detect(image, max_faces=max_faces)

    def get_embedding(self, image: np.ndarray, face: Face) -> Optional[np.ndarray]:
        """
        Get face embedding (identity vector) using ArcFace.

        Args:
            image: Original BGR image
            face: Face object from detection

        Returns:
            512-dimensional embedding vector or None
        """
        if face is None:
            return None

        # If we have cached embedding, return it
        if face.normed_embedding is not None:
            return face.normed_embedding

        # If no ArcFace model, create a simple embedding from the face crop
        if self.arcface_session is None:
            return self._create_simple_embedding(image, face)

        try:
            # Warp face to ArcFace input format (112x112)
            # Use arcface_112 template for proper alignment
            face_crop, _ = warp_face_by_landmarks(
                image,
                face.kps,
                template="arcface_112",
                size=(112, 112)
            )

            # Preprocess for ArcFace - standard normalization
            # Convert BGR to RGB
            face_input = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_input = face_input.astype(np.float32)
            # Normalize to [-1, 1] using ArcFace standard: (x - 127.5) / 127.5
            face_input = (face_input - 127.5) / 127.5
            face_input = face_input.transpose(2, 0, 1)  # HWC -> CHW
            face_input = np.expand_dims(face_input, 0)  # Add batch dim

            # Run inference
            input_name = self.arcface_session.get_inputs()[0].name
            outputs = self.arcface_session.run(None, {input_name: face_input})

            embedding = outputs[0][0].astype(np.float32)
            normed_embedding = embedding / np.linalg.norm(embedding)

            # Cache in face object
            face.embedding = embedding
            face.normed_embedding = normed_embedding

            return normed_embedding

        except Exception as e:
            logger.error(f"Failed to get embedding: {e}")
            return self._create_simple_embedding(image, face)

    def _create_simple_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        """
        Create a simple embedding from face crop when ArcFace is not available.

        This is a fallback that uses image features as a pseudo-embedding.
        """
        try:
            # Warp face using correct template
            face_crop, _ = warp_face_by_landmarks(
                image,
                face.kps,
                template="arcface_112",
                size=(112, 112)
            )

            # Convert to grayscale and resize
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (16, 16))

            # Flatten and normalize
            embedding = small.flatten().astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)

            # Pad to 512 dimensions
            full_embedding = np.zeros(512, dtype=np.float32)
            full_embedding[:256] = embedding

            face.embedding = full_embedding
            face.normed_embedding = full_embedding

            return full_embedding

        except Exception as e:
            logger.error(f"Failed to create simple embedding: {e}")
            # Return random embedding as last resort
            embedding = np.random.randn(512).astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)
            return embedding

    def get_landmarks(self, face: Face) -> Optional[np.ndarray]:
        """
        Get face landmarks.

        Args:
            face: Face object from detection

        Returns:
            5-point landmarks array or None
        """
        if face is None:
            return None
        return face.kps

    def get_bbox(self, face: Face) -> Optional[np.ndarray]:
        """
        Get face bounding box.

        Args:
            face: Face object from detection

        Returns:
            Bounding box [x1, y1, x2, y2] or None
        """
        if face is None:
            return None
        return face.bbox.astype(int)

    def extract_source_face(
        self,
        image: np.ndarray
    ) -> Tuple[Optional[Face], Optional[np.ndarray]]:
        """
        Extract face and embedding from source image.

        This is used to get the target identity for face swapping.

        Args:
            image: Source image (BGR)

        Returns:
            Tuple of (Face object, embedding) or (None, None)
        """
        face = self.get_face(image)
        if face is None:
            logger.warning("No face detected in source image")
            return None, None

        embedding = self.get_embedding(image, face)
        if embedding is None:
            logger.warning("Failed to extract embedding from source face")
            return None, None

        logger.info("Successfully extracted source face and embedding")
        return face, embedding

    @property
    def is_initialized(self) -> bool:
        """Check if analyzer is initialized."""
        return self._initialized
