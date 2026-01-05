"""
ArcFace face embedding extraction.

Extracts 512-dimensional identity embeddings from face images.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import logging
from skimage import transform as trans

from ..detection.retinaface import DetectedFace

logger = logging.getLogger(__name__)

# Standard ArcFace alignment template for 112x112
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],  # left eye
    [73.5318, 51.5014],  # right eye
    [56.0252, 71.7366],  # nose
    [41.5493, 92.3655],  # left mouth
    [70.7299, 92.2041],  # right mouth
], dtype=np.float32)


class EmbeddingExtractor:
    """
    ArcFace embedding extractor.

    Extracts 512-dimensional identity vectors from aligned face images.
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        input_size: int = 112
    ):
        """
        Initialize embedding extractor.

        Args:
            model_path: Path to w600k_r50.onnx model
            session_manager: SessionManager instance
            input_size: Model input size (112 for ArcFace)
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.input_size = input_size
        self.session_id = "arcface"
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the extractor by loading the model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load ArcFace model")
            return False

        # Get input name
        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_name = input_info[0]['name']
            logger.info(f"ArcFace input: {input_info[0]}")

        self._initialized = True
        logger.info("ArcFace embedding extractor initialized")
        return True

    def extract(
        self,
        image: np.ndarray,
        face: DetectedFace
    ) -> Optional[np.ndarray]:
        """
        Extract embedding from a detected face.

        Args:
            image: BGR image array
            face: DetectedFace with landmarks

        Returns:
            512-dimensional normalized embedding or None
        """
        if not self._initialized:
            logger.warning("Embedding extractor not initialized")
            return None

        try:
            # Align face to template
            aligned = self._align_face(image, face.kps)

            # Preprocess
            input_blob = self._preprocess(aligned)

            # Run inference
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_name: input_blob}
            )

            if outputs is None:
                return None

            # Normalize embedding
            embedding = outputs[0][0]
            embedding = embedding / np.linalg.norm(embedding)

            return embedding.astype(np.float32)

        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}", exc_info=True)
            return None

    def extract_from_aligned(self, aligned_face: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract embedding from pre-aligned face.

        Args:
            aligned_face: 112x112 BGR aligned face

        Returns:
            512-dimensional normalized embedding or None
        """
        if not self._initialized:
            logger.warning("Embedding extractor not initialized")
            return None

        try:
            input_blob = self._preprocess(aligned_face)

            outputs = self.session_manager.run(
                self.session_id,
                {self._input_name: input_blob}
            )

            if outputs is None:
                return None

            embedding = outputs[0][0]
            embedding = embedding / np.linalg.norm(embedding)

            return embedding.astype(np.float32)

        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}", exc_info=True)
            return None

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score (0-1, higher = more similar)
        """
        # Both should be normalized, but normalize just in case
        e1 = embedding1 / np.linalg.norm(embedding1)
        e2 = embedding2 / np.linalg.norm(embedding2)

        # Cosine similarity
        similarity = np.dot(e1, e2)

        # Convert to 0-1 range
        return float((similarity + 1) / 2)

    def _align_face(
        self,
        image: np.ndarray,
        landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Align face to standard template using affine transform.

        Args:
            image: BGR image
            landmarks: 5-point landmarks

        Returns:
            112x112 aligned face image
        """
        # Estimate affine transform
        tform = trans.SimilarityTransform()
        try:
            tform = trans.SimilarityTransform.from_estimate(landmarks, ARCFACE_TEMPLATE)
        except AttributeError:
            tform.estimate(landmarks, ARCFACE_TEMPLATE)

        M = tform.params[0:2, :]

        # Warp image - use BORDER_REPLICATE to avoid black edges
        aligned = cv2.warpAffine(
            image, M,
            (self.input_size, self.input_size),
            borderMode=cv2.BORDER_REPLICATE
        )

        return aligned

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        """
        Preprocess aligned face for inference.

        Args:
            face: 112x112 BGR face image

        Returns:
            Preprocessed input blob
        """
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Normalize to [-1, 1]
        blob = face_rgb.astype(np.float32)
        blob = (blob - 127.5) / 127.5

        # Transpose to CHW
        blob = blob.transpose(2, 0, 1)

        # Add batch dimension
        blob = np.expand_dims(blob, 0)

        return blob

    def get_aligned_face(
        self,
        image: np.ndarray,
        face: DetectedFace
    ) -> np.ndarray:
        """
        Get aligned face image (useful for visualization).

        Args:
            image: BGR image
            face: DetectedFace with landmarks

        Returns:
            112x112 aligned face image
        """
        return self._align_face(image, face.kps)

    @property
    def is_initialized(self) -> bool:
        """Check if extractor is initialized."""
        return self._initialized
