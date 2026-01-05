"""
Source face preprocessing for optimal face swap results.

This module handles:
1. Face detection and validation in source image
2. Proper alignment to match inswapper expectations
3. Quality enhancement of source face
4. Embedding extraction with correct preprocessing
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import logging

from .detector import FaceDetector, Face
from ..utils.face_helper import (
    warp_face_by_landmarks,
    ARCFACE_TEMPLATE_112,
    INSWAPPER_TEMPLATE_128
)

logger = logging.getLogger(__name__)


@dataclass
class ProcessedSourceFace:
    """Container for processed source face data."""
    original_image: np.ndarray      # Original uploaded image
    face: Face                       # Detected face object
    aligned_face_112: np.ndarray    # Aligned face for ArcFace (112x112)
    aligned_face_128: np.ndarray    # Aligned face for display (128x128)
    embedding: np.ndarray           # 512-d normalized embedding
    quality_score: float            # Face quality score (0-1)


class SourceFaceProcessor:
    """
    Preprocesses source face images for optimal face swapping.

    Ensures the source face is:
    1. Properly detected with accurate landmarks
    2. Aligned to the correct template
    3. Enhanced for better quality
    4. Embedded correctly for the inswapper model
    """

    def __init__(self, det_thresh: float = 0.5):
        """
        Initialize source face processor.

        Args:
            det_thresh: Detection confidence threshold
        """
        self.detector = FaceDetector(det_thresh=det_thresh)
        self.arcface_session = None
        self._initialized = False

    def initialize(self, providers: list = None) -> bool:
        """
        Initialize the processor.

        Args:
            providers: ONNX execution providers

        Returns:
            True if successful
        """
        if not self.detector.initialize(providers):
            logger.error("Failed to initialize face detector")
            return False

        # Load ArcFace model for embeddings
        self._load_arcface_model(providers)

        self._initialized = True
        logger.info("Source face processor initialized")
        return True

    def _load_arcface_model(self, providers: list = None) -> bool:
        """Load ArcFace model for embedding extraction."""
        try:
            import onnxruntime as ort

            models_dir = Path(__file__).parent.parent.parent / "models"
            arcface_path = models_dir / "w600k_r50.onnx"

            if not arcface_path.exists():
                logger.warning("ArcFace model not found - using fallback embedding")
                return False

            provider_names = [p[0] for p in providers] if providers else None
            self.arcface_session = ort.InferenceSession(
                str(arcface_path),
                providers=provider_names
            )
            logger.info("ArcFace model loaded for source face processing")
            return True

        except Exception as e:
            logger.warning(f"Failed to load ArcFace model: {e}")
            return False

    def process_source_image(
        self,
        image: np.ndarray,
        enhance: bool = True
    ) -> Optional[ProcessedSourceFace]:
        """
        Process a source image for face swapping.

        This is the main entry point for preparing a source face.

        Args:
            image: Source image (BGR)
            enhance: Whether to apply quality enhancement

        Returns:
            ProcessedSourceFace or None if no valid face found
        """
        if not self._initialized:
            logger.error("Processor not initialized")
            return None

        # Step 1: Detect face with high quality requirements
        face = self._detect_best_face(image)
        if face is None:
            logger.warning("No suitable face found in source image")
            return None

        # Step 2: Validate face quality
        quality_score = self._assess_face_quality(image, face)
        if quality_score < 0.3:
            logger.warning(f"Face quality too low: {quality_score:.2f}")
            # Continue anyway but log warning

        # Step 3: Align face to standard templates
        aligned_112, aligned_128 = self._align_face(image, face)
        if aligned_112 is None:
            logger.error("Failed to align face")
            return None

        # Step 4: Enhance face quality if requested
        if enhance:
            aligned_112 = self._enhance_face(aligned_112)
            aligned_128 = self._enhance_face(aligned_128)

        # Step 5: Extract embedding
        embedding = self._extract_embedding(aligned_112)
        if embedding is None:
            logger.error("Failed to extract embedding")
            return None

        return ProcessedSourceFace(
            original_image=image,
            face=face,
            aligned_face_112=aligned_112,
            aligned_face_128=aligned_128,
            embedding=embedding,
            quality_score=quality_score
        )

    def _detect_best_face(self, image: np.ndarray) -> Optional[Face]:
        """
        Detect the best face in the image.

        Selects the largest, most frontal face with highest confidence.
        """
        faces = self.detector.detect(image, max_faces=5)

        if not faces:
            return None

        # Score each face based on size, confidence, and frontality
        best_face = None
        best_score = -1

        h, w = image.shape[:2]

        for face in faces:
            # Size score (larger is better)
            face_area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
            size_score = face_area / (w * h)

            # Confidence score
            conf_score = face.det_score

            # Frontality score (eyes should be roughly level)
            if face.kps is not None and len(face.kps) >= 2:
                left_eye, right_eye = face.kps[0], face.kps[1]
                eye_angle = abs(np.arctan2(
                    right_eye[1] - left_eye[1],
                    right_eye[0] - left_eye[0]
                ))
                frontal_score = 1.0 - min(eye_angle / (np.pi / 4), 1.0)
            else:
                frontal_score = 0.5

            # Combined score
            total_score = (size_score * 0.3 + conf_score * 0.4 + frontal_score * 0.3)

            if total_score > best_score:
                best_score = total_score
                best_face = face

        return best_face

    def _assess_face_quality(self, image: np.ndarray, face: Face) -> float:
        """
        Assess the quality of a detected face.

        Returns a score from 0-1 based on:
        - Sharpness
        - Brightness
        - Face size
        """
        try:
            # Extract face region
            x1, y1, x2, y2 = face.bbox.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

            face_crop = image[y1:y2, x1:x2]

            if face_crop.size == 0:
                return 0.0

            # Sharpness (Laplacian variance)
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(laplacian_var / 500, 1.0)

            # Brightness (should be in mid-range)
            brightness = gray.mean() / 255
            brightness_score = 1.0 - abs(brightness - 0.5) * 2

            # Size (face should be reasonably large)
            face_area = (x2 - x1) * (y2 - y1)
            image_area = image.shape[0] * image.shape[1]
            size_ratio = face_area / image_area
            size_score = min(size_ratio * 10, 1.0)  # Good if face is >10% of image

            # Combined quality score
            quality = (sharpness_score * 0.4 + brightness_score * 0.3 + size_score * 0.3)

            return float(quality)

        except Exception as e:
            logger.warning(f"Failed to assess face quality: {e}")
            return 0.5

    def _align_face(
        self,
        image: np.ndarray,
        face: Face
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Align face to standard templates.

        Returns:
            Tuple of (112x112 aligned, 128x128 aligned)
        """
        try:
            # Align to 112x112 for ArcFace embedding
            aligned_112, _ = warp_face_by_landmarks(
                image,
                face.kps,
                template="arcface_112",
                size=(112, 112)
            )

            # Align to 128x128 for inswapper/display
            aligned_128, _ = warp_face_by_landmarks(
                image,
                face.kps,
                template="inswapper_128",
                size=(128, 128)
            )

            return aligned_112, aligned_128

        except Exception as e:
            logger.error(f"Failed to align face: {e}")
            return None, None

    def _enhance_face(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Apply subtle enhancement to face crop.

        Uses histogram equalization and denoising for better quality.
        """
        try:
            # Convert to LAB color space
            lab = cv2.cvtColor(face_crop, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE to L channel for contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            l_enhanced = clahe.apply(l)

            # Merge back
            lab_enhanced = cv2.merge([l_enhanced, a, b])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

            # Light denoising
            enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)

            return enhanced

        except Exception as e:
            logger.warning(f"Face enhancement failed: {e}")
            return face_crop

    def _extract_embedding(self, aligned_face: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract 512-d embedding from aligned face.

        Args:
            aligned_face: 112x112 aligned face image (BGR)

        Returns:
            Normalized 512-d embedding vector
        """
        if self.arcface_session is None:
            return self._create_fallback_embedding(aligned_face)

        try:
            # Preprocess for ArcFace
            # Convert BGR to RGB
            face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)

            # Resize if needed
            if face_rgb.shape[:2] != (112, 112):
                face_rgb = cv2.resize(face_rgb, (112, 112))

            # Normalize to [-1, 1] range (ArcFace standard)
            face_input = face_rgb.astype(np.float32)
            face_input = (face_input - 127.5) / 127.5

            # Transpose to CHW and add batch dimension
            face_input = face_input.transpose(2, 0, 1)
            face_input = np.expand_dims(face_input, 0)

            # Run inference
            input_name = self.arcface_session.get_inputs()[0].name
            outputs = self.arcface_session.run(None, {input_name: face_input})

            # Extract and normalize embedding
            embedding = outputs[0][0].astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)

            logger.debug(f"Extracted embedding with norm: {np.linalg.norm(embedding):.4f}")

            return embedding

        except Exception as e:
            logger.error(f"Failed to extract embedding: {e}")
            return self._create_fallback_embedding(aligned_face)

    def _create_fallback_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        Create a fallback embedding when ArcFace is not available.

        Uses image features to create a pseudo-embedding.
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2GRAY)

            # Resize to 32x16 = 512 values
            small = cv2.resize(gray, (32, 16))

            # Flatten and normalize
            embedding = small.flatten().astype(np.float32)
            embedding = embedding - embedding.mean()
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            return embedding

        except Exception as e:
            logger.error(f"Failed to create fallback embedding: {e}")
            # Return zero embedding as last resort
            return np.zeros(512, dtype=np.float32)

    def get_display_image(
        self,
        processed: ProcessedSourceFace,
        size: Tuple[int, int] = (128, 128)
    ) -> np.ndarray:
        """
        Get a display-ready version of the processed source face.

        Args:
            processed: ProcessedSourceFace object
            size: Output size

        Returns:
            BGR image for display
        """
        if size == (128, 128):
            return processed.aligned_face_128
        else:
            return cv2.resize(processed.aligned_face_128, size)

    @property
    def is_initialized(self) -> bool:
        """Check if processor is initialized."""
        return self._initialized
