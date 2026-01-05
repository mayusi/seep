"""
Face analyser singleton - Deep-Live-Cam architecture.

Global FaceAnalysis instance for face detection and embedding.
"""

import threading
from typing import Optional, List, Any
import numpy as np
import logging

from src import globals

logger = logging.getLogger(__name__)

# Singleton instance
FACE_ANALYSER = None
THREAD_LOCK = threading.Lock()


def get_face_analyser():
    """
    Get or create the global FaceAnalysis instance.

    Uses our fixed insightface_compat layer for face detection and analysis.
    """
    global FACE_ANALYSER

    with THREAD_LOCK:
        if FACE_ANALYSER is None:
            # Use our fixed compatibility layer
            from src.core.insightface_compat import FaceAnalysis
            logger.info("Using insightface_compat layer")

            logger.info("Initializing FaceAnalysis...")
            FACE_ANALYSER = FaceAnalysis(
                name='buffalo_l',
                providers=globals.execution_providers
            )
            FACE_ANALYSER.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("FaceAnalysis initialized successfully")

    return FACE_ANALYSER


def clear_face_analyser():
    """Clear the cached face analyser (for reinitialization)."""
    global FACE_ANALYSER
    with THREAD_LOCK:
        FACE_ANALYSER = None
        logger.info("Face analyser cleared")


def get_one_face(frame: np.ndarray, fast_mode: bool = False) -> Optional[Any]:
    """
    Get single (leftmost) face from frame.

    Args:
        frame: BGR image array
        fast_mode: If True, downscale frame before detection (2-3x faster)

    Returns:
        Face object or None
    """
    import cv2

    try:
        analyser = get_face_analyser()

        work_frame = frame
        scale = 1.0

        # Fast mode: downscale for faster detection
        if fast_mode:
            h, w = frame.shape[:2]
            target_size = 480  # Reduced from 640+

            if max(h, w) > target_size:
                scale = target_size / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                work_frame = cv2.resize(frame, (new_w, new_h))

        faces = analyser.get(work_frame)

        if faces:
            # Scale results back to original coordinates
            if scale < 1.0:
                for face in faces:
                    if hasattr(face, 'bbox'):
                        face.bbox = face.bbox / scale
                    if hasattr(face, 'kps') and face.kps is not None:
                        face.kps = face.kps / scale

            # Return the leftmost face (smallest x coordinate)
            return min(faces, key=lambda x: x.bbox[0])

    except Exception as e:
        logger.error(f"Error detecting face: {e}", exc_info=True)
    return None


def get_many_faces(frame: np.ndarray) -> List[Any]:
    """
    Get all faces from frame.

    Args:
        frame: BGR image array

    Returns:
        List of Face objects (may be empty)
    """
    try:
        faces = get_face_analyser().get(frame)
        return faces if faces else []
    except Exception as e:
        logger.error(f"Error detecting faces: {e}")
        return []


def find_similar_face(frame: np.ndarray, reference_face: Any, threshold: float = 0.6) -> Optional[Any]:
    """
    Find face most similar to reference in frame.

    Args:
        frame: BGR image array
        reference_face: Face to match against
        threshold: Minimum similarity score

    Returns:
        Most similar Face or None
    """
    faces = get_many_faces(frame)
    if not faces or reference_face is None:
        return None

    ref_embedding = reference_face.normed_embedding
    if ref_embedding is None:
        return None

    best_face = None
    best_score = threshold

    for face in faces:
        if face.normed_embedding is None:
            continue

        # Cosine similarity
        score = np.dot(ref_embedding, face.normed_embedding)
        if score > best_score:
            best_score = score
            best_face = face

    return best_face
