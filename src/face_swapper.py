"""
Face swapper singleton - Deep-Live-Cam architecture.

Global FaceSwapper instance for face swap operations.
"""

import threading
from typing import Any, Optional, List
import numpy as np
import cv2
import logging
from pathlib import Path

from src import globals
from src.face_analyser import get_one_face, get_many_faces

logger = logging.getLogger(__name__)

# Singleton instance
FACE_SWAPPER = None
THREAD_LOCK = threading.Lock()

# Frame interpolation state (kept for compatibility but not used in smooth mode)
PREVIOUS_FRAME_RESULT = None


def get_face_swapper():
    """
    Get or create the global FaceSwapper instance.

    Uses the REAL insightface model_zoo for proper face swapping.
    """
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            # Determine model path
            models_dir = Path(globals.models_dir) if globals.models_dir else Path("models")

            # Use FP16 for CUDA, regular for other providers
            if "CUDAExecutionProvider" in globals.execution_providers:
                model_name = "inswapper_128_fp16.onnx"
            else:
                model_name = "inswapper_128.onnx"

            # Try different possible paths
            possible_paths = [
                models_dir / model_name,
                models_dir / "swapper" / model_name,
                Path("models") / model_name,
                Path("models") / "swapper" / model_name,
            ]

            # Also try the regular model if fp16 not found
            if "fp16" in model_name:
                fallback_name = model_name.replace("_fp16", "")
                possible_paths.extend([
                    models_dir / fallback_name,
                    models_dir / "swapper" / fallback_name,
                    Path("models") / fallback_name,
                ])

            model_path = None
            for path in possible_paths:
                if path.exists():
                    model_path = path
                    break

            if model_path is None:
                logger.error(f"Face swapper model not found. Tried: {possible_paths[:4]}")
                return None

            logger.info(f"Loading face swapper from: {model_path}")

            try:
                # Use our fixed compatibility layer
                from src.core.insightface_compat import get_model
                FACE_SWAPPER = get_model(
                    str(model_path),
                    providers=globals.execution_providers
                )
                logger.info("Face swapper loaded successfully")
            except Exception as e:
                logger.error(f"Error loading face swapper: {e}")
                FACE_SWAPPER = None

    return FACE_SWAPPER


def clear_face_swapper():
    """Clear the cached face swapper (for reinitialization)."""
    global FACE_SWAPPER, PREVIOUS_FRAME_RESULT
    with THREAD_LOCK:
        FACE_SWAPPER = None
        PREVIOUS_FRAME_RESULT = None
        logger.info("Face swapper cleared")


def swap_face(source_face: Any, target_face: Any, frame: np.ndarray) -> np.ndarray:
    """
    Swap source face onto target face in frame.

    This is the core swap function - exactly like Deep-Live-Cam.
    Uses enhanced Laplacian blending when enabled for seamless results.

    Args:
        source_face: Source face with embedding
        target_face: Target face to replace
        frame: BGR image array

    Returns:
        Frame with swapped face
    """
    swapper = get_face_swapper()
    if swapper is None:
        logger.warning("Face swapper not loaded, returning original frame")
        return frame

    # Store original for opacity blending
    original_frame = frame.copy()

    # Ensure input is uint8
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    try:
        # Use enhanced blending if enabled (Laplacian + face parsing)
        use_enhanced = getattr(globals, 'enhanced_blending', True)

        if use_enhanced:
            from src.processors.enhanced_swapper import enhanced_swap
            result = enhanced_swap(swapper, frame, target_face, source_face, use_enhanced_blending=True)
        else:
            # Original swap - paste_back=True handles everything
            result = swapper.get(frame, target_face, source_face, paste_back=True)

        if result is None:
            return original_frame

        # Ensure result is valid
        if not isinstance(result, np.ndarray):
            return original_frame

        # Ensure correct shape
        if result.shape != frame.shape:
            try:
                result = cv2.resize(result, (frame.shape[1], frame.shape[0]))
            except Exception:
                return original_frame

        # Clip and convert to uint8
        result = np.clip(result, 0, 255).astype(np.uint8)

    except Exception as e:
        logger.warning(f"Face swap failed: {e}")
        return original_frame

    # Apply opacity blending
    opacity = getattr(globals, 'opacity', 1.0)
    opacity = max(0.0, min(1.0, opacity))

    if opacity < 1.0:
        result = cv2.addWeighted(
            original_frame.astype(np.uint8), 1 - opacity,
            result.astype(np.uint8), opacity,
            0
        )

    # Apply face enhancement if enabled
    # Uses lightweight enhancer (5-8ms) instead of GFPGAN (100ms) for smooth FPS
    enhance = getattr(globals, 'enhance_face', False)
    if enhance and target_face is not None and hasattr(target_face, 'bbox'):
        try:
            from src.enhancement.lightweight_enhancer import enhance_face_lightweight
            result = enhance_face_lightweight(
                result,
                target_face.bbox,
                skin_smooth=getattr(globals, 'skin_smooth', 0.5),
                sharpness=getattr(globals, 'sharpness', 0.3),
                color_enhance=True,
                contrast_boost=False  # Set True for extra quality (+2ms)
            )
        except Exception as e:
            logger.warning(f"Face enhancement failed: {e}")

    # Apply sharpening if enabled (skip if GFPGAN is on - it already sharpens)
    sharpness = getattr(globals, 'sharpness', 0.0)
    if sharpness > 0.0 and not enhance and target_face is not None and hasattr(target_face, 'bbox'):
        result = apply_sharpening(result, target_face.bbox, sharpness)

    return result.astype(np.uint8)


def apply_sharpening(frame: np.ndarray, bbox: np.ndarray, sharpness: float) -> np.ndarray:
    """Apply sharpening to the face region."""
    try:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)

        # Clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)

        if x2 <= x1 or y2 <= y1:
            return frame

        face_region = frame[y1:y2, x1:x2]
        if face_region.size == 0:
            return frame

        # Apply unsharp mask
        blurred = cv2.GaussianBlur(face_region, (0, 0), 3)
        sharpened = cv2.addWeighted(
            face_region, 1.0 + sharpness,
            blurred, -sharpness,
            0
        )
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        frame[y1:y2, x1:x2] = sharpened

    except Exception as e:
        logger.debug(f"Sharpening failed: {e}")

    return frame


def process_frame(frame: np.ndarray) -> np.ndarray:
    """
    Process a single frame - main entry point.

    Uses globals.source_face for the swap.
    ALWAYS detects fresh each frame for maximum smoothness (no caching).

    Args:
        frame: BGR image array

    Returns:
        Processed frame with face swap applied
    """
    # No source face = no swap
    if globals.source_face is None:
        return frame

    # Zero opacity = no swap
    if getattr(globals, 'opacity', 1.0) == 0:
        return frame

    processed_frame = frame.copy()

    # ALWAYS detect fresh - no caching for maximum smoothness
    if globals.many_faces:
        faces = get_many_faces(processed_frame)
        for target_face in faces:
            processed_frame = swap_face(globals.source_face, target_face, processed_frame)
    else:
        # Always use fresh detection - no caching
        target_face = get_one_face(processed_frame, fast_mode=True)
        if target_face:
            processed_frame = swap_face(globals.source_face, target_face, processed_frame)

    return processed_frame


def apply_temporal_smoothing(current_frame: np.ndarray) -> np.ndarray:
    """Apply temporal smoothing between frames."""
    global PREVIOUS_FRAME_RESULT

    enable_interpolation = getattr(globals, 'enable_interpolation', False)
    interpolation_weight = getattr(globals, 'interpolation_weight', 0.2)

    if not enable_interpolation or interpolation_weight <= 0 or interpolation_weight >= 1:
        PREVIOUS_FRAME_RESULT = current_frame.copy()
        return current_frame

    # Check if we have a valid previous frame
    if (PREVIOUS_FRAME_RESULT is not None and
        PREVIOUS_FRAME_RESULT.shape == current_frame.shape and
        PREVIOUS_FRAME_RESULT.dtype == current_frame.dtype):

        try:
            # Blend previous and current frame
            result = cv2.addWeighted(
                PREVIOUS_FRAME_RESULT, 1.0 - interpolation_weight,
                current_frame, interpolation_weight,
                0
            )
            result = np.clip(result, 0, 255).astype(np.uint8)
            PREVIOUS_FRAME_RESULT = result.copy()
            return result
        except Exception:
            pass

    # First frame or error - just store current
    PREVIOUS_FRAME_RESULT = current_frame.copy()
    return current_frame


def reset_temporal_state():
    """Reset temporal smoothing state (call when starting new video/stream)."""
    global PREVIOUS_FRAME_RESULT
    PREVIOUS_FRAME_RESULT = None
