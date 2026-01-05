"""
Face swap processor - Deep-Live-Cam exact implementation.

This uses insightface's model_zoo.get_model() with paste_back=True
which handles all the complexity automatically.
"""
import cv2
import numpy as np
import threading
from pathlib import Path
from typing import Any, Optional, List
import logging

import insightface

logger = logging.getLogger(__name__)

# Thread lock for thread-safe model access
THREAD_LOCK = threading.Lock()

# Global swapper instance
FACE_SWAPPER: Optional[Any] = None


def get_face_swapper(
    model_path: str,
    providers: Optional[List[str]] = None
) -> Any:
    """
    Get or initialize the face swapper model.

    Uses insightface's model_zoo exactly like Deep-Live-Cam.
    """
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            if providers is None:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

            logger.info(f"Loading face swapper model from {model_path}...")
            FACE_SWAPPER = insightface.model_zoo.get_model(
                model_path,
                providers=providers
            )
            logger.info("Face swapper model loaded successfully")

    return FACE_SWAPPER


def swap_face(
    source_face: Any,
    target_face: Any,
    frame: np.ndarray,
    model_path: str,
    providers: Optional[List[str]] = None
) -> np.ndarray:
    """
    Swap face in frame - Deep-Live-Cam exact implementation.

    Args:
        source_face: Source face object (from FaceAnalysis)
        target_face: Target face object (from FaceAnalysis)
        frame: Input BGR frame
        model_path: Path to inswapper model
        providers: ONNX execution providers

    Returns:
        Frame with face swapped
    """
    face_swapper = get_face_swapper(model_path, providers)
    original_frame = frame.copy()

    try:
        # THE KEY: Use insightface's built-in swap with paste_back=True
        # This handles ALL the alignment, inference, and blending automatically
        swapped_frame_raw = face_swapper.get(
            frame,
            target_face,
            source_face,
            paste_back=True
        )

        # Ensure output is valid numpy array (ORT 1.17 compatibility)
        if not isinstance(swapped_frame_raw, np.ndarray):
            logger.warning("Swapper returned non-array output")
            return original_frame

        # Clip values to valid range and convert to uint8
        swapped_frame = np.clip(swapped_frame_raw, 0, 255).astype(np.uint8)

        return swapped_frame

    except Exception as e:
        logger.error(f"Face swap failed: {e}")
        return original_frame


def swap_face_enhanced(
    source_face: Any,
    target_face: Any,
    frame: np.ndarray,
    model_path: str,
    providers: Optional[List[str]] = None,
    # DLC post-processing options
    sharpness: float = 0.0,
    opacity: float = 1.0,
    mouth_mask: bool = False,
    mouth_mask_blur: int = 30,
    color_correction: bool = True
) -> np.ndarray:
    """
    Swap face with Deep-Live-Cam enhancements.

    Args:
        source_face: Source face object
        target_face: Target face object
        frame: Input BGR frame
        model_path: Path to inswapper model
        providers: ONNX execution providers
        sharpness: Sharpness amount (0.0-1.0)
        opacity: Swap opacity (0.0-1.0)
        mouth_mask: Preserve original mouth
        mouth_mask_blur: Mouth mask feather amount
        color_correction: Apply color correction

    Returns:
        Enhanced swapped frame
    """
    original_frame = frame.copy()

    # Do the basic swap
    swapped_frame = swap_face(
        source_face, target_face, frame,
        model_path, providers
    )

    if swapped_frame is original_frame:
        return original_frame

    # Apply DLC post-processing

    # 1. Color correction (LAB space)
    if color_correction:
        swapped_frame = apply_color_transfer(swapped_frame, original_frame, target_face)

    # 2. Mouth mask preservation
    if mouth_mask and hasattr(target_face, 'landmark_2d_106'):
        face_mask = create_face_mask(target_face, frame)
        mouth_mask_img, mouth_cutout, mouth_box, lower_lip_polygon = create_lower_mouth_mask(
            target_face, original_frame
        )

        if mouth_cutout is not None and mouth_box != (0, 0, 0, 0):
            swapped_frame = apply_mouth_area(
                swapped_frame, mouth_cutout, mouth_box,
                face_mask, lower_lip_polygon, mouth_mask_blur
            )

    # 3. Sharpening
    if sharpness > 0:
        swapped_frame = apply_sharpening(swapped_frame, target_face, sharpness)

    # 4. Opacity blending with original
    if opacity < 1.0:
        swapped_frame = cv2.addWeighted(
            original_frame, 1.0 - opacity,
            swapped_frame, opacity,
            0
        )

    return swapped_frame


def apply_sharpening(
    frame: np.ndarray,
    face: Any,
    sharpness: float
) -> np.ndarray:
    """Apply sharpening to face region only."""
    if sharpness <= 0 or not hasattr(face, 'bbox'):
        return frame

    result = frame.copy()
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return frame

    face_region = result[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(face_region, (0, 0), 3)
    sharpened = cv2.addWeighted(
        face_region, 1.0 + sharpness,
        blurred, -sharpness,
        0
    )
    result[y1:y2, x1:x2] = np.clip(sharpened, 0, 255).astype(np.uint8)

    return result


def create_face_mask(face: Any, frame: np.ndarray) -> np.ndarray:
    """Create face mask from landmarks."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    if not hasattr(face, 'landmark_2d_106'):
        return mask

    landmarks = face.landmark_2d_106.astype(np.int32)

    # Face outline is landmarks 0-32
    face_outline = landmarks[0:33]
    hull = cv2.convexHull(face_outline)
    cv2.fillConvexPoly(mask, hull, 255)

    # Feather edges
    mask = cv2.GaussianBlur(mask, (31, 31), 0)

    return mask


def create_lower_mouth_mask(face: Any, frame: np.ndarray):
    """
    Create lower mouth mask for mouth preservation.

    Returns: (mouth_mask, mouth_cutout, mouth_box, lower_lip_polygon)
    """
    if not hasattr(face, 'landmark_2d_106'):
        return None, None, (0, 0, 0, 0), None

    try:
        landmarks = face.landmark_2d_106.astype(np.int32)

        # Lower lip indices: 65, 66, 62, 70, 69, and chin area 18-24
        lower_lip_indices = [65, 66, 62, 70, 69]
        chin_indices = list(range(18, 25))

        lower_lip_pts = landmarks[lower_lip_indices]
        chin_pts = landmarks[chin_indices]

        # Combine to form polygon
        mouth_polygon = np.vstack([lower_lip_pts, chin_pts[::-1]])

        # Get bounding box
        min_x = max(0, np.min(mouth_polygon[:, 0]) - 10)
        max_x = min(frame.shape[1], np.max(mouth_polygon[:, 0]) + 10)
        min_y = max(0, np.min(mouth_polygon[:, 1]) - 10)
        max_y = min(frame.shape[0], np.max(mouth_polygon[:, 1]) + 10)

        mouth_box = (min_x, min_y, max_x, max_y)

        # Extract mouth cutout from original frame
        mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()

        # Create mouth mask
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [mouth_polygon], 255)

        return mask, mouth_cutout, mouth_box, mouth_polygon

    except Exception as e:
        logger.warning(f"Failed to create mouth mask: {e}")
        return None, None, (0, 0, 0, 0), None


def apply_mouth_area(
    frame: np.ndarray,
    mouth_cutout: np.ndarray,
    mouth_box: tuple,
    face_mask: np.ndarray,
    mouth_polygon: np.ndarray,
    feather_amount: int = 30
) -> np.ndarray:
    """Apply mouth preservation - blend original mouth back."""
    min_x, min_y, max_x, max_y = mouth_box
    box_width = max_x - min_x
    box_height = max_y - min_y

    if box_width <= 0 or box_height <= 0:
        return frame

    result = frame.copy()

    # Resize mouth cutout if needed
    if mouth_cutout.shape[:2] != (box_height, box_width):
        mouth_cutout = cv2.resize(mouth_cutout, (box_width, box_height))

    # Get ROI from swapped frame
    roi = result[min_y:max_y, min_x:max_x]

    # Color correct mouth to match swapped face
    color_corrected_mouth = apply_color_transfer_simple(mouth_cutout, roi)

    # Create feathered polygon mask
    polygon_mask = np.zeros((box_height, box_width), dtype=np.float32)
    adjusted_polygon = mouth_polygon - [min_x, min_y]
    cv2.fillPoly(polygon_mask, [adjusted_polygon.astype(np.int32)], 1.0)

    # Feather the mask
    kernel_size = 2 * feather_amount + 1
    polygon_mask = cv2.GaussianBlur(polygon_mask, (kernel_size, kernel_size), 0)

    # Get face mask ROI
    face_mask_roi = face_mask[min_y:max_y, min_x:max_x].astype(np.float32) / 255.0

    # Combine masks
    combined_mask = np.minimum(polygon_mask, face_mask_roi)
    combined_mask = np.stack([combined_mask] * 3, axis=-1)

    # Blend: original mouth * mask + swapped * (1 - mask)
    blended = (
        color_corrected_mouth.astype(np.float32) * combined_mask +
        roi.astype(np.float32) * (1.0 - combined_mask)
    ).astype(np.uint8)

    result[min_y:max_y, min_x:max_x] = blended

    return result


def apply_color_transfer(
    swapped: np.ndarray,
    original: np.ndarray,
    face: Any
) -> np.ndarray:
    """Apply LAB color transfer to match lighting."""
    if not hasattr(face, 'bbox'):
        return swapped

    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(swapped.shape[1], x2), min(swapped.shape[0], y2)

    if x2 - x1 < 10 or y2 - y1 < 10:
        return swapped

    # Get face regions
    swapped_face = swapped[y1:y2, x1:x2]
    original_face = original[y1:y2, x1:x2]

    # Color transfer in LAB space
    corrected_face = apply_color_transfer_simple(swapped_face, original_face)

    result = swapped.copy()
    result[y1:y2, x1:x2] = corrected_face

    return result


def apply_color_transfer_simple(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Apply simple LAB color transfer from source to target statistics.

    Deep-Live-Cam style color correction.
    """
    try:
        # Convert to LAB
        source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Calculate mean and std
        source_mean, source_std = cv2.meanStdDev(source_lab)
        target_mean, target_std = cv2.meanStdDev(target_lab)

        source_mean = source_mean.flatten()
        source_std = source_std.flatten()
        target_mean = target_mean.flatten()
        target_std = target_std.flatten()

        # Avoid division by zero
        source_std = np.maximum(source_std, 1e-6)

        # Apply color transfer formula
        for i in range(3):
            source_lab[:, :, i] = (
                (source_lab[:, :, i] - source_mean[i]) *
                (target_std[i] / source_std[i]) +
                target_mean[i]
            )

        # Clip and convert back
        source_lab = np.clip(source_lab, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(source_lab, cv2.COLOR_LAB2BGR)

        return result

    except Exception:
        return source


def clear_face_swapper():
    """Clear the face swapper to free memory."""
    global FACE_SWAPPER
    with THREAD_LOCK:
        FACE_SWAPPER = None
        logger.info("Face swapper cleared")


# ============================================================================
# Temporal smoothing for video
# ============================================================================

_previous_frame: Optional[np.ndarray] = None


def apply_temporal_smoothing(
    current_frame: np.ndarray,
    weight: float = 0.8
) -> np.ndarray:
    """
    Apply temporal smoothing between frames to reduce flicker.

    Args:
        current_frame: Current processed frame
        weight: Current frame weight (1.0 = no smoothing)

    Returns:
        Smoothed frame
    """
    global _previous_frame

    if weight >= 1.0 or _previous_frame is None:
        _previous_frame = current_frame.copy()
        return current_frame

    if current_frame.shape != _previous_frame.shape:
        _previous_frame = current_frame.copy()
        return current_frame

    result = cv2.addWeighted(
        current_frame, weight,
        _previous_frame, 1.0 - weight,
        0
    )

    _previous_frame = result.copy()
    return result


def reset_temporal_smoothing():
    """Reset temporal smoothing state."""
    global _previous_frame
    _previous_frame = None
