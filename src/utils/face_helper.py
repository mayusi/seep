"""
Face warping and alignment utilities.
"""
import cv2
import numpy as np
from typing import Tuple, Optional
from skimage import transform as trans

# ArcFace alignment template (5 landmarks) for 112x112
# Order: left_eye, right_eye, nose, left_mouth, right_mouth
# From InsightFace: https://github.com/deepinsight/insightface
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],  # left eye
    [73.5318, 51.5014],  # right eye
    [56.0252, 71.7366],  # nose
    [41.5493, 92.3655],  # left mouth corner
    [70.7299, 92.2041]   # right mouth corner
], dtype=np.float32)

# InsightFace template for 128x128 (used by inswapper)
# Calculated as: arcface_dst * 1.0 + [8.0, 0] (from InsightFace estimate_norm)
# For 128x128: ratio = 128/128 = 1.0, diff_x = 8.0
INSWAPPER_TEMPLATE_128 = np.array([
    [38.2946 + 8.0, 51.6963],  # left eye: 46.2946, 51.6963
    [73.5318 + 8.0, 51.5014],  # right eye: 81.5318, 51.5014
    [56.0252 + 8.0, 71.7366],  # nose: 64.0252, 71.7366
    [41.5493 + 8.0, 92.3655],  # left mouth: 49.5493, 92.3655
    [70.7299 + 8.0, 92.2041]   # right mouth: 78.7299, 92.2041
], dtype=np.float32)

# Legacy templates for backwards compatibility
ARCFACE_TEMPLATE = ARCFACE_TEMPLATE_112
ARCFACE_TEMPLATE_128 = ARCFACE_TEMPLATE_112 * (128.0 / 112.0)
FFHQ_TEMPLATE_128 = INSWAPPER_TEMPLATE_128  # Alias


def estimate_affine_matrix(
    source_landmarks: np.ndarray,
    target_landmarks: np.ndarray
) -> np.ndarray:
    """
    Estimate affine transformation matrix from source to target landmarks.
    Uses similarity transform (rotation, scale, translation) which is what
    face alignment models expect.

    Args:
        source_landmarks: Source 5-point landmarks
        target_landmarks: Target 5-point landmarks

    Returns:
        2x3 affine transformation matrix
    """
    source = source_landmarks.astype(np.float64)
    target = target_landmarks.astype(np.float64)

    # Use skimage's SimilarityTransform for robust estimation
    # This handles rotation, uniform scale, and translation
    try:
        # New API (skimage >= 0.26)
        tform = trans.SimilarityTransform.from_estimate(source, target)
    except AttributeError:
        # Fallback for older versions
        tform = trans.SimilarityTransform()
        tform.estimate(source, target)

    # Get the 2x3 affine matrix
    matrix = tform.params[:2, :]
    return matrix.astype(np.float32)


def warp_face_by_landmarks(
    image: np.ndarray,
    landmarks: np.ndarray,
    template: str = "arcface_128",
    size: Tuple[int, int] = (128, 128)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Warp face region to standard template using landmarks.

    Args:
        image: Input image (BGR)
        landmarks: 5-point face landmarks
        template: Template type ("arcface_128", "inswapper_128", "arcface_112")
        size: Output size (width, height)

    Returns:
        Tuple of (warped_face, affine_matrix)
    """
    # Select template based on type
    if template == "inswapper_128":
        target = INSWAPPER_TEMPLATE_128.copy()
    elif template == "arcface_128":
        target = ARCFACE_TEMPLATE_128.copy()
    elif template == "arcface_112":
        target = ARCFACE_TEMPLATE_112.copy()
    elif template == "ffhq_128":
        target = FFHQ_TEMPLATE_128.copy()
    else:
        target = ARCFACE_TEMPLATE_128.copy()

    # Scale template to target size if needed
    template_size = 128 if "128" in template else 112
    if size[0] != template_size or size[1] != template_size:
        scale_x = size[0] / template_size
        scale_y = size[1] / template_size
        target[:, 0] *= scale_x
        target[:, 1] *= scale_y

    # Ensure landmarks are properly shaped
    src_landmarks = landmarks.reshape(-1, 2).astype(np.float64)

    # Estimate transformation using similarity transform
    matrix = estimate_affine_matrix(src_landmarks, target)

    # Warp image
    warped = cv2.warpAffine(
        image,
        matrix,
        size,
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_LINEAR
    )

    return warped, matrix


def paste_back(
    frame: np.ndarray,
    face_crop: np.ndarray,
    affine_matrix: np.ndarray,
    mask: Optional[np.ndarray] = None,
    feather: int = 5
) -> np.ndarray:
    """
    Paste warped face back onto original frame.

    Args:
        frame: Original frame
        face_crop: Warped/processed face crop
        affine_matrix: Affine matrix used for warping
        mask: Optional custom mask
        feather: Feather amount for blending

    Returns:
        Frame with face pasted back
    """
    h, w = frame.shape[:2]
    crop_h, crop_w = face_crop.shape[:2]

    # Invert affine matrix
    inv_matrix = cv2.invertAffineTransform(affine_matrix)

    # Create mask if not provided
    if mask is None:
        mask = np.ones((crop_h, crop_w), dtype=np.float32)

        # Feather the edges
        if feather > 0:
            kernel_size = feather * 2 + 1
            mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

    # Warp face and mask back to original space
    warped_face = cv2.warpAffine(
        face_crop,
        inv_matrix,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE  # Use edge pixels, not black
    )

    warped_mask = cv2.warpAffine(
        mask,
        inv_matrix,
        (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0  # Mask uses 0 outside face region
    )

    # Expand mask to 3 channels
    if warped_mask.ndim == 2:
        warped_mask = warped_mask[:, :, np.newaxis]

    # Blend
    warped_mask = warped_mask.astype(np.float32)
    frame_float = frame.astype(np.float32)
    face_float = warped_face.astype(np.float32)

    result = face_float * warped_mask + frame_float * (1 - warped_mask)

    return result.astype(np.uint8)


def create_face_mask(
    size: Tuple[int, int],
    landmarks: Optional[np.ndarray] = None,
    feather: int = 10,
    mask_type: str = "box"
) -> np.ndarray:
    """
    Create a mask for the face region.

    Args:
        size: (width, height) of mask
        landmarks: Optional landmarks for region-based mask
        feather: Feather amount
        mask_type: "box", "ellipse", or "convex"

    Returns:
        Float mask (0-1)
    """
    w, h = size
    mask = np.zeros((h, w), dtype=np.float32)

    if mask_type == "ellipse":
        # Elliptical mask - better for faces
        center = (w // 2, h // 2)
        axes = (w // 2 - feather, h // 2 - feather)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

        # Apply Gaussian blur for feathering
        if feather > 0:
            kernel_size = feather * 4 + 1
            if kernel_size % 2 == 0:
                kernel_size += 1
            mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

    elif mask_type == "box":
        # Simple box mask with feathered edges
        margin = feather
        mask[margin:h-margin, margin:w-margin] = 1.0

        # Apply Gaussian blur for feathering
        if feather > 0:
            kernel_size = feather * 4 + 1
            if kernel_size % 2 == 0:
                kernel_size += 1
            mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

    elif mask_type == "convex" and landmarks is not None:
        # Convex hull from landmarks
        hull = cv2.convexHull(landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)

        if feather > 0:
            kernel_size = feather * 2 + 1
            if kernel_size % 2 == 0:
                kernel_size += 1
            mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

    return mask


def get_face_bbox(landmarks: np.ndarray, padding: float = 0.2) -> Tuple[int, int, int, int]:
    """
    Get bounding box from landmarks with padding.

    Args:
        landmarks: Face landmarks
        padding: Padding ratio

    Returns:
        Tuple of (x1, y1, x2, y2)
    """
    x_min, y_min = landmarks.min(axis=0)
    x_max, y_max = landmarks.max(axis=0)

    w = x_max - x_min
    h = y_max - y_min

    # Add padding
    x1 = int(x_min - w * padding)
    y1 = int(y_min - h * padding)
    x2 = int(x_max + w * padding)
    y2 = int(y_max + h * padding)

    return x1, y1, x2, y2
