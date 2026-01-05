"""
Image processing utilities.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union


def read_image(path: Union[str, Path]) -> Optional[np.ndarray]:
    """
    Read an image from file.

    Args:
        path: Path to image file

    Returns:
        BGR image array or None if failed
    """
    try:
        image = cv2.imread(str(path))
        if image is None:
            return None
        return image
    except Exception:
        return None


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    max_size: Optional[int] = None
) -> np.ndarray:
    """
    Resize image maintaining aspect ratio.

    Args:
        image: Input image
        width: Target width (optional)
        height: Target height (optional)
        max_size: Maximum dimension (optional)

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if max_size is not None:
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            width = int(w * scale)
            height = int(h * scale)

    if width is not None and height is None:
        scale = width / w
        height = int(h * scale)
    elif height is not None and width is None:
        scale = height / h
        width = int(w * scale)
    elif width is None and height is None:
        return image

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def convert_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def convert_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert RGB to BGR."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def create_mask(size: Tuple[int, int], feather: int = 10) -> np.ndarray:
    """
    Create a feathered mask for blending.

    Args:
        size: (width, height) of mask
        feather: Feather amount in pixels

    Returns:
        Float mask array (0-1)
    """
    w, h = size
    mask = np.ones((h, w), dtype=np.float32)

    if feather > 0:
        # Create gradient on edges
        for i in range(feather):
            alpha = i / feather
            mask[i, :] *= alpha
            mask[h - 1 - i, :] *= alpha
            mask[:, i] *= alpha
            mask[:, w - 1 - i] *= alpha

    return mask


def blend_images(
    background: np.ndarray,
    foreground: np.ndarray,
    mask: np.ndarray
) -> np.ndarray:
    """
    Blend foreground onto background using mask.

    Args:
        background: Background image
        foreground: Foreground image (same size as background)
        mask: Blend mask (0-1 float, same size)

    Returns:
        Blended image
    """
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]

    mask = mask.astype(np.float32)
    foreground = foreground.astype(np.float32)
    background = background.astype(np.float32)

    blended = foreground * mask + background * (1 - mask)
    return blended.astype(np.uint8)
