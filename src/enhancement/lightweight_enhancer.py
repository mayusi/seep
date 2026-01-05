"""
Lightweight face enhancement - runs every frame at 5-8ms.
Replaces GFPGAN for real-time performance on lower-end PCs.

Uses OpenCV-only operations:
- Bilateral Filter: Skin smoothing while preserving edges
- Unsharp Mask: Detail enhancement
- CLAHE: Local contrast (optional)
- Saturation boost: Color enhancement
"""

import cv2
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Pre-computed CLAHE instance for reuse
_CLAHE = None


def get_clahe():
    """Get or create reusable CLAHE instance."""
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return _CLAHE


def enhance_face_lightweight(
    frame: np.ndarray,
    bbox: np.ndarray,
    skin_smooth: float = 0.5,       # 0-1, bilateral filter strength
    sharpness: float = 0.3,         # 0-1, unsharp mask amount
    color_enhance: bool = True,     # Saturation boost
    contrast_boost: bool = False    # CLAHE (adds 1-2ms)
) -> np.ndarray:
    """
    Fast face enhancement that runs every frame.

    Total time: 5-8ms (vs GFPGAN's 100ms)

    Args:
        frame: BGR image array
        bbox: Face bounding box [x1, y1, x2, y2]
        skin_smooth: Bilateral filter strength (0=off, 1=max)
        sharpness: Unsharp mask amount (0=off, 1=strong)
        color_enhance: Enable subtle saturation boost
        contrast_boost: Enable CLAHE (adds 1-2ms)

    Returns:
        Frame with enhanced face region
    """
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)

        # Add padding around face
        padding = 0.15
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * padding)
        pad_y = int(bh * padding)

        ex1 = max(0, x1 - pad_x)
        ey1 = max(0, y1 - pad_y)
        ex2 = min(w, x2 + pad_x)
        ey2 = min(h, y2 + pad_y)

        if ex2 <= ex1 or ey2 <= ey1:
            return frame

        face_region = frame[ey1:ey2, ex1:ex2].copy()
        region_h, region_w = face_region.shape[:2]

        # Skip tiny regions
        if region_h < 20 or region_w < 20:
            return frame

        # 1. Bilateral Filter - smooths skin while preserving edges (2-3ms)
        if skin_smooth > 0:
            # Diameter and sigma scale with strength
            d = 5 + int(skin_smooth * 4)  # 5-9 diameter
            sigma = 50 + int(skin_smooth * 50)  # 50-100
            smoothed = cv2.bilateralFilter(face_region, d, sigma, sigma)
            # Blend original with smoothed based on strength
            face_region = cv2.addWeighted(
                face_region, 1 - skin_smooth,
                smoothed, skin_smooth,
                0
            )

        # 2. Unsharp Mask - enhance details (1-2ms)
        if sharpness > 0:
            blurred = cv2.GaussianBlur(face_region, (0, 0), 2.0)
            sharpened = cv2.addWeighted(
                face_region, 1 + sharpness,
                blurred, -sharpness,
                0
            )
            face_region = np.clip(sharpened, 0, 255).astype(np.uint8)

        # 3. CLAHE - local contrast enhancement (1-2ms, optional)
        if contrast_boost:
            lab = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = get_clahe()
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            face_region = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # 4. Color enhancement - subtle saturation boost (1ms)
        if color_enhance:
            hsv = cv2.cvtColor(face_region, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.1, 0, 255)  # 10% saturation
            face_region = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Create soft blend mask for edges (fast - no blur needed)
        mask = np.ones((region_h, region_w), dtype=np.float32)
        margin = min(8, min(region_h, region_w) // 8)
        if margin > 0:
            # Feather edges with linear gradient
            for i in range(margin):
                alpha = i / margin
                mask[i, :] *= alpha
                mask[-(i+1), :] *= alpha
                mask[:, i] *= alpha
                mask[:, -(i+1)] *= alpha
        mask = mask[:, :, np.newaxis]

        # Blend enhanced region back
        result = frame.copy()
        original = frame[ey1:ey2, ex1:ex2]
        blended = (mask * face_region.astype(np.float32) +
                   (1 - mask) * original.astype(np.float32))
        result[ey1:ey2, ex1:ex2] = np.clip(blended, 0, 255).astype(np.uint8)

        return result

    except Exception as e:
        logger.debug(f"Lightweight enhancement failed: {e}")
        return frame


def enhance_face_minimal(
    frame: np.ndarray,
    bbox: np.ndarray,
    sharpness: float = 0.3
) -> np.ndarray:
    """
    Ultra-minimal enhancement - just sharpening.

    Time: 1-2ms

    For maximum FPS when you just want slight detail improvement.
    """
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)

        # Small padding
        padding = 0.1
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * padding)
        pad_y = int(bh * padding)

        ex1 = max(0, x1 - pad_x)
        ey1 = max(0, y1 - pad_y)
        ex2 = min(w, x2 + pad_x)
        ey2 = min(h, y2 + pad_y)

        if ex2 <= ex1 or ey2 <= ey1:
            return frame

        face_region = frame[ey1:ey2, ex1:ex2]

        if sharpness > 0:
            # Fast unsharp mask
            blurred = cv2.GaussianBlur(face_region, (0, 0), 2.0)
            sharpened = cv2.addWeighted(
                face_region, 1 + sharpness,
                blurred, -sharpness,
                0
            )
            result = frame.copy()
            result[ey1:ey2, ex1:ex2] = np.clip(sharpened, 0, 255).astype(np.uint8)
            return result

        return frame

    except Exception:
        return frame
