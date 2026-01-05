"""
Advanced face blending with Poisson blending and color matching.

Provides seamless integration of swapped faces into target frames.
"""
import cv2
import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class FaceBlender:
    """
    Advanced face blending for seamless face swap integration.

    Features:
    - Poisson seamless cloning (gradient-domain blending)
    - Color histogram matching in LAB space
    - Soft edge feathering
    - Lighting adaptation
    """

    def __init__(
        self,
        blend_method: str = "laplacian",  # "laplacian", "poisson", "alpha", "mixed"
        color_correction: bool = True,
        feather_amount: int = 11,
        color_strength: float = 1.0,
        laplacian_levels: Optional[int] = None  # None = use globals setting
    ):
        """
        Initialize blender.

        Args:
            blend_method: Blending method to use
            color_correction: Enable color histogram matching
            feather_amount: Edge feathering kernel size (must be odd)
            color_strength: Color correction strength (0-1)
            laplacian_levels: Pyramid levels (2=fast, 3=balanced, 4=quality)
        """
        self.blend_method = blend_method
        self.color_correction = color_correction
        self.feather_amount = feather_amount if feather_amount % 2 == 1 else feather_amount + 1
        self.color_strength = color_strength
        self._laplacian_levels = laplacian_levels

    def blend(
        self,
        target_frame: np.ndarray,
        swapped_face: np.ndarray,
        face_mask: np.ndarray,
        face_center: Optional[Tuple[int, int]] = None,
        occlusion_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Blend swapped face into target frame.

        Args:
            target_frame: Original BGR frame
            swapped_face: Swapped face region (same size as mask area)
            face_mask: Binary or soft mask for face region
            face_center: Center point for Poisson blending
            occlusion_mask: Areas to preserve from target (optional)

        Returns:
            Blended result frame
        """
        try:
            # Ensure mask is proper format
            if face_mask.dtype != np.uint8:
                face_mask = (face_mask * 255).astype(np.uint8)

            # Apply occlusion mask if provided
            if occlusion_mask is not None:
                face_mask = self._apply_occlusion(face_mask, occlusion_mask)

            # Color correct the swapped face to match target
            if self.color_correction:
                swapped_face = self._color_correct(
                    swapped_face, target_frame, face_mask
                )

            # Apply feathering to mask
            feathered_mask = self._feather_mask(face_mask)

            # Blend based on method
            if self.blend_method == "laplacian":
                result = self._laplacian_pyramid_blend(
                    target_frame, swapped_face, feathered_mask
                )
            elif self.blend_method == "poisson":
                result = self._poisson_blend(
                    target_frame, swapped_face, feathered_mask, face_center
                )
            elif self.blend_method == "mixed":
                result = self._mixed_blend(
                    target_frame, swapped_face, feathered_mask, face_center
                )
            else:
                result = self._alpha_blend(
                    target_frame, swapped_face, feathered_mask
                )

            return result

        except Exception as e:
            logger.error(f"Blending failed: {e}", exc_info=True)
            # Fallback to simple alpha blend
            return self._alpha_blend(target_frame, swapped_face, face_mask)

    def _laplacian_pyramid_blend(
        self,
        target: np.ndarray,
        source: np.ndarray,
        mask: np.ndarray,
        levels: Optional[int] = None
    ) -> np.ndarray:
        """
        Fast Laplacian pyramid blending (10-20ms vs 200-500ms Poisson).

        Multi-scale blending that produces smooth, seamless results.
        Levels: 2=fast (~5ms), 3=balanced (~10ms), 4=quality (~15ms)
        """
        try:
            # Get levels from parameter, instance, or globals
            if levels is None:
                if self._laplacian_levels is not None:
                    levels = self._laplacian_levels
                else:
                    from src import globals
                    levels = getattr(globals, 'laplacian_levels', 3)

            # Clamp to reasonable range
            levels = max(2, min(5, levels))
            # Normalize mask to float
            if mask.dtype == np.uint8:
                mask_float = mask.astype(np.float32) / 255.0
            else:
                mask_float = mask.astype(np.float32)

            # Ensure mask is 3-channel
            if mask_float.ndim == 2:
                mask_float = np.stack([mask_float] * 3, axis=-1)

            # Ensure source matches target size
            if source.shape[:2] != target.shape[:2]:
                source = cv2.resize(source, (target.shape[1], target.shape[0]))
            if mask_float.shape[:2] != target.shape[:2]:
                mask_float = cv2.resize(mask_float, (target.shape[1], target.shape[0]))

            # Convert to float32
            target_f = target.astype(np.float32)
            source_f = source.astype(np.float32)

            # Build Gaussian pyramids
            G_target = [target_f]
            G_source = [source_f]
            G_mask = [mask_float]

            for i in range(levels):
                G_target.append(cv2.pyrDown(G_target[i]))
                G_source.append(cv2.pyrDown(G_source[i]))
                G_mask.append(cv2.pyrDown(G_mask[i]))

            # Build Laplacian pyramids
            L_target = [G_target[levels]]  # Smallest level is just Gaussian
            L_source = [G_source[levels]]

            for i in range(levels, 0, -1):
                size = (G_target[i - 1].shape[1], G_target[i - 1].shape[0])
                L_target.append(G_target[i - 1] - cv2.pyrUp(G_target[i], dstsize=size))
                L_source.append(G_source[i - 1] - cv2.pyrUp(G_source[i], dstsize=size))

            # Blend at each level
            L_blend = []
            for i in range(levels + 1):
                m = G_mask[levels - i] if i < len(G_mask) else G_mask[-1]
                # Resize mask if needed
                if m.shape[:2] != L_target[i].shape[:2]:
                    m = cv2.resize(m, (L_target[i].shape[1], L_target[i].shape[0]))
                # Ensure 3 channels
                if m.ndim == 2:
                    m = np.stack([m] * 3, axis=-1)
                L_blend.append(m * L_source[i] + (1 - m) * L_target[i])

            # Reconstruct from blended pyramid
            result = L_blend[0]
            for i in range(1, levels + 1):
                size = (L_blend[i].shape[1], L_blend[i].shape[0])
                result = cv2.pyrUp(result, dstsize=size) + L_blend[i]

            return np.clip(result, 0, 255).astype(np.uint8)

        except Exception as e:
            logger.warning(f"Laplacian blend failed: {e}, falling back to alpha")
            return self._alpha_blend(target, source, mask)

    def _poisson_blend(
        self,
        target: np.ndarray,
        source: np.ndarray,
        mask: np.ndarray,
        center: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Poisson seamless cloning for gradient-domain blending.

        Creates seamless edges by solving Poisson equation.
        WARNING: Slow (200-500ms) and fails 50% of time. Use laplacian instead.
        """
        # Ensure mask is binary for seamlessClone
        binary_mask = (mask > 127).astype(np.uint8) * 255

        # Find center if not provided
        if center is None:
            center = self._find_mask_center(binary_mask)

        # Ensure source and mask have same size
        if source.shape[:2] != mask.shape[:2]:
            source = cv2.resize(source, (mask.shape[1], mask.shape[0]))

        try:
            # OpenCV seamless clone
            result = cv2.seamlessClone(
                source,
                target,
                binary_mask,
                center,
                cv2.NORMAL_CLONE
            )
            return result
        except cv2.error as e:
            logger.warning(f"Poisson blend failed, using alpha: {e}")
            return self._alpha_blend(target, source, mask)

    def _mixed_blend(
        self,
        target: np.ndarray,
        source: np.ndarray,
        mask: np.ndarray,
        center: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Mixed clone - preserves target gradients in flat regions.

        Better for preserving skin texture.
        """
        binary_mask = (mask > 127).astype(np.uint8) * 255

        if center is None:
            center = self._find_mask_center(binary_mask)

        if source.shape[:2] != mask.shape[:2]:
            source = cv2.resize(source, (mask.shape[1], mask.shape[0]))

        try:
            result = cv2.seamlessClone(
                source,
                target,
                binary_mask,
                center,
                cv2.MIXED_CLONE
            )
            return result
        except cv2.error as e:
            logger.warning(f"Mixed blend failed, using alpha: {e}")
            return self._alpha_blend(target, source, mask)

    def _alpha_blend(
        self,
        target: np.ndarray,
        source: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Alpha blending with soft mask.

        Simple but fast blending method.
        """
        # Normalize mask to 0-1
        if mask.dtype == np.uint8:
            alpha = mask.astype(np.float32) / 255.0
        else:
            alpha = mask.astype(np.float32)

        # Ensure alpha is 3-channel
        if alpha.ndim == 2:
            alpha = np.stack([alpha] * 3, axis=-1)

        # Ensure source matches mask size
        if source.shape[:2] != mask.shape[:2]:
            source = cv2.resize(source, (mask.shape[1], mask.shape[0]))

        # Blend
        result = (
            alpha * source.astype(np.float32) +
            (1 - alpha) * target.astype(np.float32)
        ).astype(np.uint8)

        return result

    def _color_correct(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Match source face colors to target using LAB histogram matching.
        """
        try:
            # Convert to LAB
            source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

            # Get mask region
            if mask.dtype == np.uint8:
                mask_norm = mask.astype(np.float32) / 255.0
            else:
                mask_norm = mask.astype(np.float32)

            if mask_norm.ndim == 3:
                mask_norm = mask_norm[:, :, 0]

            # Resize mask if needed
            if mask_norm.shape[:2] != source.shape[:2]:
                mask_norm = cv2.resize(mask_norm, (source.shape[1], source.shape[0]))

            # Get masked pixels (unified threshold with face_swapper.py)
            mask_bool = mask_norm > 0.3

            # Calculate statistics for each channel
            for i in range(3):
                # Source stats (from swapped face)
                src_pixels = source_lab[:, :, i][mask_bool]
                if len(src_pixels) == 0:
                    continue

                src_mean = np.mean(src_pixels)
                src_std = np.std(src_pixels) + 1e-6

                # Target stats (from original face region)
                # Use same mask on target
                tgt_h, tgt_w = target.shape[:2]
                src_h, src_w = source.shape[:2]

                # If sizes differ, we need to find corresponding region
                # For now, use the mask center region of target
                if (src_h, src_w) != (tgt_h, tgt_w):
                    # Find mask bounding box
                    y_indices, x_indices = np.where(mask_bool)
                    if len(y_indices) == 0:
                        continue
                    y1, y2 = y_indices.min(), y_indices.max()
                    x1, x2 = x_indices.min(), x_indices.max()

                    # Scale to target
                    scale_y = tgt_h / src_h
                    scale_x = tgt_w / src_w
                    ty1 = int(y1 * scale_y)
                    ty2 = int(y2 * scale_y)
                    tx1 = int(x1 * scale_x)
                    tx2 = int(x2 * scale_x)

                    tgt_region = target_lab[ty1:ty2, tx1:tx2, i]
                    tgt_mean = np.mean(tgt_region)
                    tgt_std = np.std(tgt_region) + 1e-6
                else:
                    tgt_pixels = target_lab[:, :, i][mask_bool]
                    tgt_mean = np.mean(tgt_pixels)
                    tgt_std = np.std(tgt_pixels) + 1e-6

                # Transfer color (only within masked region)
                # Normalize, then denormalize with target stats
                source_lab[:, :, i] = (
                    (source_lab[:, :, i] - src_mean) * (tgt_std / src_std) + tgt_mean
                )

            # Clip values
            source_lab[:, :, 0] = np.clip(source_lab[:, :, 0], 0, 255)  # L
            source_lab[:, :, 1] = np.clip(source_lab[:, :, 1], 0, 255)  # A
            source_lab[:, :, 2] = np.clip(source_lab[:, :, 2], 0, 255)  # B

            # Convert back to BGR
            corrected = cv2.cvtColor(source_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

            # Blend with original based on strength
            if self.color_strength < 1.0:
                corrected = cv2.addWeighted(
                    corrected, self.color_strength,
                    source, 1.0 - self.color_strength,
                    0
                )

            return corrected

        except Exception as e:
            logger.warning(f"Color correction failed: {e}")
            return source

    def _feather_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply adaptive multi-scale feathering for seamless edge blending.

        Uses gradient-aware processing to create smooth transitions that
        eliminate the visible "box" artifact around swapped faces.
        """
        if self.feather_amount <= 1:
            return mask

        # Calculate adaptive kernel size based on mask area
        mask_area = np.sum(mask > 127) if mask.dtype == np.uint8 else np.sum(mask > 0.5)
        mask_size = int(np.sqrt(mask_area)) if mask_area > 0 else 50

        # Adaptive erosion - smaller faces need less erosion
        erode_k = max(3, min(mask_size // 25, 7))
        erode_k = erode_k if erode_k % 2 == 1 else erode_k + 1
        kernel = np.ones((erode_k, erode_k), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)

        # Multi-scale Gaussian blur for gradient feathering
        # First pass: outer edge smoothing
        outer_k = self.feather_amount
        outer_k = outer_k if outer_k % 2 == 1 else outer_k + 1
        feathered = cv2.GaussianBlur(eroded, (outer_k, outer_k), 0)

        # Second pass: inner softening for seamless blend
        inner_k = max(3, self.feather_amount // 2)
        inner_k = inner_k if inner_k % 2 == 1 else inner_k + 1
        feathered = cv2.GaussianBlur(feathered, (inner_k, inner_k), 0)

        # Apply gradient-aware edge refinement using Sobel
        # This creates softer transitions at high-gradient boundaries
        if mask.dtype == np.uint8:
            grad_x = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3)
            gradient = np.sqrt(grad_x**2 + grad_y**2)
            gradient = gradient / (gradient.max() + 1e-6)

            # Extra blur at high-gradient (edge) regions
            edge_blur = cv2.GaussianBlur(feathered, (5, 5), 0)
            gradient_8u = (gradient * 255).astype(np.uint8)
            gradient_3d = np.stack([gradient_8u] * 1, axis=-1).squeeze() if gradient_8u.ndim == 2 else gradient_8u

            # Blend: use more blur at edges
            feathered = (
                gradient_3d.astype(np.float32) / 255 * edge_blur.astype(np.float32) +
                (1 - gradient_3d.astype(np.float32) / 255) * feathered.astype(np.float32)
            ).astype(np.uint8)

        return feathered

    def _apply_occlusion(
        self,
        face_mask: np.ndarray,
        occlusion_mask: np.ndarray
    ) -> np.ndarray:
        """
        Remove occluded areas from face mask.

        Preserves glasses, hands, hair from target.
        """
        # Resize occlusion mask if needed
        if occlusion_mask.shape[:2] != face_mask.shape[:2]:
            occlusion_mask = cv2.resize(
                occlusion_mask,
                (face_mask.shape[1], face_mask.shape[0])
            )

        # Invert occlusion (1 where NOT occluded)
        if occlusion_mask.max() > 1:
            occlusion_mask = occlusion_mask.astype(np.float32) / 255.0

        non_occluded = 1.0 - occlusion_mask

        # Apply to face mask
        if face_mask.dtype == np.uint8:
            face_float = face_mask.astype(np.float32) / 255.0
        else:
            face_float = face_mask.astype(np.float32)

        result = face_float * non_occluded
        return (result * 255).astype(np.uint8)

    def _find_mask_center(self, mask: np.ndarray) -> Tuple[int, int]:
        """Find center point of mask for Poisson blending."""
        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            # Fallback to image center
            return (mask.shape[1] // 2, mask.shape[0] // 2)

        # Get largest contour
        largest = max(contours, key=cv2.contourArea)

        # Get moments for center
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return (mask.shape[1] // 2, mask.shape[0] // 2)

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy)


class RegionBlender:
    """
    Blend face region back into full frame with proper positioning.
    """

    def __init__(self, blender: Optional[FaceBlender] = None):
        """
        Initialize region blender.

        Args:
            blender: FaceBlender instance (creates default if None)
        """
        self.blender = blender or FaceBlender()

    def blend_face_region(
        self,
        frame: np.ndarray,
        face_region: np.ndarray,
        region_mask: np.ndarray,
        transform_matrix: np.ndarray,
        occlusion_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Blend aligned face region back into frame.

        Args:
            frame: Original BGR frame
            face_region: Processed face (aligned space, e.g. 512x512)
            region_mask: Mask in aligned space
            transform_matrix: Affine transform used for alignment
            occlusion_mask: Occlusion mask in aligned space

        Returns:
            Frame with blended face
        """
        h, w = frame.shape[:2]

        # Inverse transform
        IM = cv2.invertAffineTransform(transform_matrix)

        # Warp face and mask back to frame space
        face_warped = cv2.warpAffine(
            face_region, IM, (w, h),
            borderMode=cv2.BORDER_REPLICATE  # Use edge pixels, not black
        )
        mask_warped = cv2.warpAffine(
            region_mask, IM, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0  # Mask uses 0 outside face region
        )

        # Warp occlusion mask if provided
        occlusion_warped = None
        if occlusion_mask is not None:
            occlusion_warped = cv2.warpAffine(
                occlusion_mask, IM, (w, h),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0  # Occlusion mask uses 0 outside
            )

        # Find center for Poisson blending
        center = self.blender._find_mask_center(
            (mask_warped > 127).astype(np.uint8) * 255
        )

        # Blend
        result = self.blender.blend(
            frame,
            face_warped,
            mask_warped,
            face_center=center,
            occlusion_mask=occlusion_warped
        )

        return result


def histogram_match(
    source: np.ndarray,
    reference: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Match histogram of source to reference image.

    Standalone function for simple histogram matching.
    """
    # Convert to LAB
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB)

    # Match each channel
    matched = np.zeros_like(source_lab)
    for i in range(3):
        matched[:, :, i] = _match_channel(
            source_lab[:, :, i],
            ref_lab[:, :, i]
        )

    # Convert back
    return cv2.cvtColor(matched, cv2.COLOR_LAB2BGR)


def _match_channel(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match histogram of single channel."""
    # Get histograms
    src_hist, bins = np.histogram(source.flatten(), 256, [0, 256])
    ref_hist, _ = np.histogram(reference.flatten(), 256, [0, 256])

    # Get CDFs
    src_cdf = src_hist.cumsum()
    ref_cdf = ref_hist.cumsum()

    # Normalize
    src_cdf = src_cdf / src_cdf[-1]
    ref_cdf = ref_cdf / ref_cdf[-1]

    # Create lookup table
    lookup = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        j = np.argmin(np.abs(ref_cdf - src_cdf[i]))
        lookup[i] = j

    # Apply lookup
    return lookup[source]
