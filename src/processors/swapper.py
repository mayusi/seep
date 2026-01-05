"""
Advanced face swapper with occlusion awareness.

Implements InSwapper with face parsing integration for high-quality results.
"""
import cv2
import numpy as np
import onnx
from onnx import numpy_helper
from pathlib import Path
from typing import Optional, Any
import logging
from skimage import transform as trans

from .blender import FaceBlender

logger = logging.getLogger(__name__)

# ArcFace template for 128x128 (InSwapper uses this)
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def get_inswapper_template(size: int = 128) -> np.ndarray:
    """Get alignment template for given size."""
    if size % 112 == 0:
        ratio = size / 112.0
        diff_x = 0
    else:
        ratio = size / 128.0
        diff_x = 8.0 * ratio

    dst = ARCFACE_DST.copy() * ratio
    dst[:, 0] += diff_x
    return dst


def estimate_affine(landmarks: np.ndarray, size: int = 128) -> np.ndarray:
    """Estimate affine transform matrix from landmarks."""
    dst = get_inswapper_template(size)
    tform = trans.SimilarityTransform()
    try:
        tform = trans.SimilarityTransform.from_estimate(landmarks, dst)
    except AttributeError:
        tform.estimate(landmarks, dst)
    return tform.params[0:2, :]


class AdvancedFaceSwapper:
    """
    Advanced face swapper with occlusion-aware blending.

    Features:
    - InSwapper model integration
    - Face parsing for selective swapping
    - Occlusion preservation
    - Identity strength control
    - Smooth blending
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        input_size: int = 128,
        blender: Optional[FaceBlender] = None
    ):
        """
        Initialize face swapper.

        Args:
            model_path: Path to inswapper_128.onnx
            session_manager: SessionManager instance
            input_size: Model input size
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.input_size = input_size
        self.session_id = "inswapper"
        self._initialized = False
        self._emap = None
        self._input_names = []
        self._output_names = []
        self._blender = blender

    def initialize(self) -> bool:
        """Initialize the swapper by loading model and emap."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load InSwapper model")
            return False

        # Get input/output names
        input_info = self.session_manager.get_input_info(self.session_id)
        output_info = self.session_manager.get_output_info(self.session_id)

        if input_info:
            self._input_names = [inp['name'] for inp in input_info]
        if output_info:
            self._output_names = [out['name'] for out in output_info]

        logger.info(f"InSwapper inputs: {input_info}")
        logger.info(f"InSwapper outputs: {output_info}")

        # Load emap from model
        self._load_emap()

        self._initialized = True
        logger.info("Advanced face swapper initialized")
        return True

    def _load_emap(self):
        """Load embedding mapping matrix from model."""
        try:
            # Try cache first
            emap_path = self.model_path.parent / "emap.npy"
            if emap_path.exists():
                self._emap = np.load(str(emap_path))
                logger.info("Loaded emap from cache")
                return

            # Extract from model (last initializer)
            model = onnx.load(str(self.model_path))
            self._emap = numpy_helper.to_array(model.graph.initializer[-1])
            np.save(str(emap_path), self._emap)
            logger.info(f"Extracted emap, shape: {self._emap.shape}")

        except Exception as e:
            logger.warning(f"Failed to load emap: {e}")

    def swap(
        self,
        frame: np.ndarray,
        target_face: Any,
        source_embedding: np.ndarray,
        face_mask: Optional[np.ndarray] = None,
        occlusion_mask: Optional[np.ndarray] = None,
        identity_strength: float = 1.0,
        color_correct: bool = True
    ) -> np.ndarray:
        """
        Swap face with advanced blending.

        Args:
            frame: BGR frame
            target_face: DetectedFace in frame
            source_embedding: 512-d identity embedding
            face_mask: Optional face parsing mask (swap region)
            occlusion_mask: Optional occlusion mask (preserve region)
            identity_strength: 0-1, strength of identity transfer

        Returns:
            Frame with swapped face
        """
        if not self._initialized:
            logger.warning("Swapper not initialized")
            return frame

        try:
            # Get landmarks
            if hasattr(target_face, 'kps'):
                landmarks = target_face.kps.astype(np.float32)
            else:
                logger.warning("No landmarks on target face")
                return frame

            # Align face to template
            M = estimate_affine(landmarks, self.input_size)
            aimg = cv2.warpAffine(
                frame, M,
                (self.input_size, self.input_size),
                borderMode=cv2.BORDER_REPLICATE  # Use edge pixels, not black
            )

            # Prepare input blob
            blob = cv2.dnn.blobFromImage(
                aimg, 1.0 / 255.0,
                (self.input_size, self.input_size),
                (0.0, 0.0, 0.0),
                swapRB=True
            )

            # Transform embedding through emap
            latent = source_embedding.reshape((1, -1)).astype(np.float32)
            if self._emap is not None:
                latent = np.dot(latent, self._emap)
                latent = latent / np.linalg.norm(latent)

            # Run inference
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_names[0]: blob, self._input_names[1]: latent}
            )

            if outputs is None:
                return frame

            # Process output
            pred = outputs[0]
            img_fake = pred.transpose((0, 2, 3, 1))[0]
            bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

            # Apply identity strength (blend with original aligned face)
            if identity_strength < 1.0:
                bgr_fake = cv2.addWeighted(
                    bgr_fake, identity_strength,
                    aimg, 1.0 - identity_strength,
                    0
                )

            # Paste back with advanced blending
            result = self._paste_back_advanced(
                frame, bgr_fake, aimg, M,
                face_mask, occlusion_mask, color_correct
            )

            return result

        except Exception as e:
            logger.error(f"Face swap failed: {e}", exc_info=True)
            return frame

    def _paste_back_advanced(
        self,
        target_img: np.ndarray,
        swapped_face: np.ndarray,
        original_aligned: np.ndarray,
        M: np.ndarray,
        face_mask: Optional[np.ndarray] = None,
        occlusion_mask: Optional[np.ndarray] = None,
        color_correct: bool = True
    ) -> np.ndarray:
        """
        Paste swapped face back with advanced blending.

        Uses:
        - Face parsing mask for selective swapping
        - Occlusion mask preservation
        - Smooth edge blending
        - Color matching
        """
        result = target_img.copy()
        h, w = target_img.shape[:2]

        # Inverse transform
        IM = cv2.invertAffineTransform(M)

        # Create base mask (full face region)
        base_mask = np.full((self.input_size, self.input_size), 255, dtype=np.float32)

        # If we have face parsing mask, use it
        if face_mask is not None:
            # Warp face_mask to aligned space
            aligned_mask = cv2.warpAffine(
                face_mask.astype(np.float32), M,
                (self.input_size, self.input_size),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0  # Mask should use 0 (no face outside boundary)
            )
            base_mask = np.minimum(base_mask, aligned_mask)

        # Remove occlusion regions from mask (skip if blender will handle it)
        if occlusion_mask is not None and self._blender is None:
            aligned_occlusion = cv2.warpAffine(
                occlusion_mask.astype(np.float32), M,
                (self.input_size, self.input_size),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0  # Occlusion mask uses 0 outside boundary
            )
            base_mask = base_mask * (1.0 - aligned_occlusion / 255.0)

        # Adaptive erosion to avoid edge artifacts while preserving face coverage
        # Use smaller erosion to prevent over-shrinking (reduces "box" artifact)
        kernel_size = max(3, self.input_size // 25)
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        base_mask = cv2.erode(base_mask.astype(np.uint8), kernel, iterations=1).astype(np.float32)

        # Multi-scale blur for seamless edge transitions
        # First pass: outer edge smoothing
        blur_outer = max(7, self.input_size // 12)
        blur_outer = blur_outer if blur_outer % 2 == 1 else blur_outer + 1
        base_mask = cv2.GaussianBlur(base_mask, (blur_outer, blur_outer), 0)

        # Second pass: inner softening for gradient blend
        blur_inner = max(5, self.input_size // 18)
        blur_inner = blur_inner if blur_inner % 2 == 1 else blur_inner + 1
        base_mask = cv2.GaussianBlur(base_mask, (blur_inner, blur_inner), 0)

        # Warp everything back to original image space
        swapped_warped = cv2.warpAffine(
            swapped_face, IM, (w, h),
            borderMode=cv2.BORDER_REPLICATE  # Use edge pixels, not black
        )
        mask_warped = cv2.warpAffine(
            base_mask, IM, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0  # Mask uses 0 outside face region
        )

        # Normalize mask
        mask_warped = mask_warped / 255.0
        mask_warped = np.clip(mask_warped, 0, 1)
        mask_3ch = np.stack([mask_warped] * 3, axis=-1)

        # Use advanced blender if provided (respects blend_method + color_correction)
        if self._blender is not None:
            mask_for_blend = mask_warped
            if mask_for_blend.dtype != np.uint8:
                mask_for_blend = np.clip(mask_for_blend, 0, 255).astype(np.uint8)
            mask_binary = (mask_for_blend > 127).astype(np.uint8)
            ys, xs = np.where(mask_binary > 0)
            if len(xs) == 0 or len(ys) == 0:
                center = (w // 2, h // 2)
            else:
                center = (int(xs.mean()), int(ys.mean()))

            return self._blender.blend(
                target_img,
                swapped_warped,
                mask_for_blend,
                face_center=center,
                occlusion_mask=occlusion_mask
            )

        # Color correction: match swapped face colors to target
        swapped_corrected = swapped_warped
        if color_correct:
            swapped_corrected = self._color_correct(
                swapped_warped, target_img, mask_warped
            )

        # Blend
        result = (
            mask_3ch * swapped_corrected.astype(np.float32) +
            (1 - mask_3ch) * target_img.astype(np.float32)
        ).astype(np.uint8)

        return result

    def _color_correct(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Color correct source to match target in masked region.

        Uses LAB color space histogram matching.
        """
        try:
            # Only process where mask is significant (unified threshold: 0.3)
            mask_bool = mask > 0.3

            if not mask_bool.any():
                return source

            # Convert to LAB
            source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

            # Compute stats in masked region
            source_mean = source_lab[mask_bool].mean(axis=0)
            source_std = source_lab[mask_bool].std(axis=0) + 1e-6
            target_mean = target_lab[mask_bool].mean(axis=0)
            target_std = target_lab[mask_bool].std(axis=0) + 1e-6

            # Transfer color statistics
            result_lab = source_lab.copy()
            result_lab = (result_lab - source_mean) * (target_std / source_std) + target_mean

            # Clip LAB values to valid ranges:
            # L: 0-255 (scaled from 0-100), A: 0-255 (centered at 128), B: 0-255 (centered at 128)
            # OpenCV uses 0-255 for all LAB channels
            result_lab[:, :, 0] = np.clip(result_lab[:, :, 0], 0, 255)  # L channel
            result_lab[:, :, 1] = np.clip(result_lab[:, :, 1], 0, 255)  # A channel
            result_lab[:, :, 2] = np.clip(result_lab[:, :, 2], 0, 255)  # B channel
            result_lab = result_lab.astype(np.uint8)
            result = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)

            return result

        except Exception as e:
            logger.warning(f"Color correction failed: {e}")
            return source

    def swap_batch(
        self,
        frame: np.ndarray,
        faces: list,
        source_embedding: np.ndarray,
        **kwargs
    ) -> np.ndarray:
        """Swap multiple faces in frame."""
        result = frame.copy()
        for face in faces:
            result = self.swap(result, face, source_embedding, **kwargs)
        return result

    @property
    def is_initialized(self) -> bool:
        return self._initialized
