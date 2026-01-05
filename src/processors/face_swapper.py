"""
Face swap processor using inswapper model.
This is a direct port of InsightFace's inswapper.py with Deep-Live-Cam enhancements.

Deep-Live-Cam features ported:
- Sharpening post-process
- Opacity/blend control
- Mouth mask preservation
- Frame interpolation for temporal smoothness
"""
import cv2
import numpy as np
import onnx
from onnx import numpy_helper
from pathlib import Path
from typing import Any, Optional, Tuple
import logging
from skimage import transform as trans

from ..inference.session_manager import SessionManager

logger = logging.getLogger(__name__)


# ============================================================================
# Deep-Live-Cam Post-Processing Functions
# ============================================================================

def apply_sharpening(frame: np.ndarray, sharpness: float = 0.0) -> np.ndarray:
    """
    Apply sharpening to frame (Deep-Live-Cam style).

    Args:
        frame: Input BGR frame
        sharpness: Sharpness amount (0.0 = none, 1.0 = max)

    Returns:
        Sharpened frame
    """
    if sharpness <= 0:
        return frame

    # Unsharp mask technique from Deep-Live-Cam
    blur = cv2.GaussianBlur(frame, (0, 0), 2.0)
    sharpened = cv2.addWeighted(frame, 1.0 + sharpness, blur, -sharpness, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def create_mouth_mask(
    face_landmarks: np.ndarray,
    frame_shape: Tuple[int, int],
    feather: int = 15
) -> np.ndarray:
    """
    Create mouth region mask from 106-point landmarks (Deep-Live-Cam style).

    Mouth landmarks in 106-point model: indices 52-71 (outer) and inner mouth
    For 5-point landmarks, we estimate from eye/nose positions.

    Args:
        face_landmarks: Face landmarks (5-point or 106-point)
        frame_shape: (height, width) of frame
        feather: Feather amount for smooth edges

    Returns:
        Mouth mask (0-1 float, same size as frame)
    """
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    if face_landmarks is None:
        return mask

    # Check if we have 106-point landmarks
    if len(face_landmarks) >= 106:
        # Use actual mouth landmarks (indices 52-71 for outer mouth)
        mouth_indices = list(range(52, 72))
        mouth_pts = face_landmarks[mouth_indices].astype(np.int32)
    elif len(face_landmarks) == 5:
        # Estimate mouth region from 5-point landmarks
        # 5-point: [left_eye, right_eye, nose, left_mouth, right_mouth]
        left_mouth = face_landmarks[3]
        right_mouth = face_landmarks[4]
        nose = face_landmarks[2]

        # Create approximate mouth region
        mouth_center = (left_mouth + right_mouth) / 2
        mouth_width = np.linalg.norm(right_mouth - left_mouth) * 1.5
        mouth_height = np.linalg.norm(mouth_center - nose) * 0.6

        # Create ellipse points
        center = tuple(mouth_center.astype(int))
        axes = (int(mouth_width / 2), int(mouth_height / 2))

        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

        # Feather the mask
        if feather > 0:
            mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)

        return mask
    else:
        return mask

    # Fill mouth polygon
    if len(mouth_pts) > 0:
        cv2.fillPoly(mask, [mouth_pts], 1.0)

        # Feather the mask
        if feather > 0:
            mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)

    return mask


def create_lower_mouth_mask(
    face_landmarks: np.ndarray,
    frame_shape: Tuple[int, int],
    feather: int = 15
) -> np.ndarray:
    """
    Create lower mouth/chin region mask (Deep-Live-Cam style).

    This preserves the lower lip and chin area which often looks unnatural when swapped.
    Uses landmarks 52-71 for mouth outer contour plus chin area.

    Args:
        face_landmarks: 106-point face landmarks
        frame_shape: (height, width) of frame
        feather: Feather amount

    Returns:
        Lower mouth mask (0-1 float)
    """
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    if face_landmarks is None or len(face_landmarks) < 106:
        return mask

    # Lower mouth indices from Deep-Live-Cam (landmarks 62-70 for lower lip, 18-24 for chin)
    try:
        lower_lip_indices = list(range(62, 71))
        chin_indices = list(range(18, 25))

        lower_pts = face_landmarks[lower_lip_indices].astype(np.int32)
        chin_pts = face_landmarks[chin_indices].astype(np.int32)

        # Combine into polygon
        all_pts = np.vstack([lower_pts, chin_pts[::-1]])

        cv2.fillPoly(mask, [all_pts], 1.0)

        if feather > 0:
            mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)
    except Exception:
        pass

    return mask


def apply_mouth_area(
    swapped: np.ndarray,
    original: np.ndarray,
    mouth_mask: np.ndarray,
    color_correct: bool = True
) -> np.ndarray:
    """
    Apply mouth area preservation (Deep-Live-Cam style).

    Blends original mouth back into swapped face for more natural results.

    Args:
        swapped: Swapped face frame
        original: Original frame
        mouth_mask: Mouth region mask (0-1)
        color_correct: Apply color correction to mouth area

    Returns:
        Frame with preserved mouth
    """
    if mouth_mask is None or mouth_mask.max() == 0:
        return swapped

    # Ensure mask is 3-channel
    if len(mouth_mask.shape) == 2:
        mouth_mask_3ch = np.stack([mouth_mask] * 3, axis=-1)
    else:
        mouth_mask_3ch = mouth_mask

    # Color correct the original mouth to match swapped face
    if color_correct:
        # Simple color transfer in mouth region
        mouth_region = mouth_mask > 0.3
        if np.sum(mouth_region) > 100:
            for c in range(3):
                orig_mean = np.mean(original[:, :, c][mouth_region])
                swap_mean = np.mean(swapped[:, :, c][mouth_region])

                # Shift original mouth color toward swapped
                original[:, :, c] = np.clip(
                    original[:, :, c].astype(np.float32) + (swap_mean - orig_mean) * 0.5,
                    0, 255
                ).astype(np.uint8)

    # Blend: mouth_mask * original + (1 - mouth_mask) * swapped
    result = (
        mouth_mask_3ch * original.astype(np.float32) +
        (1 - mouth_mask_3ch) * swapped.astype(np.float32)
    ).astype(np.uint8)

    return result


def apply_frame_interpolation(
    current: np.ndarray,
    previous: Optional[np.ndarray],
    weight: float = 0.5
) -> np.ndarray:
    """
    Apply frame interpolation for temporal smoothness (Deep-Live-Cam style).

    Blends current frame with previous to reduce flickering.

    Args:
        current: Current processed frame
        previous: Previous processed frame (or None)
        weight: Current frame weight (1.0 = no interpolation, 0.5 = 50/50 blend)

    Returns:
        Interpolated frame
    """
    if previous is None or weight >= 1.0:
        return current

    if current.shape != previous.shape:
        return current

    return cv2.addWeighted(current, weight, previous, 1.0 - weight, 0)

# ArcFace template from InsightFace (standard 112x112)
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32)

# Expanded template for better face coverage (more forehead/chin)
# Shifts landmarks to capture ~15% more of the face region
ARCFACE_DST_EXPANDED = np.array(
    [[38.2946, 55.0], [73.5318, 55.0], [56.0252, 74.0],
     [41.5493, 95.0], [70.7299, 95.0]],
    dtype=np.float32)

# Face coverage expansion factor (1.0 = standard, 1.15 = 15% more coverage)
FACE_COVERAGE_SCALE = 1.1


def estimate_norm(lmk, image_size=112):
    """Estimate affine transform from landmarks - exact InsightFace code."""
    assert lmk.shape == (5, 2)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST.copy() * ratio
    dst[:, 0] += diff_x
    # Use from_estimate for newer scikit-image versions
    try:
        tform = trans.SimilarityTransform.from_estimate(lmk, dst)
    except AttributeError:
        # Fallback for older versions
        tform = trans.SimilarityTransform()
        tform.estimate(lmk, dst)
    M = tform.params[0:2, :]
    return M


def norm_crop2(img, landmark, image_size=112):
    """Crop and align face - improved version with better edge handling."""
    M = estimate_norm(landmark, image_size)
    # Use BORDER_REPLICATE to avoid black edges at face boundaries
    # This prevents the visible "box" artifact around swapped faces
    warped = cv2.warpAffine(
        img, M, (image_size, image_size),
        borderMode=cv2.BORDER_REPLICATE
    )
    return warped, M


class FaceSwapper:
    """
    Face swap processor - direct port of InsightFace INSwapper.

    Enhanced with Deep-Live-Cam features:
    - Sharpening post-process
    - Opacity/blend control
    - Mouth mask preservation
    - Frame interpolation
    """

    def __init__(
        self,
        model_path: Path,
        session_manager: SessionManager
    ):
        self.model_path = model_path
        self.session_manager = session_manager
        self.session_id = "inswapper"
        self._initialized = False
        self._input_names = []
        self._output_names = []
        self._emap = None
        self._input_size = (128, 128)
        self._input_mean = 0.0
        self._input_std = 255.0

        # Deep-Live-Cam post-processing settings
        self.sharpness: float = 0.0  # 0.0 = off, 1.0 = max
        self.opacity: float = 1.0  # 1.0 = full swap, 0.0 = original
        self.mouth_mask_enabled: bool = False
        self.mouth_mask_feather: int = 15
        self.interpolation_weight: float = 1.0  # 1.0 = no interpolation

        # Frame interpolation state
        self._previous_result: Optional[np.ndarray] = None

    def initialize(self) -> bool:
        """Initialize the swapper by loading the model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load inswapper model")
            return False

        # Get input/output names
        input_info = self.session_manager.get_input_info(self.session_id)
        output_info = self.session_manager.get_output_info(self.session_id)

        if input_info:
            self._input_names = [inp['name'] for inp in input_info]
        if output_info:
            self._output_names = [out['name'] for out in output_info]

        logger.info(f"Inswapper input names: {self._input_names}")
        logger.info(f"Inswapper inputs: {input_info}")
        logger.info(f"Inswapper outputs: {output_info}")

        # Load emap - InsightFace uses graph.initializer[-1]
        self._load_emap()

        self._initialized = True
        logger.info("Face swapper initialized")
        return True

    def _load_emap(self) -> None:
        """Load the embedding mapping matrix from the model - InsightFace method."""
        try:
            # Try to load from cached file first
            emap_path = self.model_path.parent / "emap.npy"
            if emap_path.exists():
                self._emap = np.load(str(emap_path))
                logger.info("Loaded emap from cache")
                return

            # Extract from model - InsightFace uses graph.initializer[-1]
            model = onnx.load(str(self.model_path))
            self._emap = numpy_helper.to_array(model.graph.initializer[-1])
            # Cache for future use
            np.save(str(emap_path), self._emap)
            logger.info(f"Extracted and cached emap from model, shape: {self._emap.shape}")
        except Exception as e:
            logger.warning(f"Failed to load emap: {e}")

    def swap_face(
        self,
        frame: np.ndarray,
        target_face: Any,
        source_embedding: np.ndarray,
        paste_back: bool = True,
        color_correct: bool = True,
        apply_post_processing: bool = True
    ) -> np.ndarray:
        """
        Swap face in frame - InsightFace implementation with Deep-Live-Cam enhancements.

        Args:
            frame: Input frame (BGR)
            target_face: Detected face with kps attribute
            source_embedding: Source face embedding (normed)
            paste_back: Whether to paste back into original frame
            color_correct: Whether to apply LAB color correction (slower but better quality)
            apply_post_processing: Whether to apply DLC post-processing (sharpening, mouth mask, etc.)

        Returns:
            Swapped frame or swapped face crop
        """
        if not self._initialized:
            logger.warning("Swapper not initialized")
            return frame

        try:
            # Get landmarks
            if hasattr(target_face, 'kps'):
                landmarks = target_face.kps.astype(np.float32)
            else:
                logger.warning("Target face has no landmarks")
                return frame

            # Align face using InsightFace's norm_crop2
            aimg, M = norm_crop2(frame, landmarks, self._input_size[0])

            # Create input blob - exact InsightFace way
            # swapRB=True converts BGR->RGB as the model expects RGB input
            blob = cv2.dnn.blobFromImage(
                aimg,
                1.0 / self._input_std,
                self._input_size,
                (self._input_mean, self._input_mean, self._input_mean),
                swapRB=True  # Model expects RGB input
            )

            # Transform embedding using emap
            latent = source_embedding.reshape((1, -1)).astype(np.float32)
            if self._emap is not None:
                latent = np.dot(latent, self._emap)
                latent /= np.linalg.norm(latent)

            # Run inference
            inputs = {
                self._input_names[0]: blob,
                self._input_names[1]: latent
            }
            outputs = self.session_manager.run(self.session_id, inputs)

            if outputs is None:
                logger.error("Inference failed")
                return frame

            pred = outputs[0]

            # Process output - exact InsightFace
            img_fake = pred.transpose((0, 2, 3, 1))[0]
            bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

            if not paste_back:
                return bgr_fake

            # Paste back - EXACT InsightFace implementation
            target_img = frame

            # Calculate fake_diff for edge detection
            fake_diff = bgr_fake.astype(np.float32) - aimg.astype(np.float32)
            fake_diff = np.abs(fake_diff).mean(axis=2)
            # EXACT insightface: set edge pixels to 0
            fake_diff[:2, :] = 0
            fake_diff[-2:, :] = 0
            fake_diff[:, :2] = 0
            fake_diff[:, -2:] = 0

            # Inverse transform
            IM = cv2.invertAffineTransform(M)

            # Create white mask
            img_white = np.full((aimg.shape[0], aimg.shape[1]), 255, dtype=np.float32)

            # Warp back to original image space
            # Use BORDER_REPLICATE for the face to avoid black edge artifacts
            bgr_fake = cv2.warpAffine(
                bgr_fake, IM,
                (target_img.shape[1], target_img.shape[0]),
                borderMode=cv2.BORDER_REPLICATE
            )
            # Masks should use 0 for areas outside the face region
            img_white = cv2.warpAffine(
                img_white, IM,
                (target_img.shape[1], target_img.shape[0]),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )
            fake_diff = cv2.warpAffine(
                fake_diff, IM,
                (target_img.shape[1], target_img.shape[0]),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )

            # Threshold mask
            img_white[img_white > 20] = 255

            # Threshold diff
            fthresh = 10
            fake_diff[fake_diff < fthresh] = 0
            fake_diff[fake_diff >= fthresh] = 255

            img_mask = img_white

            # Calculate mask size for kernel
            mask_h_inds, mask_w_inds = np.where(img_mask == 255)
            if len(mask_h_inds) == 0 or len(mask_w_inds) == 0:
                return frame

            mask_h = np.max(mask_h_inds) - np.min(mask_h_inds)
            mask_w = np.max(mask_w_inds) - np.min(mask_w_inds)
            mask_size = int(np.sqrt(mask_h * mask_w))

            # Expand mask for better face coverage (forehead/chin)
            # This helps cover the entire face region, not just the central area
            if FACE_COVERAGE_SCALE > 1.0:
                expand_k = max(3, int(mask_size * (FACE_COVERAGE_SCALE - 1.0) * 0.5))
                expand_k = expand_k if expand_k % 2 == 1 else expand_k + 1
                expand_kernel = np.ones((expand_k, expand_k), np.uint8)
                img_mask = cv2.dilate(img_mask, expand_kernel, iterations=1)

            # Erode mask - use smaller erosion to avoid over-shrinking the face
            # This helps prevent the "box" artifact by keeping more of the blended region
            k = max(mask_size // 14, 6)  # Even smaller erosion for better coverage
            k = k if k % 2 == 1 else k + 1  # Ensure odd for symmetry
            kernel = np.ones((k, k), np.uint8)
            img_mask = cv2.erode(img_mask, kernel, iterations=1)

            # Dilate diff slightly
            kernel = np.ones((3, 3), np.uint8)
            fake_diff = cv2.dilate(fake_diff, kernel, iterations=1)

            # Multi-scale blur for smoother edges
            # First pass: larger blur for outer edge transition
            k_outer = max(mask_size // 12, 7)  # Larger blur for outer smoothness
            k_outer = k_outer if k_outer % 2 == 1 else k_outer + 1
            img_mask = cv2.GaussianBlur(img_mask, (k_outer, k_outer), 0)

            # Second pass: additional feathering for seamless blend
            k_inner = max(mask_size // 18, 5)
            k_inner = k_inner if k_inner % 2 == 1 else k_inner + 1
            img_mask = cv2.GaussianBlur(img_mask, (k_inner, k_inner), 0)

            # Blur diff for smoother edge detection
            k = 7
            fake_diff = cv2.GaussianBlur(fake_diff, (k, k), 0)

            # Normalize to 0-1
            img_mask /= 255
            fake_diff /= 255

            # Reshape for blending
            img_mask = np.reshape(img_mask, [img_mask.shape[0], img_mask.shape[1], 1])

            # COLOR CORRECTION - Match swapped face colors to target face (skip in FAST mode)
            if color_correct:
                bgr_fake = self._color_correct(bgr_fake, target_img, img_mask[:, :, 0])

            # Blend - THIS IS THE KEY: direct replacement, not addition
            fake_merged = img_mask * bgr_fake.astype(np.float32) + (1 - img_mask) * target_img.astype(np.float32)
            fake_merged = fake_merged.astype(np.uint8)

            # ================================================================
            # Deep-Live-Cam Post-Processing
            # ================================================================
            if apply_post_processing:
                # 1. Opacity blending (blend with original)
                if self.opacity < 1.0:
                    fake_merged = cv2.addWeighted(
                        fake_merged, self.opacity,
                        frame, 1.0 - self.opacity, 0
                    )

                # 2. Mouth mask preservation
                if self.mouth_mask_enabled:
                    # Get landmarks for mouth mask
                    lm_106 = getattr(target_face, 'landmark_2d_106', None)
                    if lm_106 is not None:
                        mouth_mask = create_mouth_mask(
                            lm_106, frame.shape, feather=self.mouth_mask_feather
                        )
                    else:
                        # Use 5-point landmarks as fallback
                        mouth_mask = create_mouth_mask(
                            landmarks, frame.shape, feather=self.mouth_mask_feather
                        )

                    if mouth_mask is not None and mouth_mask.max() > 0:
                        fake_merged = apply_mouth_area(
                            fake_merged, frame, mouth_mask, color_correct=True
                        )

                # 3. Sharpening
                if self.sharpness > 0:
                    fake_merged = apply_sharpening(fake_merged, self.sharpness)

                # 4. Frame interpolation (temporal smoothing)
                if self.interpolation_weight < 1.0:
                    fake_merged = apply_frame_interpolation(
                        fake_merged,
                        self._previous_result,
                        self.interpolation_weight
                    )
                    self._previous_result = fake_merged.copy()

            return fake_merged

        except Exception as e:
            logger.error(f"Face swap failed: {e}", exc_info=True)
            return frame

    def swap_faces_batch(
        self,
        frame: np.ndarray,
        target_faces: list,
        source_embedding: np.ndarray
    ) -> np.ndarray:
        """Swap multiple faces in frame."""
        result = frame.copy()
        for face in target_faces:
            result = self.swap_face(result, face, source_embedding)
        return result

    def _color_correct(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Color correct source to match target using LAB histogram matching.

        Args:
            source: Source face BGR image (to be corrected)
            target: Target frame BGR image
            mask: Face mask (0-1 values)

        Returns:
            Color-corrected source image
        """
        try:
            # Ensure mask is binary enough for statistics
            mask_bool = mask > 0.3
            if np.sum(mask_bool) < 100:
                return source  # Not enough pixels to compute statistics

            # Convert to LAB color space for perceptually uniform matching
            source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

            # Match each channel independently
            for i in range(3):
                src_channel = source_lab[:, :, i]
                tgt_channel = target_lab[:, :, i]

                # Get statistics from masked regions only
                src_pixels = src_channel[mask_bool]
                tgt_pixels = tgt_channel[mask_bool]

                if len(src_pixels) < 10 or len(tgt_pixels) < 10:
                    continue

                src_mean = np.mean(src_pixels)
                src_std = np.std(src_pixels) + 1e-6
                tgt_mean = np.mean(tgt_pixels)
                tgt_std = np.std(tgt_pixels) + 1e-6

                # Apply transfer: normalize to source, then denormalize to target
                source_lab[:, :, i] = (src_channel - src_mean) * (tgt_std / src_std) + tgt_mean

            # Clip to valid LAB ranges
            # L: [0, 255], a: [0, 255] (OpenCV uses 0-255), b: [0, 255]
            # Note: OpenCV LAB uses 0-255 for all channels (not -128 to 127)
            source_lab[:, :, 0] = np.clip(source_lab[:, :, 0], 0, 255)
            source_lab[:, :, 1] = np.clip(source_lab[:, :, 1], 0, 255)
            source_lab[:, :, 2] = np.clip(source_lab[:, :, 2], 0, 255)

            # Convert back to BGR
            corrected = cv2.cvtColor(source_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

            return corrected

        except Exception as e:
            logger.warning(f"Color correction failed: {e}")
            return source

    def reset_interpolation(self) -> None:
        """Reset frame interpolation state (call when switching sources or on scene change)."""
        self._previous_result = None

    def set_post_processing(
        self,
        sharpness: Optional[float] = None,
        opacity: Optional[float] = None,
        mouth_mask: Optional[bool] = None,
        interpolation: Optional[float] = None
    ) -> None:
        """
        Configure Deep-Live-Cam post-processing settings.

        Args:
            sharpness: Sharpness amount (0.0 = off, 1.0 = max)
            opacity: Face swap opacity (1.0 = full swap, 0.0 = original)
            mouth_mask: Enable mouth mask preservation
            interpolation: Frame interpolation weight (1.0 = no interpolation)
        """
        if sharpness is not None:
            self.sharpness = max(0.0, min(1.0, sharpness))
        if opacity is not None:
            self.opacity = max(0.0, min(1.0, opacity))
        if mouth_mask is not None:
            self.mouth_mask_enabled = mouth_mask
        if interpolation is not None:
            self.interpolation_weight = max(0.0, min(1.0, interpolation))

    @property
    def is_initialized(self) -> bool:
        """Check if swapper is initialized."""
        return self._initialized
