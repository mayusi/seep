"""
Deep-Live-Cam style face swap pipeline.

This is a simplified pipeline that uses insightface-compatible code directly,
exactly like hacksider's Deep-Live-Cam implementation.

Uses our own insightface_compat module to avoid dependency issues.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Any
from dataclasses import dataclass
import logging
import time

# Use our compatibility layer instead of real insightface
from . import insightface_compat as insightface

logger = logging.getLogger(__name__)

# 106-point landmark indices for mouth regions (for inner mouth exclusion)
OUTER_MOUTH_INDICES = list(range(52, 72))  # Outer lip contour (20 points)
INNER_MOUTH_INDICES = list(range(72, 88))  # Inner lip contour (16 points) - teeth/tongue area


@dataclass
class DLCConfig:
    """Deep-Live-Cam pipeline configuration."""
    # Post-processing
    sharpness: float = 0.3
    opacity: float = 1.0
    mouth_mask: bool = False
    mouth_mask_blur: int = 30
    color_correction: bool = True

    # Detection
    det_size: Tuple[int, int] = (640, 640)
    det_thresh: float = 0.5

    # Performance - detect every N frames (higher = faster, less accurate tracking)
    detect_every_n_frames: int = 5

    # Swap caching - warp cached results instead of re-running neural network
    use_swap_cache: bool = True  # ~5ms warp vs ~100ms swap

    # Mouth quality - keep REAL teeth/tongue, only swap skin
    preserve_inner_mouth: bool = True  # Exclude inner mouth from swap mask
    mouth_change_threshold: float = 0.30  # Force full swap when mouth changes by 30%+ (was 0.15)
    face_movement_threshold: float = 20.0  # Pixels of face movement before forcing full swap
    max_cache_frames: int = 5  # Force full swap every N frames to prevent warp accumulation


@dataclass
class DLCStats:
    """Pipeline statistics."""
    fps: float = 0
    detection_ms: float = 0
    swap_ms: float = 0
    total_ms: float = 0
    faces_detected: int = 0
    actual_provider: str = "Unknown"  # The actual execution provider being used


class DLCPipeline:
    """
    Deep-Live-Cam style face swap pipeline.

    Uses insightface directly with paste_back=True for reliable face swapping.
    """

    def __init__(self, models_dir: Path, config: Optional[DLCConfig] = None):
        self.models_dir = Path(models_dir)
        self.config = config or DLCConfig()

        self._face_analyser: Optional[Any] = None
        self._face_swapper: Optional[Any] = None

        self._source_face: Optional[Any] = None
        self._providers: List[str] = []

        self._frame_count = 0
        self._last_target_face: Optional[Any] = None
        self._previous_frame: Optional[np.ndarray] = None

        # Swap result caching for FPS boost
        self._last_swapped: Optional[np.ndarray] = None
        self._last_face_kps: Optional[np.ndarray] = None
        self._last_face_bbox: Optional[np.ndarray] = None

        # Mouth tracking for adaptive updates (prevents teeth lag when talking)
        self._last_mouth_open_ratio: float = 0.0
        self._last_landmarks_106: Optional[np.ndarray] = None

        # Track last full swap to force periodic refresh (prevent warp accumulation)
        self._last_full_swap_frame: int = 0

        self._stats = DLCStats()
        self._initialized = False

    def initialize(self, providers: Optional[List[str]] = None) -> bool:
        """Initialize the pipeline with insightface models."""
        try:
            # Set providers
            if providers is None:
                # DirectML first for RTX 5070 (Blackwell), fall back to CUDA, then CPU
                providers = [
                    'DmlExecutionProvider',
                    'CUDAExecutionProvider',
                    'CPUExecutionProvider'
                ]
            self._providers = providers

            logger.info(f"Initializing DLC pipeline with providers: {providers}")

            # Initialize face analyser (uses our compat layer)
            logger.info("Loading FaceAnalysis...")
            self._face_analyser = insightface.FaceAnalysis(
                name='buffalo_l',
                providers=providers
            )
            self._face_analyser.prepare(
                ctx_id=0,
                det_size=self.config.det_size
            )
            logger.info("FaceAnalysis loaded successfully")

            # Initialize face swapper (inswapper_128)
            model_path = self.models_dir / "inswapper_128.onnx"
            if not model_path.exists():
                model_path = self.models_dir / "swapper" / "inswapper_128.onnx"

            if not model_path.exists():
                logger.error(f"Inswapper model not found at {model_path}")
                return False

            logger.info(f"Loading face swapper from {model_path}...")
            self._face_swapper = insightface.get_model(
                str(model_path),
                providers=providers
            )
            logger.info("Face swapper loaded successfully")

            # Verify which provider was actually used
            try:
                actual_providers = self._face_swapper.session.get_providers()
                logger.info(f"Actual execution providers: {actual_providers}")

                # Determine primary provider
                if 'DmlExecutionProvider' in actual_providers:
                    self._stats.actual_provider = "DirectML (GPU)"
                elif 'CUDAExecutionProvider' in actual_providers:
                    self._stats.actual_provider = "CUDA (GPU)"
                elif 'TensorrtExecutionProvider' in actual_providers:
                    self._stats.actual_provider = "TensorRT (GPU)"
                elif 'CoreMLExecutionProvider' in actual_providers:
                    self._stats.actual_provider = "CoreML (GPU)"
                elif actual_providers == ['CPUExecutionProvider']:
                    self._stats.actual_provider = "CPU (SLOW!)"
                    logger.warning("⚠️ Running on CPU! GPU provider failed to initialize. Expect ~3 FPS.")
                else:
                    self._stats.actual_provider = actual_providers[0] if actual_providers else "Unknown"
            except Exception as e:
                logger.warning(f"Could not determine execution provider: {e}")
                self._stats.actual_provider = "Unknown"

            self._initialized = True
            logger.info(f"DLC Pipeline initialized successfully with {self._stats.actual_provider}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize DLC pipeline: {e}", exc_info=True)
            return False

    def set_source_face(self, image: np.ndarray) -> bool:
        """
        Set the source face for swapping.

        Args:
            image: BGR image containing source face

        Returns:
            True if source face was set successfully
        """
        if not self._initialized:
            logger.error("Pipeline not initialized")
            return False

        try:
            faces = self._face_analyser.get(image)
            if not faces:
                logger.warning("No faces detected in source image")
                return False

            # Use the largest/most prominent face
            self._source_face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            logger.info("Source face set successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to set source face: {e}")
            return False

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, DLCStats]:
        """
        Process a single frame.

        Args:
            frame: BGR input frame

        Returns:
            Tuple of (processed frame, stats)
        """
        start_time = time.perf_counter()
        self._stats = DLCStats()

        if not self._initialized or self._source_face is None:
            return frame, self._stats

        # Log config every 60 frames for debugging
        if self._frame_count % 60 == 0:
            logger.info(f"[CONFIG] detect_every={self.config.detect_every_n_frames}, "
                       f"cache={self.config.use_swap_cache}, "
                       f"mouth_thresh={self.config.mouth_change_threshold}, "
                       f"face_thresh={self.config.face_movement_threshold}")

        result = frame.copy()

        try:
            # 1. Detect target face
            det_start = time.perf_counter()
            target_face = None
            using_cached_detection = False

            should_detect = (self._frame_count % self.config.detect_every_n_frames == 0)
            if should_detect:
                faces = self._face_analyser.get(frame)
                if faces:
                    # Use leftmost face (like DLC)
                    target_face = min(faces, key=lambda x: x.bbox[0])
                    self._last_target_face = target_face
                    self._stats.faces_detected = len(faces)
            else:
                target_face = self._last_target_face
                using_cached_detection = True
                logger.debug(f"[CACHE] Detection skipped (frame {self._frame_count}, every {self.config.detect_every_n_frames})")

            self._stats.detection_ms = (time.perf_counter() - det_start) * 1000

            if target_face is None:
                self._frame_count += 1
                return frame, self._stats

            # 2. Calculate mouth openness for adaptive updates (prevents teeth lag when talking)
            current_mouth_ratio = 0.0
            mouth_changed = False

            if hasattr(target_face, 'landmark_2d_106') and target_face.landmark_2d_106 is not None:
                landmarks_106 = target_face.landmark_2d_106
                if len(landmarks_106) >= 88:
                    current_mouth_ratio = self._calculate_mouth_openness(landmarks_106)

                    # Check if mouth changed significantly (talking/smiling)
                    mouth_delta = abs(current_mouth_ratio - self._last_mouth_open_ratio)
                    if mouth_delta > self.config.mouth_change_threshold:
                        mouth_changed = True
                        logger.debug(f"Mouth changed: {mouth_delta:.3f} > {self.config.mouth_change_threshold}")

            # 3. Swap face - with caching optimization
            swap_start = time.perf_counter()

            # Try to use cached swap result with motion warp (FAST: ~5ms)
            # BUT force full swap if mouth changed (prevents teeth lag)
            swapped = None
            used_cache = False

            # Check if face movement is small enough to use cached swap
            face_stable = self._face_movement_small(target_face)

            # Force refresh every N frames to prevent warp distortion accumulation
            frames_since_full_swap = self._frame_count - self._last_full_swap_frame
            cache_age_ok = frames_since_full_swap < self.config.max_cache_frames

            can_use_cache = (
                self.config.use_swap_cache and
                not mouth_changed and
                face_stable and  # Use face movement instead of detection skip
                cache_age_ok and  # Force refresh every N frames
                self._last_swapped is not None and
                self._last_face_kps is not None and
                hasattr(target_face, 'kps')
            )

            # Debug: Log why cache isn't being used
            if self.config.use_swap_cache and not can_use_cache:
                reasons = []
                if mouth_changed:
                    reasons.append("mouth changed")
                if not face_stable:
                    reasons.append("face moved")
                if not cache_age_ok:
                    reasons.append(f"cache expired ({frames_since_full_swap}/{self.config.max_cache_frames})")
                if self._last_swapped is None:
                    reasons.append("no cached swap")
                if self._last_face_kps is None:
                    reasons.append("no cached kps")
                if not hasattr(target_face, 'kps'):
                    reasons.append("target has no kps")
                if reasons and self._frame_count % 30 == 0:  # Log every 30 frames
                    logger.info(f"[CACHE MISS] Frame {self._frame_count}: {', '.join(reasons)}")

            if can_use_cache:
                # Warp cached result to current face position
                swapped = self._warp_cached_swap(frame, target_face)
                if swapped is not None:
                    used_cache = True
                    self._stats.swap_ms = (time.perf_counter() - swap_start) * 1000
                    if self._frame_count % 30 == 0:
                        logger.info(f"[CACHE HIT] Frame {self._frame_count}: using warped cache")

            # Fall back to full swap if cache miss or warp failed (SLOW: ~100-150ms)
            if swapped is None:
                # This single call handles EVERYTHING:
                # - Face alignment
                # - Model inference
                # - Paste back to original position
                swapped = self._face_swapper.get(
                    frame,
                    target_face,
                    self._source_face,
                    paste_back=True
                )

                # Ensure valid output (ORT 1.17 compatibility)
                if not isinstance(swapped, np.ndarray):
                    logger.warning("Swapper returned invalid output")
                    return frame, self._stats

                swapped = np.clip(swapped, 0, 255).astype(np.uint8)
                self._stats.swap_ms = (time.perf_counter() - swap_start) * 1000

                # Track when this full swap happened for cache age limit
                self._last_full_swap_frame = self._frame_count

                # Cache for next frames
                if hasattr(target_face, 'kps'):
                    self._last_face_kps = target_face.kps.copy()
                    self._last_face_bbox = target_face.bbox.copy()

            # Update mouth tracking on EVERY frame (cache hit OR miss)
            # This prevents stale values from triggering unnecessary full swaps
            self._last_mouth_open_ratio = current_mouth_ratio
            if hasattr(target_face, 'landmark_2d_106') and target_face.landmark_2d_106 is not None:
                self._last_landmarks_106 = target_face.landmark_2d_106.copy()

            # 4. Post-processing (DLC enhancements)
            # Only apply on full swap frames - warped frames already have it baked in
            if used_cache:
                result = swapped
            else:
                result = self._apply_post_processing(swapped, frame, target_face)

                # 5. Inner mouth preservation - keep REAL teeth/tongue from original
                # This prevents "rubbery teeth" and "cursed AI teeth" artifacts
                # ONLY run on full swap frames - cached frames already have mouth preserved!
                if self.config.preserve_inner_mouth:
                    result = self._preserve_inner_mouth(result, frame, target_face)

                # Cache the final result for warping (with mouth already preserved)
                self._last_swapped = result.copy()

            self._frame_count += 1

        except Exception as e:
            logger.error(f"Frame processing failed: {e}", exc_info=True)
            return frame, self._stats

        # Calculate stats
        self._stats.total_ms = (time.perf_counter() - start_time) * 1000
        if self._stats.total_ms > 0:
            self._stats.fps = 1000.0 / self._stats.total_ms

        return result, self._stats

    def _apply_post_processing(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        face: Any
    ) -> np.ndarray:
        """Apply Deep-Live-Cam post-processing enhancements."""
        result = swapped.copy()

        # 1. Color correction (LAB space)
        # DISABLED: INSwapper.get() with paste_back=True already does optimized LAB
        # color correction (see insightface_compat.py). Running twice causes oversaturation.
        # if self.config.color_correction:
        #     result = self._apply_color_correction(result, original, face)

        # 2. Mouth mask preservation
        if self.config.mouth_mask and hasattr(face, 'landmark_2d_106'):
            result = self._apply_mouth_mask(result, original, face)

        # 3. Sharpening
        if self.config.sharpness > 0:
            result = self._apply_sharpening(result, face)

        # 4. Opacity blending
        if self.config.opacity < 1.0:
            result = cv2.addWeighted(
                original, 1.0 - self.config.opacity,
                result, self.config.opacity,
                0
            )

        return result

    def _apply_color_correction(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        face: Any
    ) -> np.ndarray:
        """Apply LAB color correction to match original lighting."""
        if not hasattr(face, 'bbox'):
            return swapped

        try:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(swapped.shape[1], x2), min(swapped.shape[0], y2)

            if x2 - x1 < 10 or y2 - y1 < 10:
                return swapped

            # Get face regions
            swapped_face = swapped[y1:y2, x1:x2]
            original_face = original[y1:y2, x1:x2]

            # Convert to LAB
            swapped_lab = cv2.cvtColor(swapped_face, cv2.COLOR_BGR2LAB).astype(np.float32)
            original_lab = cv2.cvtColor(original_face, cv2.COLOR_BGR2LAB).astype(np.float32)

            # Get statistics
            swap_mean, swap_std = cv2.meanStdDev(swapped_lab)
            orig_mean, orig_std = cv2.meanStdDev(original_lab)

            swap_mean = swap_mean.flatten()
            swap_std = np.maximum(swap_std.flatten(), 1e-6)
            orig_mean = orig_mean.flatten()
            orig_std = orig_std.flatten()

            # Apply color transfer
            for i in range(3):
                swapped_lab[:, :, i] = (
                    (swapped_lab[:, :, i] - swap_mean[i]) *
                    (orig_std[i] / swap_std[i]) +
                    orig_mean[i]
                )

            # Convert back
            swapped_lab = np.clip(swapped_lab, 0, 255).astype(np.uint8)
            corrected = cv2.cvtColor(swapped_lab, cv2.COLOR_LAB2BGR)

            result = swapped.copy()
            result[y1:y2, x1:x2] = corrected
            return result

        except Exception:
            return swapped

    def _apply_mouth_mask(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        face: Any
    ) -> np.ndarray:
        """Preserve original mouth for more natural results."""
        if not hasattr(face, 'landmark_2d_106'):
            return swapped

        try:
            landmarks = face.landmark_2d_106.astype(np.int32)

            # Lower lip and chin area (DLC indices)
            lower_lip_indices = [65, 66, 62, 70, 69]
            chin_indices = list(range(18, 25))

            lower_lip_pts = landmarks[lower_lip_indices]
            chin_pts = landmarks[chin_indices]

            # Create polygon
            mouth_polygon = np.vstack([lower_lip_pts, chin_pts[::-1]])

            # Get bounding box
            min_x = max(0, np.min(mouth_polygon[:, 0]) - 10)
            max_x = min(swapped.shape[1], np.max(mouth_polygon[:, 0]) + 10)
            min_y = max(0, np.min(mouth_polygon[:, 1]) - 10)
            max_y = min(swapped.shape[0], np.max(mouth_polygon[:, 1]) + 10)

            if max_x <= min_x or max_y <= min_y:
                return swapped

            # Create mask
            mask = np.zeros(swapped.shape[:2], dtype=np.float32)
            cv2.fillPoly(mask, [mouth_polygon], 1.0)

            # Feather
            blur_size = self.config.mouth_mask_blur * 2 + 1
            mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

            # Blend
            mask_3ch = np.stack([mask] * 3, axis=-1)
            result = (
                mask_3ch * original.astype(np.float32) +
                (1 - mask_3ch) * swapped.astype(np.float32)
            ).astype(np.uint8)

            return result

        except Exception:
            return swapped

    def _simple_color_transfer(
        self,
        source: np.ndarray,
        target: np.ndarray
    ) -> np.ndarray:
        """Simple LAB color transfer."""
        try:
            source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

            src_mean, src_std = cv2.meanStdDev(source_lab)
            tgt_mean, tgt_std = cv2.meanStdDev(target_lab)

            src_mean = src_mean.flatten()
            src_std = np.maximum(src_std.flatten(), 1e-6)
            tgt_mean = tgt_mean.flatten()
            tgt_std = tgt_std.flatten()

            for i in range(3):
                source_lab[:, :, i] = (
                    (source_lab[:, :, i] - src_mean[i]) *
                    (tgt_std[i] / src_std[i]) +
                    tgt_mean[i]
                )

            source_lab = np.clip(source_lab, 0, 255).astype(np.uint8)
            return cv2.cvtColor(source_lab, cv2.COLOR_LAB2BGR)

        except Exception:
            return source

    def _apply_sharpening(
        self,
        frame: np.ndarray,
        face: Any
    ) -> np.ndarray:
        """Apply sharpening to face region."""
        if not hasattr(face, 'bbox'):
            return frame

        try:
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
                face_region, 1.0 + self.config.sharpness,
                blurred, -self.config.sharpness,
                0
            )
            result[y1:y2, x1:x2] = np.clip(sharpened, 0, 255).astype(np.uint8)

            return result

        except Exception:
            return frame

    def set_config(self, config: DLCConfig) -> None:
        """Update configuration."""
        self.config = config

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def has_source_face(self) -> bool:
        return self._source_face is not None

    @property
    def stats(self) -> DLCStats:
        return self._stats

    def _warp_cached_swap(
        self,
        frame: np.ndarray,
        target_face: Any
    ) -> np.ndarray:
        """
        Warp cached swap result to current face position.

        This is a fast operation (~5ms) compared to full swap (~100-150ms).
        Used when detection is cached to skip expensive neural network inference.
        """
        if self._last_swapped is None or self._last_face_kps is None:
            return frame

        try:
            # Get keypoints for affine transform (use first 3: left eye, right eye, nose)
            src_pts = self._last_face_kps[:3].astype(np.float32)
            dst_pts = target_face.kps[:3].astype(np.float32)

            # Check if face moved too much (would cause artifacts)
            max_movement = np.max(np.abs(dst_pts - src_pts))
            if max_movement > 50:  # More than 50px movement - do full swap
                return None  # Signal caller to do full swap

            # Calculate affine transform
            M = cv2.getAffineTransform(src_pts, dst_pts)

            # Warp the cached swap result
            h, w = frame.shape[:2]
            warped = cv2.warpAffine(
                self._last_swapped, M, (w, h),
                borderMode=cv2.BORDER_REPLICATE
            )

            # Create face mask for blending warped result with current frame
            bbox = target_face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # Expand bbox slightly for smooth blending
            pad = int((x2 - x1) * 0.1)
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

            # Create smooth mask
            mask = np.zeros((h, w), dtype=np.float32)
            mask[y1:y2, x1:x2] = 1.0

            # Feather the edges
            k = max(15, (x2 - x1) // 8)
            k = k if k % 2 == 1 else k + 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)

            # Blend: warped face + original background
            mask_3ch = np.stack([mask] * 3, axis=-1)
            result = (
                mask_3ch * warped.astype(np.float32) +
                (1 - mask_3ch) * frame.astype(np.float32)
            ).astype(np.uint8)

            return result

        except Exception as e:
            logger.debug(f"Warp failed: {e}, falling back to full swap")
            return None  # Signal caller to do full swap

    def _calculate_mouth_openness(self, landmarks_106: np.ndarray) -> float:
        """
        Calculate mouth openness ratio from 106-point landmarks.

        Returns ratio of inner mouth area to outer mouth area.
        Higher = more open (talking, yawning).
        """
        try:
            outer_mouth = landmarks_106[OUTER_MOUTH_INDICES].astype(np.int32)
            inner_mouth = landmarks_106[INNER_MOUTH_INDICES].astype(np.int32)

            outer_area = cv2.contourArea(outer_mouth)
            inner_area = cv2.contourArea(inner_mouth)

            if outer_area < 1:
                return 0.0

            return inner_area / outer_area

        except Exception:
            return 0.0

    def _face_movement_small(self, target_face) -> bool:
        """
        Check if face moved less than threshold pixels.

        Used to determine if we can use cached swap result with affine warp.
        Large movements require full re-swap for accuracy.
        """
        if self._last_face_kps is None or not hasattr(target_face, 'kps'):
            return False

        try:
            # Calculate average keypoint movement
            movement = np.mean(np.linalg.norm(
                target_face.kps - self._last_face_kps, axis=1
            ))
            return movement < self.config.face_movement_threshold
        except Exception:
            return False

    def _preserve_inner_mouth(
        self,
        swapped: np.ndarray,
        original: np.ndarray,
        face: Any
    ) -> np.ndarray:
        """
        Preserve REAL teeth/tongue from original frame.

        This prevents "rubbery teeth" and "cursed AI teeth" artifacts
        by keeping the inner mouth from the original, only swapping
        the skin/cheeks/forehead.

        The brain focuses on eyes + jawline for identity recognition,
        so keeping the real mouth interior looks natural.
        """
        if not hasattr(face, 'landmark_2d_106') or face.landmark_2d_106 is None:
            logger.warning("Teeth preservation SKIPPED: landmark_2d_106 not available! "
                          "Check if 2d106det.onnx model loaded correctly.")
            return swapped

        try:
            landmarks_106 = face.landmark_2d_106
            if len(landmarks_106) < 88:
                return swapped

            h, w = swapped.shape[:2]

            # Get inner mouth contour (teeth/tongue area)
            inner_mouth = landmarks_106[INNER_MOUTH_INDICES].astype(np.int32)

            # Calculate mouth openness
            outer_mouth = landmarks_106[OUTER_MOUTH_INDICES].astype(np.int32)
            outer_area = cv2.contourArea(outer_mouth)
            inner_area = cv2.contourArea(inner_mouth)

            if outer_area < 1:
                return swapped

            mouth_open_ratio = inner_area / outer_area

            # Only preserve inner mouth if mouth is open enough
            # (closed mouth doesn't need preservation)
            if mouth_open_ratio < 0.05:
                return swapped

            # Create inner mouth mask
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(mask, [inner_mouth], 1.0)

            # Shrink the mask slightly to avoid edge artifacts
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.erode((mask * 255).astype(np.uint8), kernel, iterations=2)
            mask = mask.astype(np.float32) / 255.0

            # Feather the edges for smooth blending
            k = 15
            mask = cv2.GaussianBlur(mask, (k, k), 0)

            # Color correct the original mouth to match swapped face lighting
            # This prevents jarring color mismatch
            mouth_region = mask > 0.1
            if np.sum(mouth_region) > 50:
                original_corrected = self._color_correct_region(
                    swapped, original, mouth_region
                )
            else:
                original_corrected = original

            # Blend: mask * original (real teeth) + (1 - mask) * swapped
            mask_3ch = np.stack([mask] * 3, axis=-1)
            result = (
                mask_3ch * original_corrected.astype(np.float32) +
                (1 - mask_3ch) * swapped.astype(np.float32)
            ).astype(np.uint8)

            # Log teeth preservation activity (every 60 frames to avoid spam)
            if self._frame_count % 60 == 0:
                logger.info(f"[TEETH] Frame {self._frame_count}: preserved (mouth_open={mouth_open_ratio:.2f})")

            return result

        except Exception as e:
            logger.debug(f"Inner mouth preservation failed: {e}")
            return swapped

    def _color_correct_region(
        self,
        reference: np.ndarray,
        source: np.ndarray,
        region_mask: np.ndarray
    ) -> np.ndarray:
        """
        Color correct source to match reference in a specific region.

        Used to make the original mouth match the swapped face lighting.
        """
        try:
            # Convert to LAB for better color matching
            ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
            src_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)

            result_lab = src_lab.copy()

            for i in range(3):
                ref_pixels = ref_lab[:, :, i][region_mask]
                src_pixels = src_lab[:, :, i][region_mask]

                if len(ref_pixels) < 10:
                    continue

                ref_mean = np.mean(ref_pixels)
                src_mean = np.mean(src_pixels)

                # Shift source toward reference (50% strength for subtlety)
                shift = (ref_mean - src_mean) * 0.5
                result_lab[:, :, i] = np.clip(
                    result_lab[:, :, i] + shift * region_mask.astype(np.float32),
                    0, 255
                )

            return cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        except Exception:
            return source

    def cleanup(self) -> None:
        """Clean up resources."""
        self._face_analyser = None
        self._face_swapper = None
        self._source_face = None
        self._last_swapped = None
        self._last_face_kps = None
        self._last_face_bbox = None
        self._last_mouth_open_ratio = 0.0
        self._last_landmarks_106 = None
        self._initialized = False
