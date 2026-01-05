"""
GFPGAN/CodeFormer Face Enhancement Module - ONNX Optimized.

Uses ONNX Runtime with GPU acceleration for fast face enhancement.
Includes frame skipping for real-time performance.

Target: 10-15 FPS with enhancement enabled (vs 3 FPS with PyTorch).
"""

import threading
import logging
from typing import Optional
from pathlib import Path
import numpy as np
import cv2

from src.inference.session_manager import SessionManager
from src import globals

logger = logging.getLogger(__name__)

# Singleton instance
_ENHANCER = None
_LOCK = threading.Lock()

# NOTE: Frame skipping DISABLED for maximum smoothness
# User requested no caching - always fresh enhancement each frame

# Session manager (shared with other models)
_SESSION_MANAGER = None


def _get_session_manager() -> SessionManager:
    """Get or create the session manager with GPU providers."""
    global _SESSION_MANAGER

    if _SESSION_MANAGER is None:
        # Build provider list from globals (same as other models)
        providers = []
        for p in globals.execution_providers:
            if isinstance(p, tuple):
                providers.append(p)
            else:
                providers.append((p, {}))

        # Fallback to DML then CPU
        if not providers:
            providers = [
                ("DmlExecutionProvider", {}),
                ("CPUExecutionProvider", {})
            ]

        _SESSION_MANAGER = SessionManager(providers=providers)

    return _SESSION_MANAGER


class GFPGANEnhancer:
    """
    ONNX-based face enhancer using CodeFormer or GFPGAN.

    Uses GPU acceleration via ONNX Runtime for 3-5x speedup over PyTorch.
    """

    def __init__(self, input_size: int = 512):
        """
        Initialize ONNX face enhancer.

        Args:
            input_size: Model input size (512 for CodeFormer/GFPGAN)
        """
        self.input_size = input_size
        self.session_id = "face_enhancer"
        self._initialized = False
        self._input_names = []
        self._output_names = []
        self._model_type = None  # 'codeformer' or 'gfpgan'

    def initialize(self) -> bool:
        """
        Load enhancement model via ONNX Runtime.

        Tries models in order of speed preference:
        1. CodeFormer FP16 (fastest)
        2. GFPGAN 1.4 ONNX
        3. CodeFormer (full precision)

        Returns:
            True if successful, False otherwise.
        """
        if self._initialized:
            return True

        try:
            session_manager = _get_session_manager()

            # Model paths in priority order (fastest first based on benchmarks)
            # GFPGAN ONNX: ~93ms, CodeFormer FP16: ~340ms on DML
            model_options = [
                (Path('models/enhancement/gfpgan_1.4.onnx'), 'gfpgan'),
                (Path('models/enhancement/codeformer_fp16.onnx'), 'codeformer'),
                (Path('models/enhancement/codeformer.onnx'), 'codeformer'),
            ]

            model_path = None
            model_type = None

            for path, mtype in model_options:
                if path.exists():
                    model_path = path
                    model_type = mtype
                    break

            if model_path is None:
                logger.error("No enhancement model found. Expected one of:")
                for path, _ in model_options:
                    logger.error(f"  - {path}")
                return False

            logger.info(f"Loading {model_type} enhancement model: {model_path.name}")

            # Load via session manager (handles GPU configuration)
            session = session_manager.load_session(model_path, self.session_id)
            if session is None:
                logger.error("Failed to load enhancement session")
                return False

            # Get input/output info
            input_info = session_manager.get_input_info(self.session_id)
            output_info = session_manager.get_output_info(self.session_id)

            if input_info:
                self._input_names = [inp['name'] for inp in input_info]
                logger.info(f"Enhancement inputs: {[inp['name'] + str(inp['shape']) for inp in input_info]}")

            if output_info:
                self._output_names = [out['name'] for out in output_info]

            self._model_type = model_type
            self._initialized = True
            logger.info(f"ONNX {model_type} enhancer initialized (GPU accelerated)")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize ONNX enhancer: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        """Preprocess face for ONNX model input."""
        # Resize to model input size
        face_resized = cv2.resize(face, (self.input_size, self.input_size))

        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

        # Normalize to [-1, 1]
        blob = face_rgb.astype(np.float32) / 255.0
        blob = (blob - 0.5) / 0.5

        # Transpose to NCHW
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, 0)

        return blob

    def _postprocess(self, output: np.ndarray) -> np.ndarray:
        """Post-process model output to BGR image."""
        # Output is NCHW, [-1, 1] range
        if output.ndim == 4:
            output = output[0]

        # Denormalize
        output = output * 0.5 + 0.5
        output = np.clip(output * 255, 0, 255)

        # Transpose to HWC
        output = output.transpose(1, 2, 0).astype(np.uint8)

        # Convert RGB to BGR
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return output

    def enhance(self, face_img: np.ndarray, fidelity_weight: float = 0.5) -> Optional[np.ndarray]:
        """
        Enhance a face image.

        Args:
            face_img: BGR face image (any size)
            fidelity_weight: 0-1, higher = more faithful to input (CodeFormer only)

        Returns:
            Enhanced BGR image (input_size x input_size) or None if failed.
        """
        if not self._initialized:
            if not self.initialize():
                return None

        try:
            session_manager = _get_session_manager()

            # Preprocess
            input_blob = self._preprocess(face_img)

            # Build inputs dict
            inputs = {self._input_names[0]: input_blob}

            # CodeFormer takes fidelity weight as second input
            if self._model_type == 'codeformer' and len(self._input_names) > 1:
                # Note: CodeFormer expects double (float64) for weight
                weight = np.array([[fidelity_weight]], dtype=np.float64)
                inputs[self._input_names[1]] = weight

            # Run inference
            outputs = session_manager.run(self.session_id, inputs)

            if outputs is None or len(outputs) == 0:
                return None

            # Post-process
            enhanced = self._postprocess(outputs[0])

            return enhanced

        except Exception as e:
            logger.warning(f"Enhancement failed: {e}")
            return None

    def enhance_region(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        padding: float = 0.25  # Reduced from 0.3 for speed
    ) -> np.ndarray:
        """
        Enhance face region in a frame.

        Args:
            frame: Full BGR frame
            bbox: Face bounding box [x1, y1, x2, y2]
            padding: Padding around bbox (0.25 = 25% extra on each side)

        Returns:
            Frame with enhanced face region.
        """
        if not self._initialized:
            if not self.initialize():
                return frame

        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox.astype(int)

            # Add padding
            bw, bh = x2 - x1, y2 - y1
            pad_x = int(bw * padding)
            pad_y = int(bh * padding)

            # Expanded region with bounds check
            ex1 = max(0, x1 - pad_x)
            ey1 = max(0, y1 - pad_y)
            ex2 = min(w, x2 + pad_x)
            ey2 = min(h, y2 + pad_y)

            region_w, region_h = ex2 - ex1, ey2 - ey1
            if region_w <= 0 or region_h <= 0:
                return frame

            # Extract face region
            face_region = frame[ey1:ey2, ex1:ex2]

            if face_region.size == 0:
                return frame

            # Enhance
            enhanced = self.enhance(face_region)

            if enhanced is None:
                return frame

            # Resize back to original region size
            enhanced = cv2.resize(enhanced, (region_w, region_h))

            # Create smooth blend mask (smaller margin for speed)
            mask = np.zeros((region_h, region_w), dtype=np.float32)
            margin = min(15, min(mask.shape) // 5)
            if margin > 0:
                mask[margin:-margin, margin:-margin] = 1.0
                # Single blur pass (faster than multiple)
                blur_size = margin * 2 + 1
                mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
            else:
                mask[:] = 1.0

            mask = mask[:, :, np.newaxis]

            # Blend enhanced with original
            result = frame.copy()
            blended = (mask * enhanced.astype(np.float32) +
                      (1 - mask) * face_region.astype(np.float32))
            result[ey1:ey2, ex1:ex2] = np.clip(blended, 0, 255).astype(np.uint8)

            return result

        except Exception as e:
            logger.warning(f"Region enhancement failed: {e}")
            return frame

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def model_type(self) -> Optional[str]:
        return self._model_type


def get_enhancer() -> Optional[GFPGANEnhancer]:
    """
    Get or create the global enhancer instance.

    Returns:
        GFPGANEnhancer instance or None if unavailable.
    """
    global _ENHANCER

    with _LOCK:
        if _ENHANCER is None:
            _ENHANCER = GFPGANEnhancer()
            if not _ENHANCER.initialize():
                _ENHANCER = None

    return _ENHANCER


def enhance_face(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """
    Enhance a face in a frame - NO CACHING for maximum smoothness.

    Always runs fresh enhancement every frame.

    Args:
        frame: Full BGR frame
        bbox: Face bounding box [x1, y1, x2, y2]

    Returns:
        Frame with enhanced face.
    """
    enhancer = get_enhancer()
    if enhancer is None:
        return frame

    # ALWAYS run fresh enhancement - NO CACHING for maximum smoothness
    return enhancer.enhance_region(frame, bbox)


def clear_enhancer():
    """Clear the cached enhancer."""
    global _ENHANCER

    with _LOCK:
        _ENHANCER = None
        logger.info("Enhancer cleared")
