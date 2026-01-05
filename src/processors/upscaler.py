"""
Real-ESRGAN face/image upscaler.

Upscales low-resolution swap output to high-resolution.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class FaceUpscaler:
    """
    Real-ESRGAN based upscaler for face images.

    Upscales 128x128 swap output to 512x512 for better quality.
    Can also upscale full frames.
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        scale_factor: int = 4
    ):
        """
        Initialize upscaler.

        Args:
            model_path: Path to Real-ESRGAN ONNX model
            session_manager: SessionManager instance
            scale_factor: Upscale factor (typically 4)
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.scale_factor = scale_factor
        self.session_id = "realesrgan"
        self._initialized = False
        self._input_names = []
        self._output_names = []
        self._tile_size = 128  # Process in tiles to save VRAM
        self._tile_pad = 10    # Padding to avoid edge artifacts

    def initialize(self) -> bool:
        """Initialize the upscaler by loading model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load Real-ESRGAN model")
            return False

        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_names = [inp['name'] for inp in input_info]
            logger.info(f"Real-ESRGAN inputs: {input_info}")

        output_info = self.session_manager.get_output_info(self.session_id)
        if output_info:
            self._output_names = [out['name'] for out in output_info]

        self._initialized = True
        logger.info(f"Real-ESRGAN upscaler initialized (scale: {self.scale_factor}x)")
        return True

    def upscale(
        self,
        image: np.ndarray,
        tile_mode: bool = False
    ) -> np.ndarray:
        """
        Upscale an image.

        Args:
            image: BGR image (any size)
            tile_mode: Use tiled processing for large images

        Returns:
            Upscaled BGR image
        """
        if not self._initialized:
            logger.warning("Upscaler not initialized")
            return cv2.resize(
                image,
                (image.shape[1] * self.scale_factor, image.shape[0] * self.scale_factor),
                interpolation=cv2.INTER_LANCZOS4
            )

        try:
            h, w = image.shape[:2]

            # For small images, process directly
            if not tile_mode or (h <= self._tile_size and w <= self._tile_size):
                return self._upscale_direct(image)
            else:
                return self._upscale_tiled(image)

        except Exception as e:
            logger.error(f"Upscale failed: {e}", exc_info=True)
            # Fallback to bicubic
            return cv2.resize(
                image,
                (image.shape[1] * self.scale_factor, image.shape[0] * self.scale_factor),
                interpolation=cv2.INTER_LANCZOS4
            )

    def _upscale_direct(self, image: np.ndarray) -> np.ndarray:
        """Upscale image directly (for small images)."""
        # Preprocess
        input_blob = self._preprocess(image)

        # Run inference
        outputs = self.session_manager.run(
            self.session_id,
            {self._input_names[0]: input_blob}
        )

        if outputs is None:
            raise RuntimeError("Inference failed")

        # Post-process
        upscaled = self._postprocess(outputs[0])

        return upscaled

    def _upscale_tiled(self, image: np.ndarray) -> np.ndarray:
        """
        Upscale image using tiled processing.

        Processes image in tiles to handle large images without
        running out of VRAM.
        """
        h, w = image.shape[:2]
        tile_size = self._tile_size
        tile_pad = self._tile_pad

        # Calculate output size
        out_h = h * self.scale_factor
        out_w = w * self.scale_factor
        output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        # Process tiles
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                # Calculate tile boundaries with padding
                y1 = max(0, y - tile_pad)
                y2 = min(h, y + tile_size + tile_pad)
                x1 = max(0, x - tile_pad)
                x2 = min(w, x + tile_size + tile_pad)

                # Extract tile
                tile = image[y1:y2, x1:x2]

                # Upscale tile
                tile_upscaled = self._upscale_direct(tile)

                # Calculate output coordinates (accounting for padding)
                out_y1 = y * self.scale_factor
                out_y2 = min(out_h, (y + tile_size) * self.scale_factor)
                out_x1 = x * self.scale_factor
                out_x2 = min(out_w, (x + tile_size) * self.scale_factor)

                # Calculate source coordinates (removing padding from upscaled tile)
                src_y1 = (y - y1) * self.scale_factor
                src_y2 = src_y1 + (out_y2 - out_y1)
                src_x1 = (x - x1) * self.scale_factor
                src_x2 = src_x1 + (out_x2 - out_x1)

                # Copy to output
                output[out_y1:out_y2, out_x1:out_x2] = tile_upscaled[src_y1:src_y2, src_x1:src_x2]

        return output

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input."""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        blob = image_rgb.astype(np.float32) / 255.0

        # Transpose to NCHW
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, 0)

        return blob

    def _postprocess(self, output: np.ndarray) -> np.ndarray:
        """Post-process model output to BGR image."""
        # Output is NCHW, [0, 1] range
        if output.ndim == 4:
            output = output[0]

        # Clip and scale to [0, 255]
        output = np.clip(output * 255, 0, 255)

        # Transpose to HWC
        output = output.transpose(1, 2, 0).astype(np.uint8)

        # Convert RGB to BGR
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return output

    def upscale_face_region(
        self,
        frame: np.ndarray,
        face_bbox: np.ndarray,
        margin: float = 0.3
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        """
        Upscale only the face region in a frame.

        Args:
            frame: Full BGR frame
            face_bbox: Face bounding box [x1, y1, x2, y2]
            margin: Margin around face as fraction of face size

        Returns:
            Tuple of (upscaled_region, upscale_mask, region_coords)
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_bbox.astype(int)

        # Add margin
        face_w = x2 - x1
        face_h = y2 - y1
        margin_x = int(face_w * margin)
        margin_y = int(face_h * margin)

        # Expand bbox with margin
        rx1 = max(0, x1 - margin_x)
        ry1 = max(0, y1 - margin_y)
        rx2 = min(w, x2 + margin_x)
        ry2 = min(h, y2 + margin_y)

        # Extract region
        region = frame[ry1:ry2, rx1:rx2]

        # Upscale
        upscaled = self.upscale(region)

        # Create mask for blending
        mask = np.ones((upscaled.shape[0], upscaled.shape[1]), dtype=np.float32)

        # Feather edges
        feather = 20
        mask[:feather, :] = np.linspace(0, 1, feather)[:, np.newaxis]
        mask[-feather:, :] = np.linspace(1, 0, feather)[:, np.newaxis]
        mask[:, :feather] *= np.linspace(0, 1, feather)[np.newaxis, :]
        mask[:, -feather:] *= np.linspace(1, 0, feather)[np.newaxis, :]

        return upscaled, mask, (rx1, ry1, rx2, ry2)

    @property
    def is_initialized(self) -> bool:
        return self._initialized


class BackgroundUpscaler:
    """
    Upscaler for background/full frame processing.

    Uses a lighter model or lower quality for performance.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        session_manager=None
    ):
        """
        Initialize background upscaler.

        Can work without model (uses OpenCV interpolation).
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self._use_model = model_path is not None and session_manager is not None

    def upscale(
        self,
        image: np.ndarray,
        scale_factor: float = 2.0
    ) -> np.ndarray:
        """
        Upscale image with focus on speed.

        Args:
            image: BGR image
            scale_factor: Upscale factor

        Returns:
            Upscaled image
        """
        # For now, use high-quality OpenCV interpolation
        # Can be replaced with model-based upscaling if needed
        h, w = image.shape[:2]
        new_h = int(h * scale_factor)
        new_w = int(w * scale_factor)

        return cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LANCZOS4
        )
