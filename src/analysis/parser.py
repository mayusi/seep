"""
BiSeNet face parsing.

Semantic segmentation of face regions (skin, eyes, nose, lips, etc.)
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
import logging
from enum import IntEnum

from ..detection.retinaface import DetectedFace

logger = logging.getLogger(__name__)


class FaceRegion(IntEnum):
    """Face parsing region labels."""
    BACKGROUND = 0
    SKIN = 1
    LEFT_BROW = 2
    RIGHT_BROW = 3
    LEFT_EYE = 4
    RIGHT_EYE = 5
    EYE_GLASSES = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    EARRING = 9
    NOSE = 10
    MOUTH = 11
    UPPER_LIP = 12
    LOWER_LIP = 13
    NECK = 14
    NECKLACE = 15
    CLOTH = 16
    HAIR = 17
    HAT = 18


# Region groups for convenience
FACE_SKIN_REGIONS = [FaceRegion.SKIN, FaceRegion.NOSE]
FACE_FEATURES_REGIONS = [
    FaceRegion.LEFT_BROW, FaceRegion.RIGHT_BROW,
    FaceRegion.LEFT_EYE, FaceRegion.RIGHT_EYE,
    FaceRegion.NOSE, FaceRegion.MOUTH,
    FaceRegion.UPPER_LIP, FaceRegion.LOWER_LIP
]
OCCLUSION_REGIONS = [
    FaceRegion.EYE_GLASSES, FaceRegion.HAT,
    FaceRegion.HAIR, FaceRegion.EARRING, FaceRegion.NECKLACE
]
SWAP_REGIONS = [
    FaceRegion.SKIN, FaceRegion.LEFT_BROW, FaceRegion.RIGHT_BROW,
    FaceRegion.LEFT_EYE, FaceRegion.RIGHT_EYE, FaceRegion.NOSE,
    FaceRegion.MOUTH, FaceRegion.UPPER_LIP, FaceRegion.LOWER_LIP
]


class FaceParser:
    """
    BiSeNet face parser for semantic segmentation.

    Segments face into 19 regions for precise masking and occlusion handling.
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        input_size: int = 512
    ):
        """
        Initialize face parser.

        Args:
            model_path: Path to bisenet.onnx model
            session_manager: SessionManager instance
            input_size: Model input size
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.input_size = input_size
        self.session_id = "bisenet"
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the parser by loading the model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load BiSeNet model")
            return False

        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_name = input_info[0]['name']
            logger.info(f"BiSeNet input: {input_info[0]}")

        self._initialized = True
        logger.info("BiSeNet face parser initialized")
        return True

    def parse(
        self,
        image: np.ndarray,
        face: Optional[DetectedFace] = None
    ) -> Optional[np.ndarray]:
        """
        Parse face regions in image.

        Args:
            image: BGR image array
            face: Optional face to focus on (uses full image if None)

        Returns:
            Segmentation mask (H, W) with region labels
        """
        if not self._initialized:
            logger.warning("Face parser not initialized")
            return None

        try:
            # Crop to face region if provided
            if face is not None:
                crop, crop_info = self._crop_face_region(image, face)
            else:
                crop = image
                crop_info = None

            # Preprocess
            input_blob = self._preprocess(crop)

            # Run inference
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_name: input_blob}
            )

            if outputs is None:
                return None

            # Post-process
            parsing = self._postprocess(outputs[0], crop.shape[:2])

            # Map back to original image if cropped
            if crop_info is not None:
                parsing = self._uncrop_parsing(parsing, crop_info, image.shape[:2])

            return parsing

        except Exception as e:
            logger.error(f"Face parsing failed: {e}", exc_info=True)
            return None

    def get_region_mask(
        self,
        parsing: np.ndarray,
        regions: List[FaceRegion]
    ) -> np.ndarray:
        """
        Get binary mask for specific regions.

        Args:
            parsing: Segmentation mask from parse()
            regions: List of regions to include

        Returns:
            Binary mask (0 or 255)
        """
        mask = np.zeros(parsing.shape, dtype=np.uint8)
        for region in regions:
            mask[parsing == region] = 255
        return mask

    def get_swap_mask(self, parsing: np.ndarray) -> np.ndarray:
        """
        Get mask of regions to swap (face without occlusions).

        Args:
            parsing: Segmentation mask

        Returns:
            Binary swap mask
        """
        return self.get_region_mask(parsing, SWAP_REGIONS)

    def get_occlusion_mask(self, parsing: np.ndarray) -> np.ndarray:
        """
        Get mask of occluding regions (glasses, hair, etc.)

        Args:
            parsing: Segmentation mask

        Returns:
            Binary occlusion mask
        """
        return self.get_region_mask(parsing, OCCLUSION_REGIONS)

    def get_skin_mask(self, parsing: np.ndarray) -> np.ndarray:
        """
        Get mask of skin regions.

        Args:
            parsing: Segmentation mask

        Returns:
            Binary skin mask
        """
        return self.get_region_mask(parsing, FACE_SKIN_REGIONS)

    def create_smooth_mask(
        self,
        mask: np.ndarray,
        blur_size: int = 5,
        erode_size: int = 3
    ) -> np.ndarray:
        """
        Create smoothed mask with soft edges.

        Args:
            mask: Binary mask
            blur_size: Gaussian blur kernel size
            erode_size: Erosion kernel size

        Returns:
            Smoothed mask (0-255)
        """
        # Erode slightly to avoid edge artifacts
        if erode_size > 0:
            kernel = np.ones((erode_size, erode_size), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)

        # Gaussian blur for soft edges
        if blur_size > 0:
            if blur_size % 2 == 0:
                blur_size += 1
            mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

        return mask

    def _crop_face_region(
        self,
        image: np.ndarray,
        face: DetectedFace
    ) -> tuple:
        """Crop image to face region with padding."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = face.bbox.astype(int)

        # Add padding (50% on each side for context)
        face_w, face_h = x2 - x1, y2 - y1
        pad_w = int(face_w * 0.5)
        pad_h = int(face_h * 0.5)

        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)

        crop = image[y1:y2, x1:x2]

        crop_info = {
            'x1': x1, 'y1': y1,
            'x2': x2, 'y2': y2,
            'orig_h': h, 'orig_w': w
        }

        return crop, crop_info

    def _uncrop_parsing(
        self,
        parsing: np.ndarray,
        crop_info: dict,
        orig_shape: tuple
    ) -> np.ndarray:
        """Map cropped parsing back to original image size."""
        full_parsing = np.zeros(orig_shape, dtype=parsing.dtype)

        # Resize parsing to crop size
        crop_h = crop_info['y2'] - crop_info['y1']
        crop_w = crop_info['x2'] - crop_info['x1']
        parsing_resized = cv2.resize(
            parsing, (crop_w, crop_h),
            interpolation=cv2.INTER_NEAREST
        )

        # Place in full image
        full_parsing[
            crop_info['y1']:crop_info['y2'],
            crop_info['x1']:crop_info['x2']
        ] = parsing_resized

        return full_parsing

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for inference."""
        # Resize to input size
        resized = cv2.resize(image, (self.input_size, self.input_size))

        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize
        blob = rgb.astype(np.float32)
        blob = (blob - 127.5) / 127.5

        # Transpose to CHW and add batch
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, 0)

        return blob

    def _postprocess(
        self,
        output: np.ndarray,
        target_size: tuple
    ) -> np.ndarray:
        """
        Post-process model output.

        Args:
            output: Model output (1, C, H, W)
            target_size: (height, width) to resize to

        Returns:
            Segmentation mask with class labels
        """
        # Get class predictions
        if output.ndim == 4:
            parsing = output[0].argmax(axis=0)
        else:
            parsing = output.argmax(axis=0)

        # Resize to target size
        parsing = cv2.resize(
            parsing.astype(np.uint8),
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_NEAREST
        )

        return parsing

    def visualize(
        self,
        image: np.ndarray,
        parsing: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Visualize parsing overlay on image.

        Args:
            image: BGR image
            parsing: Segmentation mask
            alpha: Overlay transparency

        Returns:
            Visualization image
        """
        # Color palette for regions
        colors = np.array([
            [0, 0, 0],       # background
            [255, 200, 200], # skin
            [180, 120, 80],  # left_brow
            [180, 120, 80],  # right_brow
            [60, 200, 200],  # left_eye
            [60, 200, 200],  # right_eye
            [80, 80, 80],    # glasses
            [255, 220, 180], # left_ear
            [255, 220, 180], # right_ear
            [200, 200, 0],   # earring
            [255, 180, 180], # nose
            [200, 100, 100], # mouth
            [200, 80, 80],   # upper_lip
            [200, 80, 80],   # lower_lip
            [255, 220, 200], # neck
            [200, 200, 0],   # necklace
            [100, 100, 200], # cloth
            [100, 50, 30],   # hair
            [150, 150, 150], # hat
        ], dtype=np.uint8)

        # Create colored parsing
        parsing_vis = colors[parsing]

        # Blend with original
        result = cv2.addWeighted(image, 1 - alpha, parsing_vis, alpha, 0)

        return result

    @property
    def is_initialized(self) -> bool:
        """Check if parser is initialized."""
        return self._initialized
