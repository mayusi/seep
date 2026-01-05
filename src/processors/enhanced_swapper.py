"""
Enhanced face swapper with Laplacian blending and face parsing.

Integrates:
- Laplacian pyramid blending for seamless edges
- BiSeNet face parsing for occlusion handling (glasses, hair)
- LAB color matching for skin tone consistency
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Any, Tuple
import logging
import threading

from src.processors.blender import FaceBlender
from src.inference.session_manager import SessionManager
from src import globals

logger = logging.getLogger(__name__)

# Singleton instances
_ENHANCED_SWAPPER = None
_LOCK = threading.Lock()


class EnhancedFaceSwapper:
    """
    Enhanced face swapper with advanced blending and occlusion handling.

    Features:
    - Laplacian pyramid blending (10-20ms, much better than alpha)
    - Face parsing for glasses/hair preservation
    - LAB color space matching
    """

    def __init__(self):
        self._blender = FaceBlender(
            blend_method="laplacian",
            color_correction=True,
            feather_amount=15,
            color_strength=0.8
        )
        self._parser = None
        self._parser_initialized = False
        self._session_manager = None

        # NOTE: Caching DISABLED for maximum smoothness
        # Always fresh parsing each frame

    def _ensure_parser(self) -> bool:
        """Initialize face parser if available."""
        if self._parser_initialized:
            return self._parser is not None

        self._parser_initialized = True

        try:
            # Check if bisenet model exists
            parser_path = Path("models/parsing/bisenet.onnx")
            if not parser_path.exists():
                logger.info("BiSeNet not found, skipping face parsing")
                return False

            # Create session manager with GPU
            if self._session_manager is None:
                providers = []
                for p in globals.execution_providers:
                    if isinstance(p, tuple):
                        providers.append(p)
                    else:
                        providers.append((p, {}))

                if not providers:
                    providers = [
                        ("DmlExecutionProvider", {}),
                        ("CPUExecutionProvider", {})
                    ]

                self._session_manager = SessionManager(providers=providers)

            # Import and create parser
            from src.analysis.parser import FaceParser
            self._parser = FaceParser(
                model_path=parser_path,
                session_manager=self._session_manager,
                input_size=512
            )

            if not self._parser.initialize():
                logger.warning("Failed to initialize face parser")
                self._parser = None
                return False

            logger.info("Face parser initialized for occlusion handling")
            return True

        except Exception as e:
            logger.warning(f"Could not initialize face parser: {e}")
            self._parser = None
            return False

    def swap_with_blending(
        self,
        frame: np.ndarray,
        swapped_face: np.ndarray,
        inverse_matrix: np.ndarray,
        target_face: Any,
        use_parsing: bool = True
    ) -> np.ndarray:
        """
        Blend swapped face back into frame with Laplacian blending.

        Args:
            frame: Original BGR frame
            swapped_face: Swapped face (aligned, e.g. 128x128)
            inverse_matrix: Inverse affine transform matrix
            target_face: Target face object (for bbox/landmarks)
            use_parsing: Whether to use face parsing for occlusion

        Returns:
            Frame with seamlessly blended face
        """
        try:
            h, w = frame.shape[:2]
            face_h, face_w = swapped_face.shape[:2]

            # Warp swapped face back to frame space
            face_warped = cv2.warpAffine(
                swapped_face, inverse_matrix, (w, h),
                borderMode=cv2.BORDER_REPLICATE
            )

            # Create elliptical base mask
            mask = np.zeros((face_h, face_w), dtype=np.float32)
            center = (face_w // 2, face_h // 2)
            axes = (int(face_w * 0.42), int(face_h * 0.48))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

            # Get occlusion mask if parsing available
            occlusion_mask = None
            if use_parsing and self._ensure_parser() and self._parser is not None:
                occlusion_mask = self._get_occlusion_mask(frame, target_face)

            # Warp mask to frame space
            mask_warped = cv2.warpAffine(
                mask, inverse_matrix, (w, h),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            # Apply occlusion mask if available
            if occlusion_mask is not None:
                # Invert occlusion (1 where we CAN swap)
                occlusion_float = occlusion_mask.astype(np.float32) / 255.0
                non_occluded = 1.0 - occlusion_float
                mask_warped = mask_warped * non_occluded

            # Convert mask to uint8 for blender
            mask_uint8 = (mask_warped * 255).astype(np.uint8)

            # Find center for potential fallback
            mask_indices = np.where(mask_uint8 > 20)
            if len(mask_indices[0]) == 0:
                return frame

            center_y = int(np.mean(mask_indices[0]))
            center_x = int(np.mean(mask_indices[1]))

            # Use Laplacian pyramid blending
            result = self._blender.blend(
                target_frame=frame,
                swapped_face=face_warped,
                face_mask=mask_uint8,
                face_center=(center_x, center_y),
                occlusion_mask=None  # Already applied above
            )

            return result

        except Exception as e:
            logger.warning(f"Enhanced blending failed: {e}")
            return frame

    def _get_occlusion_mask(
        self,
        frame: np.ndarray,
        target_face: Any
    ) -> Optional[np.ndarray]:
        """
        Get occlusion mask (glasses, hair, etc.) from face parsing.

        Always fresh parsing - NO CACHING for maximum smoothness.

        Args:
            frame: BGR frame
            target_face: Face object with bbox

        Returns:
            Occlusion mask (255 where occluded) or None
        """
        if self._parser is None:
            return None

        try:
            # Create a simple DetectedFace-like object for parser
            class SimpleFace:
                def __init__(self, bbox, kps):
                    self.bbox = bbox
                    self.kps = kps

            simple_face = SimpleFace(target_face.bbox, target_face.kps)

            # Parse face - ALWAYS FRESH, no caching
            parsing = self._parser.parse(frame, simple_face)
            if parsing is None:
                return None

            # Get occlusion regions (glasses, hair, hat)
            occlusion_mask = self._parser.get_occlusion_mask(parsing)

            # Smooth the mask for better blending
            occlusion_mask = self._parser.create_smooth_mask(
                occlusion_mask,
                blur_size=7,
                erode_size=0
            )

            return occlusion_mask

        except Exception as e:
            logger.debug(f"Occlusion mask failed: {e}")
            return None

    @property
    def has_parser(self) -> bool:
        """Check if face parser is available."""
        self._ensure_parser()
        return self._parser is not None


def get_enhanced_swapper() -> EnhancedFaceSwapper:
    """Get or create the global enhanced swapper instance."""
    global _ENHANCED_SWAPPER

    with _LOCK:
        if _ENHANCED_SWAPPER is None:
            _ENHANCED_SWAPPER = EnhancedFaceSwapper()

    return _ENHANCED_SWAPPER


def enhanced_swap(
    swapper,
    img: np.ndarray,
    target_face: Any,
    source_face: Any,
    use_enhanced_blending: bool = True
) -> np.ndarray:
    """
    Swap face with enhanced blending.

    Drop-in replacement for swapper.get() with better blending.

    Args:
        swapper: INSwapper instance
        img: BGR frame
        target_face: Target face to replace
        source_face: Source face to use
        use_enhanced_blending: Use Laplacian + parsing (True) or basic (False)

    Returns:
        Frame with swapped face
    """
    if not use_enhanced_blending:
        # Fall back to original blending
        return swapper.get(img, target_face, source_face, paste_back=True)

    try:
        from src.core.insightface_compat import norm_crop

        # Get landmarks
        if not hasattr(target_face, 'kps') or target_face.kps is None:
            return swapper.get(img, target_face, source_face, paste_back=True)

        kps = target_face.kps.astype(np.float32)
        if kps.ndim == 1:
            kps = kps.reshape(-1, 2)
        if kps.shape[0] != 5:
            return swapper.get(img, target_face, source_face, paste_back=True)

        # Get aligned face and transform matrix
        input_size = 128  # inswapper input size
        aimg, M = norm_crop(img, kps, input_size)

        # Create input blob
        blob = cv2.dnn.blobFromImage(
            aimg, 1.0 / 255.0, (input_size, input_size),
            (0, 0, 0), swapRB=True
        )

        # Get source embedding
        if hasattr(source_face, 'normed_embedding'):
            latent = source_face.normed_embedding.reshape((1, -1)).astype(np.float32)
        elif hasattr(source_face, 'embedding'):
            emb = source_face.embedding.reshape((1, -1))
            latent = (emb / np.linalg.norm(emb)).astype(np.float32)
        else:
            return swapper.get(img, target_face, source_face, paste_back=True)

        # Apply emap if available
        if hasattr(swapper, 'emap') and swapper.emap is not None:
            latent = np.dot(latent, swapper.emap)
            latent /= np.linalg.norm(latent)

        # Run inference to get swapped face
        pred = swapper.session.run(
            swapper.output_names,
            {swapper.input_names[0]: blob, swapper.input_names[1]: latent}
        )[0]

        # Process output
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        swapped_face = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

        # Get inverse transform
        IM = cv2.invertAffineTransform(M)

        # Use enhanced blending
        enhanced = get_enhanced_swapper()
        result = enhanced.swap_with_blending(
            frame=img,
            swapped_face=swapped_face,
            inverse_matrix=IM,
            target_face=target_face,
            use_parsing=enhanced.has_parser
        )

        return result

    except Exception as e:
        logger.warning(f"Enhanced swap failed, using fallback: {e}")
        return swapper.get(img, target_face, source_face, paste_back=True)
