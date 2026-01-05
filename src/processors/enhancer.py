"""
Face enhancement with CodeFormer and GFPGAN.

Restores facial details lost in low-resolution face swap.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging
from skimage import transform as trans

logger = logging.getLogger(__name__)

# Standard face alignment template (512x512)
FACE_TEMPLATE_512 = np.array([
    [192.98138, 239.94708],  # left eye
    [318.90277, 240.1936],   # right eye
    [256.63416, 314.01935],  # nose
    [201.26117, 371.41043],  # left mouth
    [313.08905, 371.15118],  # right mouth
], dtype=np.float32)


class FaceEnhancer:
    """
    Face enhancement using CodeFormer or GFPGAN.

    Restores:
    - Fine facial details
    - Skin texture
    - Eye clarity
    - Teeth/lip definition
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        model_type: str = "codeformer",  # or "gfpgan"
        input_size: int = 512
    ):
        """
        Initialize face enhancer.

        Args:
            model_path: Path to enhancement model
            session_manager: SessionManager instance
            model_type: "codeformer" or "gfpgan"
            input_size: Model input size
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.model_type = model_type
        self.input_size = input_size
        self.session_id = f"enhancer_{model_type}"
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the enhancer by loading model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error(f"Failed to load {self.model_type} model")
            return False

        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_names = [inp['name'] for inp in input_info]
            logger.info(f"{self.model_type} inputs: {input_info}")

        output_info = self.session_manager.get_output_info(self.session_id)
        if output_info:
            self._output_names = [out['name'] for out in output_info]

        self._initialized = True
        logger.info(f"{self.model_type} face enhancer initialized")
        return True

    def enhance(
        self,
        face: np.ndarray,
        fidelity_weight: float = 0.5
    ) -> np.ndarray:
        """
        Enhance a face image.

        Args:
            face: BGR face image (any size)
            fidelity_weight: 0-1, higher = more faithful to input

        Returns:
            Enhanced face (input_size x input_size)
        """
        if not self._initialized:
            logger.warning("Enhancer not initialized")
            return face

        try:
            # Resize to input size
            face_resized = cv2.resize(face, (self.input_size, self.input_size))

            # Preprocess
            input_blob = self._preprocess(face_resized)

            # Run inference
            if self.model_type == "codeformer":
                outputs = self._run_codeformer(input_blob, fidelity_weight)
            else:
                outputs = self._run_gfpgan(input_blob)

            if outputs is None:
                return face_resized

            # Post-process
            enhanced = self._postprocess(outputs)

            # Apply fidelity blending (for non-codeformer or additional control)
            if fidelity_weight > 0:
                enhanced = cv2.addWeighted(
                    enhanced, 1.0 - fidelity_weight * 0.5,
                    face_resized, fidelity_weight * 0.5,
                    0
                )

            return enhanced

        except Exception as e:
            logger.error(f"Enhancement failed: {e}", exc_info=True)
            return face

    def enhance_in_frame(
        self,
        frame: np.ndarray,
        face,
        fidelity_weight: float = 0.5
    ) -> np.ndarray:
        """
        Enhance face in place within frame.

        Args:
            frame: Full BGR frame
            face: DetectedFace with landmarks
            fidelity_weight: Enhancement strength

        Returns:
            Frame with enhanced face
        """
        if not self._initialized:
            return frame

        try:
            landmarks = face.kps.astype(np.float32)

            # Align face to template
            M = self._get_affine_matrix(landmarks)
            aligned = cv2.warpAffine(
                frame, M,
                (self.input_size, self.input_size),
                borderValue=(135, 133, 132)
            )

            # Enhance
            enhanced = self.enhance(aligned, fidelity_weight)

            # Paste back
            result = self._paste_back(frame, enhanced, M)

            return result

        except Exception as e:
            logger.error(f"In-frame enhancement failed: {e}")
            return frame

    def _get_affine_matrix(self, landmarks: np.ndarray) -> np.ndarray:
        """Get affine transform matrix for alignment."""
        tform = trans.SimilarityTransform()
        try:
            tform = trans.SimilarityTransform.from_estimate(landmarks, FACE_TEMPLATE_512 / (512 / self.input_size))
        except AttributeError:
            tform.estimate(landmarks, FACE_TEMPLATE_512 / (512 / self.input_size))
        return tform.params[0:2, :]

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        """Preprocess face for model input."""
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Normalize to [-1, 1]
        blob = face_rgb.astype(np.float32) / 255.0
        blob = (blob - 0.5) / 0.5

        # Transpose to NCHW
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, 0)

        return blob

    def _run_codeformer(
        self,
        input_blob: np.ndarray,
        fidelity_weight: float
    ) -> Optional[np.ndarray]:
        """Run CodeFormer inference."""
        try:
            # CodeFormer takes image and weight as inputs
            weight = np.array([[fidelity_weight]], dtype=np.float32)

            inputs = {self._input_names[0]: input_blob}
            if len(self._input_names) > 1:
                inputs[self._input_names[1]] = weight

            outputs = self.session_manager.run(self.session_id, inputs)
            return outputs[0] if outputs else None

        except Exception as e:
            logger.error(f"CodeFormer inference failed: {e}")
            return None

    def _run_gfpgan(self, input_blob: np.ndarray) -> Optional[np.ndarray]:
        """Run GFPGAN inference."""
        try:
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_names[0]: input_blob}
            )
            return outputs[0] if outputs else None

        except Exception as e:
            logger.error(f"GFPGAN inference failed: {e}")
            return None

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

    def _paste_back(
        self,
        frame: np.ndarray,
        enhanced: np.ndarray,
        M: np.ndarray
    ) -> np.ndarray:
        """Paste enhanced face back into frame."""
        h, w = frame.shape[:2]
        result = frame.copy()

        # Inverse transform
        IM = cv2.invertAffineTransform(M)

        # Create mask
        mask = np.ones((self.input_size, self.input_size), dtype=np.float32)

        # Erode and blur mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)

        # Warp back
        enhanced_warped = cv2.warpAffine(
            enhanced, IM, (w, h),
            borderMode=cv2.BORDER_REPLICATE  # Use edge pixels, not black
        )
        mask_warped = cv2.warpAffine(
            mask, IM, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0  # Mask uses 0 outside face region
        )

        # Blend
        mask_3ch = np.stack([mask_warped] * 3, axis=-1)
        result = (
            mask_3ch * enhanced_warped.astype(np.float32) +
            (1 - mask_3ch) * result.astype(np.float32)
        ).astype(np.uint8)

        return result

    @property
    def is_initialized(self) -> bool:
        return self._initialized
