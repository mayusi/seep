"""
InsightFace compatibility layer.

This module provides the core insightface functionality needed for face swapping
without requiring the full insightface package with all its dependencies.
"""
import sys
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort
from typing import Optional, List, Any
import logging

logger = logging.getLogger(__name__)

# ArcFace template for face alignment
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32)


def estimate_norm(lmk, image_size=112):
    """Estimate affine transform from landmarks."""
    from skimage import transform as trans
    assert lmk.shape == (5, 2)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST.copy() * ratio
    dst[:, 0] += diff_x
    tform = trans.SimilarityTransform()
    tform.estimate(lmk, dst)
    M = tform.params[0:2, :]
    return M


def norm_crop(img, landmark, image_size=112):
    """Crop and align face."""
    M = estimate_norm(landmark, image_size)
    warped = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return warped, M


class Face:
    """Simple face container matching insightface's Face class."""
    def __init__(self):
        self.bbox = None  # [x1, y1, x2, y2]
        self.kps = None   # 5 keypoints
        self.det_score = 0
        self.landmark_2d_106 = None
        self.embedding = None
        self.normed_embedding = None


class INSwapper:
    """
    Face swapper using inswapper model.

    This is a direct port of insightface's INSwapper class.
    """

    def __init__(self, model_path: str, providers: List[str]):
        self.model_path = model_path
        self.providers = providers
        self.session = None
        self.emap = None
        self.input_mean = 0.0
        self.input_std = 255.0
        self.input_size = (128, 128)

        self._load_model()

    def _load_model(self):
        """Load the ONNX model."""
        logger.info(f"Loading INSwapper model from {self.model_path}")

        # Log available providers for diagnostics
        available_providers = ort.get_available_providers()
        logger.info(f"Available ONNX providers: {available_providers}")
        logger.info(f"Requested providers: {self.providers}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # DirectML requires mem_pattern disabled
        provider_names = [p[0] if isinstance(p, tuple) else p for p in self.providers]
        is_directml = any('Dml' in name for name in provider_names)
        sess_options.enable_mem_pattern = not is_directml

        # Check if DirectML is available but might fail to initialize
        if 'DmlExecutionProvider' in self.providers and 'DmlExecutionProvider' not in available_providers:
            logger.warning("DirectML requested but not available!")
            logger.warning("Possible causes: outdated GPU drivers, DirectX 12 not installed, or unsupported GPU")

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options,
            providers=self.providers
        )

        # Log which provider was ACTUALLY selected (critical for debugging)
        actual_providers = self.session.get_providers()
        logger.info(f"Session created with providers: {actual_providers}")

        if actual_providers == ['CPUExecutionProvider'] and 'DmlExecutionProvider' in self.providers:
            logger.error("⚠️ DirectML FAILED - falling back to CPU!")
            logger.error("To fix: 1) Update GPU drivers  2) Install DirectX 12  3) Check Windows Update")

        # Get input/output info
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        logger.info(f"INSwapper inputs: {self.input_names}")

        # Load emap from model
        self._load_emap()

    def _load_emap(self):
        """Load embedding mapping matrix from model."""
        import onnx
        from onnx import numpy_helper

        try:
            # Try cache first
            emap_path = Path(self.model_path).parent / "emap.npy"
            if emap_path.exists():
                self.emap = np.load(str(emap_path))
                logger.info("Loaded emap from cache")
                return

            # Extract from model
            model = onnx.load(self.model_path)
            self.emap = numpy_helper.to_array(model.graph.initializer[-1])
            np.save(str(emap_path), self.emap)
            logger.info(f"Extracted emap, shape: {self.emap.shape}")

        except Exception as e:
            logger.warning(f"Failed to load emap: {e}")
            self.emap = None

    def get(self, img, target_face, source_face, paste_back=True):
        """
        Swap face - exact insightface implementation.

        Args:
            img: Input BGR image
            target_face: Target face to replace
            source_face: Source face to use
            paste_back: Whether to paste result back to original

        Returns:
            Swapped image or face crop
        """
        # Get landmarks - must be (5, 2) shape for 5-point landmarks
        if hasattr(target_face, 'kps') and target_face.kps is not None:
            kps = target_face.kps.astype(np.float32)
            # Ensure proper shape
            if kps.ndim == 1:
                kps = kps.reshape(-1, 2)
            if kps.shape[0] != 5:
                logger.warning(f"Invalid kps shape: {kps.shape}, expected (5, 2)")
                return img
        else:
            logger.warning("No keypoints on target face")
            return img

        # Align face using 128x128 for inswapper
        aimg, M = norm_crop(img, kps, self.input_size[0])

        # Create input blob
        blob = cv2.dnn.blobFromImage(
            aimg,
            1.0 / self.input_std,
            self.input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True
        )

        # Get source embedding
        if hasattr(source_face, 'normed_embedding'):
            latent = source_face.normed_embedding.reshape((1, -1)).astype(np.float32)
        elif hasattr(source_face, 'embedding'):
            emb = source_face.embedding.reshape((1, -1))
            latent = (emb / np.linalg.norm(emb)).astype(np.float32)
        else:
            logger.warning("No embedding on source face")
            return img

        # Apply emap transform
        if self.emap is not None:
            latent = np.dot(latent, self.emap)
            latent /= np.linalg.norm(latent)

        # Run inference
        pred = self.session.run(
            self.output_names,
            {self.input_names[0]: blob, self.input_names[1]: latent}
        )[0]

        # Process output
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

        if not paste_back:
            return bgr_fake

        # Paste back with improved blending
        target_img = img.copy()

        # Inverse transform
        IM = cv2.invertAffineTransform(M)

        # Create elliptical mask for face region (better than square)
        mask_h, mask_w = aimg.shape[:2]
        img_white = np.zeros((mask_h, mask_w), dtype=np.float32)
        center = (mask_w // 2, mask_h // 2)
        axes = (int(mask_w * 0.42), int(mask_h * 0.48))  # Slightly narrower ellipse
        cv2.ellipse(img_white, center, axes, 0, 0, 360, 255, -1)

        # Warp the swapped face back to original image space
        bgr_fake_warped = cv2.warpAffine(
            bgr_fake, IM,
            (target_img.shape[1], target_img.shape[0]),
            borderValue=0.0
        )

        # Warp the mask back too
        img_mask = cv2.warpAffine(
            img_white, IM,
            (target_img.shape[1], target_img.shape[0]),
            borderValue=0.0
        )

        # Find mask bounds
        mask_h_inds, mask_w_inds = np.where(img_mask > 20)
        if len(mask_h_inds) == 0 or len(mask_w_inds) == 0:
            return img

        mask_h = np.max(mask_h_inds) - np.min(mask_h_inds)
        mask_w = np.max(mask_w_inds) - np.min(mask_w_inds)
        mask_size = int(np.sqrt(mask_h * mask_w))

        # Erode mask to avoid edge artifacts
        k = max(mask_size // 15, 5)
        kernel = np.ones((k, k), np.uint8)
        img_mask = cv2.erode(img_mask, kernel, iterations=1)

        # OPTIMIZED: Single blur with combined kernel (was 2 blurs = 5-8ms, now 1 blur = 2-3ms)
        # Combined kernel: k = sqrt(k1^2 + k2^2) gives equivalent smoothing
        k1 = max(mask_size // 8, 15)
        k2 = max(mask_size // 16, 7)
        k_combined = int(np.sqrt(k1 * k1 + k2 * k2))
        k_combined = k_combined if k_combined % 2 == 1 else k_combined + 1
        img_mask = cv2.GaussianBlur(img_mask, (k_combined, k_combined), 0)

        # Normalize mask to 0-1 range
        img_mask = img_mask / 255.0

        # OPTIMIZED: LAB color correction on ROI only (was 15-20ms full frame, now 3-5ms)
        mask_binary = (img_mask > 0.1).astype(np.uint8)
        mask_sum = mask_binary.sum()

        if mask_sum > 100:
            # Get bounding box of mask to extract ROI
            rows = np.any(mask_binary, axis=1)
            cols = np.any(mask_binary, axis=0)

            if rows.any() and cols.any():
                y1, y2 = np.where(rows)[0][[0, -1]]
                x1, x2 = np.where(cols)[0][[0, -1]]

                # Add padding
                pad = 5
                y1, x1 = max(0, y1 - pad), max(0, x1 - pad)
                y2, x2 = min(img_mask.shape[0], y2 + pad + 1), min(img_mask.shape[1], x2 + pad + 1)

                # Extract ROIs
                roi_fake = bgr_fake_warped[y1:y2, x1:x2]
                roi_target = target_img[y1:y2, x1:x2]
                roi_mask = mask_binary[y1:y2, x1:x2]

                # Convert only ROI to LAB (much faster than full frame)
                roi_fake_lab = cv2.cvtColor(roi_fake, cv2.COLOR_BGR2LAB).astype(np.float32)
                roi_target_lab = cv2.cvtColor(roi_target, cv2.COLOR_BGR2LAB).astype(np.float32)

                # Get mean values in masked region
                fake_mean = cv2.mean(roi_fake_lab, mask=roi_mask)[:3]
                target_mean = cv2.mean(roi_target_lab, mask=roi_mask)[:3]

                # Transfer color (simple mean shift) - in-place for speed
                roi_fake_lab[:, :, 0] += target_mean[0] - fake_mean[0]
                roi_fake_lab[:, :, 1] += target_mean[1] - fake_mean[1]
                roi_fake_lab[:, :, 2] += target_mean[2] - fake_mean[2]

                # Convert back to BGR
                np.clip(roi_fake_lab, 0, 255, out=roi_fake_lab)
                roi_corrected = cv2.cvtColor(roi_fake_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

                # Put corrected ROI back into full image
                bgr_fake_corrected = bgr_fake_warped.copy()
                bgr_fake_corrected[y1:y2, x1:x2] = roi_corrected
            else:
                bgr_fake_corrected = bgr_fake_warped
        else:
            bgr_fake_corrected = bgr_fake_warped

        # Add channel dim to mask
        img_mask = img_mask[:, :, np.newaxis]

        # Blend corrected face with original
        fake_merged = img_mask * bgr_fake_corrected.astype(np.float32) + (1 - img_mask) * target_img.astype(np.float32)
        fake_merged = np.clip(fake_merged, 0, 255).astype(np.uint8)

        return fake_merged


def get_model(model_path: str, providers: Optional[List[str]] = None) -> INSwapper:
    """
    Get face swapper model - matches insightface.model_zoo.get_model().

    Args:
        model_path: Path to inswapper ONNX model
        providers: ONNX execution providers

    Returns:
        INSwapper instance
    """
    if providers is None:
        # DirectML first for RTX 5070 (Blackwell), fall back to CUDA, then CPU
        providers = ['DmlExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']

    return INSwapper(model_path, providers)


class FaceAnalysis:
    """
    Face analysis using RetinaFace detection + ArcFace embedding.

    This matches insightface.app.FaceAnalysis API.
    """

    def __init__(self, name: str = 'buffalo_l', providers: Optional[List[str]] = None):
        self.name = name
        # DirectML first for RTX 5070 (Blackwell), fall back to CUDA, then CPU
        self.providers = providers or ['DmlExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
        self.det_model = None
        self.rec_model = None
        self.det_size = (640, 640)
        self._models_dir = None

    def prepare(self, ctx_id: int = 0, det_size: tuple = (640, 640)):
        """Prepare models for inference."""
        self.det_size = det_size
        # Models will be loaded on first use from the session manager
        # This is lazy loading to avoid import issues

    def get(self, img: np.ndarray) -> List[Face]:
        """
        Detect faces in image.

        Uses existing CGG detection infrastructure.
        """
        # Import here to avoid circular imports
        from ..detection.retinaface import RetinaFaceDetector
        from ..detection.landmark import LandmarkDetector
        from ..analysis.embedding import EmbeddingExtractor
        from ..inference.session_manager import SessionManager
        from config.settings import get_settings

        settings = get_settings()
        models_dir = Path(settings.models_dir)

        # Get session manager (singleton pattern)
        if not hasattr(self, '_session_manager') or self._session_manager is None:
            self._session_manager = SessionManager(self.providers)

        # Initialize detectors if needed
        if not hasattr(self, '_detector') or self._detector is None:
            # Try multiple possible paths for detection model
            det_paths = [
                models_dir / "detection" / "det_10g.onnx",
                models_dir / "detection" / "retinaface.onnx",
                models_dir / "retinaface.onnx",
            ]
            det_path = None
            for p in det_paths:
                if p.exists():
                    det_path = p
                    break

            if det_path:
                self._detector = RetinaFaceDetector(
                    det_path,
                    self._session_manager,
                    det_thresh=0.5
                )
                self._detector.initialize()
            else:
                logger.error(f"Detection model not found in {det_paths}")

        if not hasattr(self, '_landmark') or self._landmark is None:
            # Try multiple possible paths for landmark model
            lm_paths = [
                models_dir / "detection" / "2d106det.onnx",
                models_dir / "detection" / "landmark_106.onnx",
                models_dir / "landmark_106.onnx",
            ]
            lm_path = None
            for p in lm_paths:
                if p.exists():
                    lm_path = p
                    break

            if lm_path:
                logger.info(f"Found 106-point landmark model at: {lm_path}")
                self._landmark = LandmarkDetector(
                    lm_path,
                    self._session_manager
                )
                init_success = self._landmark.initialize()
                if init_success:
                    logger.info("106-point landmark detector INITIALIZED - teeth preservation ENABLED")
                else:
                    logger.warning("Landmark detector init FAILED - teeth preservation DISABLED")
                    self._landmark = None  # Explicitly set None so we don't use broken detector
            else:
                logger.warning(f"Landmark model not found in {lm_paths} - teeth preservation DISABLED")

        if not hasattr(self, '_embedder') or self._embedder is None:
            # Try multiple possible paths for embedding model
            emb_paths = [
                models_dir / "recognition" / "w600k_r50.onnx",
                models_dir / "w600k_r50.onnx",
                models_dir / "embedding" / "arcface.onnx",
                models_dir / "arcface.onnx",
            ]
            emb_path = None
            for p in emb_paths:
                if p.exists():
                    emb_path = p
                    break

            if emb_path:
                self._embedder = EmbeddingExtractor(
                    emb_path,
                    self._session_manager
                )
                self._embedder.initialize()
            else:
                logger.error(f"Embedding model not found in {emb_paths}")

        # Detect faces
        if self._detector is None:
            logger.error("Detector not initialized")
            return []

        logger.info(f"Running detection on image shape: {img.shape}")
        detections = self._detector.detect(img)
        logger.info(f"Detector returned {len(detections)} detections")

        faces = []
        # Import DetectedFace for creating compatible objects
        from ..detection.retinaface import DetectedFace as DF

        for det in detections:
            face = Face()
            # DetectedFace is a dataclass with attributes, not a dict
            face.bbox = det.bbox
            face.kps = det.kps
            face.det_score = det.score

            # Create a DetectedFace-like object for other detectors
            df = DF(bbox=face.bbox, kps=face.kps, score=face.det_score)

            # Get 106-point landmarks
            if self._landmark is not None:
                lm106 = self._landmark.detect(img, df)
                if lm106 is not None:
                    face.landmark_2d_106 = lm106

            # Get embedding
            if self._embedder is not None:
                # EmbeddingExtractor expects a DetectedFace-like object
                embedding = self._embedder.extract(img, df)
                if embedding is not None:
                    face.embedding = embedding
                    face.normed_embedding = embedding / np.linalg.norm(embedding)

            faces.append(face)

        return faces
