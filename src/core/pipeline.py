"""
Main face swap pipeline orchestrator.

Coordinates all processing stages with configurable quality modes.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
import time

from ..inference.session_manager import SessionManager
from ..processors.face_swapper import FaceSwapper
from ..processors.swapper import AdvancedFaceSwapper
from ..processors.enhancer import FaceEnhancer
from ..processors.upscaler import FaceUpscaler
from ..processors.blender import FaceBlender, RegionBlender
from ..face.source_processor import SourceFaceProcessor

# Try to import advanced detection, fall back to basic
try:
    from ..detection.retinaface import RetinaFaceDetector, DetectedFace
    from ..detection.landmark import LandmarkDetector
    from ..detection.tracker import FaceTracker
    from ..analysis.embedding import EmbeddingExtractor
    from ..analysis.parser import FaceParser
    from ..analysis.quality import FaceQualityAnalyzer, FaceQuality
    ADVANCED_DETECTION_AVAILABLE = True
except ImportError:
    ADVANCED_DETECTION_AVAILABLE = False

# Fallback to existing face analyzer
from ..face.analyzer import FaceAnalyzer

logger = logging.getLogger(__name__)


class QualityMode(Enum):
    """Processing quality modes."""
    FAST = "fast"           # ~30 FPS - detection + swap + basic blend
    BALANCED = "balanced"   # ~20 FPS - + face parsing + color matching
    QUALITY = "quality"     # ~10 FPS - + enhancement + upscale


@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    quality_mode: QualityMode = QualityMode.BALANCED

    # Detection settings
    detection_threshold: float = 0.4
    detection_scale: float = 1.0
    detect_every_n_frames: int = 3

    # Swap settings
    identity_strength: float = 1.0

    # Enhancement settings
    enhance_face: bool = True
    enhancer_fidelity: float = 0.5
    upscale_face: bool = False

    # Blending settings
    blend_method: str = "laplacian"  # "laplacian", "poisson", "alpha", "mixed"
    color_correction: bool = True
    feather_amount: int = 11

    # Face parsing
    use_face_parsing: bool = True
    preserve_occlusions: bool = True

    # Performance
    max_faces: int = 1
    use_tracking: bool = True

    # Deep-Live-Cam post-processing settings
    sharpness: float = 0.3  # 0.0 = off, 1.0 = max (default slight sharpening)
    opacity: float = 1.0  # 1.0 = full swap, 0.0 = original
    mouth_mask: bool = False  # Preserve original mouth
    interpolation_weight: float = 1.0  # 1.0 = no interpolation, 0.5 = 50% blend with previous


@dataclass
class PipelineStats:
    """Pipeline performance statistics."""
    total_time_ms: float = 0
    detection_time_ms: float = 0
    swap_time_ms: float = 0
    enhance_time_ms: float = 0
    blend_time_ms: float = 0
    fps: float = 0
    faces_detected: int = 0


class FaceSwapPipeline:
    """
    Main face swap pipeline.

    Orchestrates all processing stages:
    1. Face detection (RetinaFace)
    2. Face tracking (temporal consistency)
    3. Face parsing (occlusion handling)
    4. Face swap (InSwapper)
    5. Face enhancement (CodeFormer)
    6. Face upscaling (Real-ESRGAN)
    7. Advanced blending (Poisson)
    """

    def __init__(
        self,
        models_dir: Path,
        config: Optional[PipelineConfig] = None
    ):
        """
        Initialize pipeline.

        Args:
            models_dir: Directory containing all models
            config: Pipeline configuration
        """
        self.models_dir = Path(models_dir)
        self.config = config or PipelineConfig()

        # Session manager for ONNX inference - initialize with execution providers
        from .execution import get_execution_providers
        providers = get_execution_providers()
        self.session_manager = SessionManager(providers=providers)

        # Pipeline components (lazy initialized)
        self._detector = None  # RetinaFaceDetector or None
        self._landmark_detector = None  # LandmarkDetector or None
        self._tracker = None  # FaceTracker or None
        self._embedding = None  # EmbeddingExtractor or None
        self._parser = None  # FaceParser or None
        self._quality_analyzer = None  # FaceQualityAnalyzer or None

        # Fallback analyzer (uses MediaPipe)
        self._fallback_analyzer: Optional[FaceAnalyzer] = None
        self._use_fallback = False
        self._swapper_fast: Optional[FaceSwapper] = None
        self._swapper_adv: Optional[AdvancedFaceSwapper] = None
        self._enhancer: Optional[FaceEnhancer] = None
        self._upscaler: Optional[FaceUpscaler] = None
        self._blender: Optional[FaceBlender] = None
        self._region_blender: Optional[RegionBlender] = None
        self._source_processor: Optional[SourceFaceProcessor] = None

        # Source face data
        self._source_embedding: Optional[np.ndarray] = None
        self._source_face: Optional[DetectedFace] = None

        # Frame tracking
        self._frame_count = 0
        self._last_faces: List[DetectedFace] = []
        self._last_retinaface_faces: List[DetectedFace] = []  # Cache good RetinaFace detections
        self._retinaface_success_count = 0
        self._retinaface_fail_count = 0

        # Temporal smoothing for enhanced frames (prevents flickering)
        # DISABLED (alpha=1.0) - causes ghosting/lag. Better to have slight flicker than ghosting
        self._prev_enhanced: Optional[np.ndarray] = None
        self._temporal_alpha: float = 1.0  # 100% current frame, no blending with previous

        # Stats
        self._stats = PipelineStats()

        self._initialized = False

    def _find_model(self, *candidates: str) -> Optional[Path]:
        """Find a model file, checking multiple possible paths."""
        for candidate in candidates:
            path = self.models_dir / candidate
            if path.exists():
                return path
        return None

    def initialize(self) -> bool:
        """Initialize all pipeline components."""
        if self._initialized:
            return True

        try:
            logger.info("Initializing face swap pipeline...")

            # Try advanced detection first, fall back to MediaPipe
            det_path = self._find_model("detection/det_10g.onnx", "det_10g.onnx")
            if det_path and ADVANCED_DETECTION_AVAILABLE:
                self._detector = RetinaFaceDetector(
                    det_path,
                    self.session_manager,
                    det_thresh=self.config.detection_threshold
                )
                if not self._detector.initialize():
                    logger.warning("Failed to initialize RetinaFace, using fallback")
                    self._use_fallback = True
                else:
                    # Initialize landmark detector
                    lm_path = self._find_model("detection/2d106det.onnx", "2d106det.onnx")
                    if lm_path:
                        self._landmark_detector = LandmarkDetector(lm_path, self.session_manager)
                        self._landmark_detector.initialize()

                    # Initialize tracker (stronger smoothing for stability)
                    self._tracker = FaceTracker(max_age=10, smoothing_factor=0.7)

                    # Initialize embedding extractor
                    emb_path = self._find_model("recognition/w600k_r50.onnx", "w600k_r50.onnx")
                    if emb_path:
                        self._embedding = EmbeddingExtractor(emb_path, self.session_manager)
                        if not self._embedding.initialize():
                            logger.warning("Failed to initialize embedding extractor")

                    # Initialize face parser
                    if self.config.use_face_parsing:
                        parser_path = self._find_model(
                            "parsing/bisenet.onnx",
                            "parsing/bisenet_resnet_34.onnx",
                            "bisenet_resnet_34.onnx",
                            "bisenet.onnx"
                        )
                        if parser_path:
                            self._parser = FaceParser(parser_path, self.session_manager)
                            self._parser.initialize()
                        else:
                            logger.warning("Face parsing model not found - parsing disabled")
                            self.config.use_face_parsing = False

                    # Initialize quality analyzer
                    self._quality_analyzer = FaceQualityAnalyzer()
            else:
                logger.info("Using MediaPipe fallback for face detection")
                self._use_fallback = True

            # Initialize fallback analyzer if needed
            if self._use_fallback:
                self._fallback_analyzer = FaceAnalyzer()
                # FaceAnalyzer doesn't need providers (uses MediaPipe/OpenCV)
                if not self._fallback_analyzer.initialize():
                    logger.error("Failed to initialize fallback face analyzer")
                    return False
                logger.info("Fallback face analyzer initialized (MediaPipe)")

            # Initialize blender early for advanced swapper
            self._blender = FaceBlender(
                blend_method=self.config.blend_method,
                color_correction=self.config.color_correction,
                feather_amount=self.config.feather_amount
            )
            self._region_blender = RegionBlender(self._blender)

            # Initialize swapper - check both paths
            swap_path = self._find_model("swapper/inswapper_128.onnx", "inswapper_128.onnx")
            if swap_path:
                self._swapper_fast = FaceSwapper(swap_path, self.session_manager)
                if not self._swapper_fast.initialize():
                    logger.error("Failed to initialize swapper")
                    return False

                self._swapper_adv = AdvancedFaceSwapper(
                    swap_path,
                    self.session_manager,
                    blender=self._blender
                )
                if not self._swapper_adv.initialize():
                    logger.warning("Advanced swapper init failed - using fast swapper only")
                    self._swapper_adv = None
            else:
                logger.error(f"Swapper model not found. Run: python download_models.py")
                return False

            # Initialize enhancer (for quality mode) - optional
            if self.config.enhance_face:
                enh_path = self._find_model(
                    "enhancement/codeformer.onnx",
                    "enhancement/codeformer_fp16.onnx",
                    "codeformer.onnx",
                    "codeformer_fp16.onnx"
                )
                if enh_path:
                    self._enhancer = FaceEnhancer(
                        enh_path,
                        self.session_manager,
                        model_type="codeformer"
                    )
                    self._enhancer.initialize()
                else:
                    # Try GFPGAN
                    enh_path = self._find_model("enhancement/gfpgan_1.4.onnx", "gfpgan_1.4.onnx")
                    if enh_path:
                        self._enhancer = FaceEnhancer(
                            enh_path,
                            self.session_manager,
                            model_type="gfpgan"
                        )
                        self._enhancer.initialize()
                    else:
                        logger.warning("Enhancement model not found - enhancement disabled")
                        self.config.enhance_face = False

            # Initialize upscaler (for quality mode) - optional
            if self.config.upscale_face:
                up_path = self._find_model("enhancement/realesrgan_x4plus.onnx", "realesrgan_x4plus.onnx")
                if up_path:
                    self._upscaler = FaceUpscaler(up_path, self.session_manager)
                    self._upscaler.initialize()
                else:
                    logger.warning("Upscaler model not found - upscaling disabled")
                    self.config.upscale_face = False

            self._initialized = True
            logger.info("Pipeline initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Pipeline initialization failed: {e}", exc_info=True)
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
            faces = []
            use_mediapipe = self._use_fallback

            # Try RetinaFace first if available
            if not self._use_fallback and self._detector:
                try:
                    faces = self._detector.detect(image)
                except Exception as e:
                    logger.warning(f"RetinaFace detection failed: {e}, falling back to MediaPipe")
                    use_mediapipe = True

            # Fall back to MediaPipe if RetinaFace returned nothing or failed
            if not faces:
                use_mediapipe = True

            if use_mediapipe:
                # Ensure fallback analyzer is initialized
                if self._fallback_analyzer is None:
                    self._fallback_analyzer = FaceAnalyzer()
                    if not self._fallback_analyzer.initialize():
                        logger.error("Failed to initialize fallback face analyzer")
                        return False

                # Use fallback analyzer (MediaPipe)
                face, embedding = self._fallback_analyzer.extract_source_face(image)
                if face is None:
                    logger.warning("No faces detected in source image")
                    return False
                self._source_face = face
                self._source_embedding = embedding
            else:
                # Use advanced detection results
                # Use best quality face
                if len(faces) > 1 and self._quality_analyzer:
                    qualities = [
                        self._quality_analyzer.analyze(image, f)
                        for f in faces
                    ]
                    best_idx = max(range(len(faces)), key=lambda i: qualities[i].overall_score)
                    face = faces[best_idx]
                else:
                    face = faces[0]

                # Add 106-point landmarks if available
                if self._landmark_detector:
                    face = self._landmark_detector.detect_and_update(image, face)

                # Extract embedding
                if self._embedding:
                    self._source_embedding = self._embedding.extract(image, face)
                else:
                    # Use source processor fallback for embedding
                    self._source_embedding = self._extract_source_embedding_fallback(image)

                self._source_face = face

            if self._source_embedding is None:
                logger.error("Failed to extract source embedding")
                return False

            logger.info("Source face set successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to set source face: {e}", exc_info=True)
            return False

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, PipelineStats]:
        """
        Process a single frame.

        Args:
            frame: BGR input frame

        Returns:
            Tuple of (processed frame, stats)
        """
        start_time = time.perf_counter()
        self._stats = PipelineStats()

        if not self._initialized:
            return frame, self._stats

        if self._source_embedding is None:
            return frame, self._stats

        result = frame.copy()

        try:
            # 1. Detection (or use tracked faces)
            det_start = time.perf_counter()
            faces = []

            use_mediapipe = self._use_fallback

            # Try RetinaFace if available
            if not self._use_fallback and self._detector:
                if self._should_detect():
                    try:
                        faces = self._detector.detect(frame)
                        if faces:
                            # SUCCESS: RetinaFace detected faces with accurate landmarks
                            self._retinaface_success_count += 1

                            # Add 106-point landmarks if available (skip in FAST mode for speed)
                            if self._landmark_detector and self.config.quality_mode != QualityMode.FAST:
                                faces = [
                                    self._landmark_detector.detect_and_update(frame, f)
                                    for f in faces
                                ]

                            # Update tracker - extract DetectedFace from TrackedFace
                            if self.config.use_tracking and self._tracker:
                                tracked = self._tracker.update(faces)
                                # Extract the underlying DetectedFace from TrackedFace
                                faces = [t.face for t in tracked] if tracked else []

                            if faces:
                                self._last_faces = faces[:self.config.max_faces]
                                # Cache these good RetinaFace landmarks for fallback
                                self._last_retinaface_faces = faces[:self.config.max_faces]
                        else:
                            # FAILED: RetinaFace detected 0 faces
                            self._retinaface_fail_count += 1

                            # Use cached RetinaFace landmarks instead of MediaPipe
                            if self._last_retinaface_faces:
                                logger.debug(f"RetinaFace: 0 faces, using cached landmarks (success rate: {self._retinaface_success_count}/{self._retinaface_success_count + self._retinaface_fail_count})")
                                faces = self._last_retinaface_faces
                                self._last_faces = faces
                            else:
                                # No cached landmarks, must fall back to MediaPipe
                                logger.warning("RetinaFace: 0 faces, no cache, falling back to MediaPipe")
                                use_mediapipe = True
                    except Exception as e:
                        # RetinaFace failed with exception
                        self._retinaface_fail_count += 1
                        logger.warning(f"RetinaFace exception: {e}")

                        # Use cached landmarks if available
                        if self._last_retinaface_faces:
                            faces = self._last_retinaface_faces
                            self._last_faces = faces
                        else:
                            use_mediapipe = True
                else:
                    # Use cached faces from last detection
                    faces = self._last_faces
            else:
                use_mediapipe = True

            # Use MediaPipe fallback if needed (only if no cached RetinaFace landmarks)
            if use_mediapipe:
                # Ensure fallback analyzer is initialized
                if self._fallback_analyzer is None:
                    self._fallback_analyzer = FaceAnalyzer()
                    self._fallback_analyzer.initialize()

                if self._should_detect():
                    face = self._fallback_analyzer.get_face(frame)
                    if face is not None:
                        # MediaPipe detected a face - but landmarks are estimated!
                        logger.debug("Using MediaPipe fallback (estimated landmarks)")

                        # Get 106-point landmarks for face parsing if available
                        # NOTE: Do NOT update kps from 106-point detector!
                        # The 106-to-5 conversion produces WRONG mouth corner positions
                        # MediaPipe's estimated 5-point kps are more accurate
                        if self._landmark_detector and not self._use_fallback:
                            try:
                                # Only get 106-point landmarks, keep original kps
                                self._landmark_detector.detect_and_update(frame, face, update_kps=False)
                            except Exception as e:
                                logger.debug(f"Could not get 106-point landmarks: {e}")

                        faces = [face]
                        self._last_faces = faces
                else:
                    faces = self._last_faces

            self._stats.detection_time_ms = (time.perf_counter() - det_start) * 1000
            self._stats.faces_detected = len(faces)

            # Process each face
            for face in faces:
                result = self._process_single_face(result, face)

            self._frame_count += 1

        except Exception as e:
            logger.error(f"Frame processing failed: {e}", exc_info=True)

        # Calculate final stats
        self._stats.total_time_ms = (time.perf_counter() - start_time) * 1000
        if self._stats.total_time_ms > 0:
            self._stats.fps = 1000.0 / self._stats.total_time_ms

        return result, self._stats

    def _should_detect(self) -> bool:
        """Check if we should run detection this frame."""
        if not self.config.use_tracking:
            return True
        return self._frame_count % self.config.detect_every_n_frames == 0

    def _process_single_face(
        self,
        frame: np.ndarray,
        face
    ) -> np.ndarray:
        """Process a single face in the frame."""

        # 2. Face parsing for occlusion (balanced/quality modes)
        face_mask = None
        occlusion_mask = None

        if self.config.use_face_parsing and self._parser:
            parsing_result = self._parser.parse(frame, face)
            if parsing_result is not None:
                face_mask = self._parser.get_swap_mask(parsing_result)
                if self.config.preserve_occlusions:
                    occlusion_mask = self._parser.get_occlusion_mask(parsing_result)
                face_mask = self._parser.create_smooth_mask(face_mask, blur_size=11, erode_size=3)
                if occlusion_mask is not None:
                    occlusion_mask = self._parser.create_smooth_mask(occlusion_mask, blur_size=7, erode_size=1)

        # 3. Face swap
        swap_start = time.perf_counter()

        # Respect color correction toggle (FAST defaults to off)
        use_color_correct = self.config.color_correction

        # Configure Deep-Live-Cam post-processing on the fast swapper
        if self._swapper_fast:
            self._swapper_fast.set_post_processing(
                sharpness=self.config.sharpness,
                opacity=self.config.opacity,
                mouth_mask=self.config.mouth_mask,
                interpolation=self.config.interpolation_weight
            )

        if self.config.quality_mode == QualityMode.FAST or self._swapper_adv is None:
            swapped = self._swapper_fast.swap_face(
                frame,
                face,
                self._source_embedding,
                paste_back=True,
                color_correct=use_color_correct,
                apply_post_processing=True  # Enable DLC post-processing
            )
        else:
            if self._blender:
                self._blender.blend_method = self.config.blend_method
                self._blender.color_correction = self.config.color_correction
                self._blender.feather_amount = self.config.feather_amount
            swapped = self._swapper_adv.swap(
                frame,
                face,
                self._source_embedding,
                face_mask=face_mask,
                occlusion_mask=occlusion_mask,
                identity_strength=self.config.identity_strength,
                color_correct=self.config.color_correction
            )

        self._stats.swap_time_ms = (time.perf_counter() - swap_start) * 1000

        # For fast mode, we're done
        if self.config.quality_mode == QualityMode.FAST:
            return swapped

        # 4. Face enhancement (balanced/quality modes)
        if self.config.enhance_face and self._enhancer:
            enh_start = time.perf_counter()

            enhanced = self._enhancer.enhance_in_frame(
                swapped,
                face,
                fidelity_weight=self.config.enhancer_fidelity
            )

            # Temporal smoothing to prevent flickering
            if self._prev_enhanced is not None and enhanced.shape == self._prev_enhanced.shape:
                enhanced = cv2.addWeighted(
                    enhanced, self._temporal_alpha,
                    self._prev_enhanced, 1 - self._temporal_alpha, 0
                )
            self._prev_enhanced = enhanced.copy()
            swapped = enhanced

            self._stats.enhance_time_ms = (time.perf_counter() - enh_start) * 1000

        # 5. Apply occlusion mask (preserve glasses, hands, etc.)
        if occlusion_mask is not None:
            blend_start = time.perf_counter()

            # Blend original back in occluded areas
            occlusion_3ch = np.stack([occlusion_mask] * 3, axis=-1)
            swapped = (
                occlusion_3ch * frame.astype(np.float32) +
                (1 - occlusion_3ch) * swapped.astype(np.float32)
            ).astype(np.uint8)

            self._stats.blend_time_ms = (time.perf_counter() - blend_start) * 1000

        return swapped

    def set_config(self, config: PipelineConfig) -> None:
        """Update pipeline configuration."""
        self.config = config

        # Update blender settings
        if self._blender:
            self._blender.blend_method = config.blend_method
            self._blender.color_correction = config.color_correction
            self._blender.feather_amount = config.feather_amount

    def set_quality_mode(self, mode: QualityMode) -> None:
        """Set quality mode with optimized presets."""
        self.config.quality_mode = mode

        if mode == QualityMode.FAST:
            # Target: 30+ FPS - minimal processing
            self.config.use_face_parsing = False
            self.config.enhance_face = False
            self.config.upscale_face = False
            self.config.blend_method = "alpha"
            self.config.color_correction = False
            self.config.detect_every_n_frames = 5
            # DLC settings for FAST mode
            self.config.sharpness = 0.2  # Light sharpening
            self.config.mouth_mask = False
            self.config.interpolation_weight = 1.0  # No interpolation for speed

        elif mode == QualityMode.BALANCED:
            # Target: 20+ FPS - good quality with speed
            self.config.use_face_parsing = True
            self.config.enhance_face = True
            self.config.upscale_face = False
            self.config.blend_method = "laplacian"  # Fast + good quality (10-20ms)
            self.config.color_correction = True
            self.config.detect_every_n_frames = 2
            # DLC settings for BALANCED mode
            self.config.sharpness = 0.3  # Moderate sharpening
            self.config.mouth_mask = False
            self.config.interpolation_weight = 0.85  # Light temporal smoothing

        elif mode == QualityMode.QUALITY:
            # Target: 10+ FPS - best quality
            self.config.use_face_parsing = True
            self.config.enhance_face = True
            self.config.upscale_face = False  # Still too slow for real-time
            self.config.blend_method = "mixed"  # Higher quality, slower
            self.config.color_correction = True
            self.config.detect_every_n_frames = 2
            # DLC settings for QUALITY mode
            self.config.sharpness = 0.4  # More sharpening
            self.config.mouth_mask = True  # Enable mouth preservation
            self.config.interpolation_weight = 0.7  # More temporal smoothing

        if self._blender:
            self._blender.blend_method = self.config.blend_method
            self._blender.color_correction = self.config.color_correction
            self._blender.feather_amount = self.config.feather_amount

    def _extract_source_embedding_fallback(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Fallback embedding extraction when ArcFace isn't available."""
        try:
            if self._source_processor is None:
                self._source_processor = SourceFaceProcessor()
                if not self._source_processor.initialize(self.session_manager.providers):
                    logger.warning("Source face processor init failed")
                    return None

            processed = self._source_processor.process_source_image(image, enhance=False)
            if processed is None:
                return None

            self._source_face = processed.face
            return processed.embedding

        except Exception as e:
            logger.warning(f"Fallback embedding failed: {e}")
            return None

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def has_source_face(self) -> bool:
        return self._source_embedding is not None

    @property
    def uses_advanced_swapper(self) -> bool:
        return self._swapper_adv is not None

    @property
    def detector_mode(self) -> str:
        return "mediapipe" if self._use_fallback else "retinaface"

    @property
    def provider_names(self) -> List[str]:
        providers = self.session_manager.providers
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        return names

    @property
    def stats(self) -> PipelineStats:
        return self._stats

    def cleanup(self) -> None:
        """Clean up resources."""
        self.session_manager.unload_all()
        self._initialized = False
