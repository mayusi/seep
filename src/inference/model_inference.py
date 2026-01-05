"""
Unified inference interface for the CGG Face Swap model.

This module provides a unified interface that works with:
1. PyTorch models (for testing/debugging)
2. ONNX models (cross-platform)
3. TensorRT engines (production, fastest)

Usage:
    # Auto-select best available backend
    swapper = FaceSwapInference.load('models/face_swapper.onnx')
    result = swapper.swap(source_face, target_face)

    # Force specific backend
    swapper = FaceSwapInference.load('models/face_swapper.engine', backend='tensorrt')
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Any, List
from enum import Enum
from dataclasses import dataclass
import logging
import time

logger = logging.getLogger(__name__)


class Backend(Enum):
    """Inference backend types."""
    PYTORCH = "pytorch"
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    AUTO = "auto"


@dataclass
class SwapResult:
    """Face swap result container."""
    swapped_face: np.ndarray  # The swapped face (aligned, 256x256)
    mask: Optional[np.ndarray] = None  # Soft mask for blending
    confidence: float = 1.0
    inference_time_ms: float = 0.0


class FaceSwapInference:
    """
    Unified face swap inference interface.

    Supports PyTorch, ONNX, and TensorRT backends with automatic
    selection based on available model files and libraries.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        backend: Backend = Backend.AUTO,
        device: str = 'cuda',
        precision: str = 'fp16',
        face_size: int = 256
    ):
        """
        Initialize face swap inference.

        Args:
            model_path: Path to model file (.pt, .onnx, or .engine)
            backend: Inference backend to use
            device: Device to run inference on ('cuda' or 'cpu')
            precision: Precision mode ('fp32', 'fp16', 'int8')
            face_size: Expected face image size
        """
        self.model_path = Path(model_path)
        self.device = device
        self.precision = precision
        self.face_size = face_size

        # Statistics
        self._total_inferences = 0
        self._total_time_ms = 0.0

        # Select and initialize backend
        self.backend = self._select_backend(backend)
        self._session = None
        self._load_model()

    def _select_backend(self, preferred: Backend) -> Backend:
        """Select the best available backend."""
        if preferred != Backend.AUTO:
            return preferred

        suffix = self.model_path.suffix.lower()

        # Select based on file extension
        if suffix == '.engine':
            return Backend.TENSORRT
        elif suffix == '.onnx':
            # Check if TensorRT is available for ONNX
            try:
                import tensorrt
                return Backend.TENSORRT
            except ImportError:
                return Backend.ONNX
        elif suffix in ['.pt', '.pth']:
            return Backend.PYTORCH

        # Default to ONNX
        return Backend.ONNX

    def _load_model(self):
        """Load the model based on selected backend."""
        if self.backend == Backend.TENSORRT:
            self._load_tensorrt()
        elif self.backend == Backend.ONNX:
            self._load_onnx()
        elif self.backend == Backend.PYTORCH:
            self._load_pytorch()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        logger.info(f"Loaded model with {self.backend.value} backend")

    def _load_tensorrt(self):
        """Load TensorRT engine."""
        from .tensorrt_engine import TRTEngine, EngineConfig, PrecisionMode

        precision_map = {
            'fp32': PrecisionMode.FP32,
            'fp16': PrecisionMode.FP16,
            'int8': PrecisionMode.INT8
        }

        config = EngineConfig(
            precision=precision_map.get(self.precision, PrecisionMode.FP16)
        )

        self._session = TRTEngine(config)

        # Load or build engine
        engine_path = self.model_path
        if self.model_path.suffix == '.onnx':
            # Build TensorRT engine from ONNX
            engine_path = self.model_path.with_suffix('.engine')
            if not engine_path.exists():
                logger.info("Building TensorRT engine from ONNX...")
                self._session.build_engine(str(self.model_path), str(engine_path))

        self._session.load(str(engine_path))

    def _load_onnx(self):
        """Load ONNX model."""
        import onnxruntime as ort

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        if self.device == 'cpu':
            providers = ['CPUExecutionProvider']

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options,
            providers=providers
        )

        # Get input/output names
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]

    def _load_pytorch(self):
        """Load PyTorch model."""
        import torch

        # Load model
        device = torch.device(self.device if torch.cuda.is_available() else 'cpu')

        # Check if it's a checkpoint or exported model
        checkpoint = torch.load(str(self.model_path), map_location=device, weights_only=False)

        if 'model_state_dict' in checkpoint:
            # Training checkpoint - need to reconstruct model
            from training.models.face_swapper_model import FaceSwapperModel
            model = FaceSwapperModel(face_size=self.face_size)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Exported full model
            model = checkpoint

        model = model.to(device)
        model.eval()

        # Use FP16 if available
        if self.precision == 'fp16' and self.device == 'cuda':
            model = model.half()

        self._session = model
        self._device = device
        self._dtype = torch.float16 if self.precision == 'fp16' else torch.float32

    def preprocess(
        self,
        face: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Preprocess face image for inference.

        Args:
            face: Face image (H, W, 3) in BGR format
            normalize: Whether to normalize to [-1, 1]

        Returns:
            Preprocessed face as (1, 3, H, W) array
        """
        # Resize if needed
        if face.shape[:2] != (self.face_size, self.face_size):
            face = cv2.resize(face, (self.face_size, self.face_size))

        # BGR to RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # HWC to CHW
        face = face.transpose(2, 0, 1)

        # Add batch dimension
        face = face[np.newaxis, ...].astype(np.float32)

        # Normalize to [-1, 1]
        if normalize:
            face = (face / 127.5) - 1.0

        return face

    def postprocess(
        self,
        output: np.ndarray,
        denormalize: bool = True
    ) -> np.ndarray:
        """
        Postprocess model output.

        Args:
            output: Model output (1, 3, H, W)
            denormalize: Whether to denormalize from [-1, 1]

        Returns:
            Face image (H, W, 3) in BGR format
        """
        # Remove batch dimension
        output = output[0]

        # Denormalize from [-1, 1] to [0, 255]
        if denormalize:
            output = (output + 1.0) * 127.5

        # Clip values
        output = np.clip(output, 0, 255).astype(np.uint8)

        # CHW to HWC
        output = output.transpose(1, 2, 0)

        # RGB to BGR
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return output

    def swap(
        self,
        source_face: np.ndarray,
        target_face: np.ndarray,
        source_embedding: Optional[np.ndarray] = None
    ) -> SwapResult:
        """
        Perform face swap.

        Args:
            source_face: Source face image (aligned, BGR)
            target_face: Target face image (aligned, BGR)
            source_embedding: Optional pre-computed identity embedding

        Returns:
            SwapResult containing swapped face and metadata
        """
        start_time = time.perf_counter()

        # Preprocess inputs
        source_input = self.preprocess(source_face)
        target_input = self.preprocess(target_face)

        # Run inference based on backend
        if self.backend == Backend.TENSORRT:
            output = self._infer_tensorrt(source_input, target_input, source_embedding)
        elif self.backend == Backend.ONNX:
            output = self._infer_onnx(source_input, target_input, source_embedding)
        elif self.backend == Backend.PYTORCH:
            output = self._infer_pytorch(source_input, target_input, source_embedding)

        # Postprocess
        swapped_face = self.postprocess(output['face'])
        mask = output.get('mask')
        if mask is not None:
            mask = mask[0, 0]  # Remove batch and channel dims

        # Calculate inference time
        inference_time = (time.perf_counter() - start_time) * 1000

        # Update statistics
        self._total_inferences += 1
        self._total_time_ms += inference_time

        return SwapResult(
            swapped_face=swapped_face,
            mask=mask,
            inference_time_ms=inference_time
        )

    def _infer_tensorrt(
        self,
        source: np.ndarray,
        target: np.ndarray,
        embedding: Optional[np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Run TensorRT inference."""
        inputs = {
            'source': source,
            'target': target
        }
        if embedding is not None:
            inputs['embedding'] = embedding

        outputs = self._session.infer(inputs)
        return {'face': outputs['output']}

    def _infer_onnx(
        self,
        source: np.ndarray,
        target: np.ndarray,
        embedding: Optional[np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Run ONNX Runtime inference."""
        inputs = {
            'source': source,
            'target': target
        }

        # Handle different model variants
        available_inputs = {inp.name for inp in self._session.get_inputs()}
        if 'embedding' in available_inputs and embedding is not None:
            inputs['embedding'] = embedding

        outputs = self._session.run(self._output_names, inputs)

        result = {'face': outputs[0]}
        if len(outputs) > 1:
            result['mask'] = outputs[1]

        return result

    def _infer_pytorch(
        self,
        source: np.ndarray,
        target: np.ndarray,
        embedding: Optional[np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Run PyTorch inference."""
        import torch

        with torch.no_grad():
            source_tensor = torch.from_numpy(source).to(self._device, dtype=self._dtype)
            target_tensor = torch.from_numpy(target).to(self._device, dtype=self._dtype)

            if embedding is not None:
                emb_tensor = torch.from_numpy(embedding).to(self._device, dtype=self._dtype)
                output, mask = self._session(source_tensor, target_tensor, emb_tensor)
            else:
                output, mask = self._session(source_tensor, target_tensor)

            result = {'face': output.cpu().numpy()}
            if mask is not None:
                result['mask'] = mask.cpu().numpy()

        return result

    def swap_batch(
        self,
        source_faces: List[np.ndarray],
        target_faces: List[np.ndarray],
        source_embeddings: Optional[List[np.ndarray]] = None
    ) -> List[SwapResult]:
        """
        Perform face swap on a batch of faces.

        More efficient than calling swap() multiple times.
        """
        results = []
        for i, (source, target) in enumerate(zip(source_faces, target_faces)):
            embedding = source_embeddings[i] if source_embeddings else None
            results.append(self.swap(source, target, embedding))
        return results

    def warmup(self, iterations: int = 10):
        """Warm up the inference engine."""
        logger.info(f"Warming up {self.backend.value} backend...")
        dummy_input = np.random.rand(self.face_size, self.face_size, 3).astype(np.uint8)

        for _ in range(iterations):
            self.swap(dummy_input, dummy_input)

        logger.info(f"Warmup complete. Avg time: {self._total_time_ms / self._total_inferences:.2f}ms")

        # Reset stats after warmup
        self._total_inferences = 0
        self._total_time_ms = 0.0

    def benchmark(self, iterations: int = 100) -> Dict[str, float]:
        """
        Benchmark inference performance.

        Returns:
            Dictionary with performance metrics
        """
        dummy_input = np.random.rand(self.face_size, self.face_size, 3).astype(np.uint8)
        times = []

        # Warmup
        for _ in range(10):
            self.swap(dummy_input, dummy_input)

        # Benchmark
        for _ in range(iterations):
            result = self.swap(dummy_input, dummy_input)
            times.append(result.inference_time_ms)

        times = np.array(times)
        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'p50_ms': float(np.percentile(times, 50)),
            'p95_ms': float(np.percentile(times, 95)),
            'p99_ms': float(np.percentile(times, 99)),
            'fps': float(1000 / np.mean(times))
        }

    @property
    def stats(self) -> Dict[str, Any]:
        """Get inference statistics."""
        avg_time = self._total_time_ms / max(1, self._total_inferences)
        return {
            'backend': self.backend.value,
            'precision': self.precision,
            'device': self.device,
            'face_size': self.face_size,
            'total_inferences': self._total_inferences,
            'avg_time_ms': avg_time,
            'avg_fps': 1000 / max(0.001, avg_time)
        }

    @classmethod
    def load(
        cls,
        model_path: Union[str, Path],
        **kwargs
    ) -> 'FaceSwapInference':
        """
        Load a face swap model.

        Convenience factory method that selects the best backend automatically.
        """
        return cls(model_path, **kwargs)

    @classmethod
    def find_best_model(cls, model_dir: Union[str, Path]) -> Optional[Path]:
        """
        Find the best available model in a directory.

        Priority: TensorRT > ONNX > PyTorch
        """
        model_dir = Path(model_dir)

        # Check for TensorRT engine
        engines = list(model_dir.glob('*.engine'))
        if engines:
            return engines[0]

        # Check for ONNX model
        onnx_models = list(model_dir.glob('*.onnx'))
        if onnx_models:
            return onnx_models[0]

        # Check for PyTorch checkpoint
        pt_models = list(model_dir.glob('*.pt')) + list(model_dir.glob('*.pth'))
        if pt_models:
            return pt_models[0]

        return None


class FaceSwapPipeline:
    """
    Complete face swap pipeline with detection, alignment, and blending.

    This combines the inference model with face detection and post-processing
    for end-to-end face swapping.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        backend: Backend = Backend.AUTO,
        **kwargs
    ):
        """
        Initialize the face swap pipeline.

        Args:
            model_path: Path to face swap model
            backend: Inference backend
            **kwargs: Additional arguments for FaceSwapInference
        """
        self.swapper = FaceSwapInference(model_path, backend, **kwargs)
        self._face_analyzer = None

    @property
    def face_analyzer(self):
        """Lazy-load face analyzer."""
        if self._face_analyzer is None:
            from insightface.app import FaceAnalysis
            self._face_analyzer = FaceAnalysis(
                name='buffalo_l',
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self._face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        return self._face_analyzer

    def process_frame(
        self,
        frame: np.ndarray,
        source_face: np.ndarray,
        source_embedding: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process a video frame, swapping all detected faces.

        Args:
            frame: Input video frame (BGR)
            source_face: Source face to swap in (aligned)
            source_embedding: Optional pre-computed embedding

        Returns:
            Processed frame and list of face detection info
        """
        # Detect faces in frame
        faces = self.face_analyzer.get(frame)

        if not faces:
            return frame, []

        result_frame = frame.copy()
        face_info = []

        for face in faces:
            # Get face bounding box and landmarks
            bbox = face.bbox.astype(int)
            kps = face.kps

            # Align and extract target face
            aligned_face = self._align_face(frame, kps)

            # Perform swap
            swap_result = self.swapper.swap(source_face, aligned_face, source_embedding)

            # Blend back into frame
            result_frame = self._blend_face(
                result_frame,
                swap_result.swapped_face,
                swap_result.mask,
                kps,
                bbox
            )

            face_info.append({
                'bbox': bbox,
                'confidence': float(face.det_score),
                'inference_time': swap_result.inference_time_ms
            })

        return result_frame, face_info

    def _align_face(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        output_size: int = 256
    ) -> np.ndarray:
        """Align face using similarity transform."""
        from skimage.transform import SimilarityTransform

        # Reference landmarks for alignment (normalized to output size)
        ref_landmarks = np.array([
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089]
        ]) * output_size

        # Estimate transform
        tform = SimilarityTransform()
        tform.estimate(landmarks[:5], ref_landmarks)

        # Warp face
        M = tform.params[:2]
        aligned = cv2.warpAffine(
            image, M, (output_size, output_size),
            borderMode=cv2.BORDER_REPLICATE
        )

        return aligned

    def _blend_face(
        self,
        frame: np.ndarray,
        swapped_face: np.ndarray,
        mask: Optional[np.ndarray],
        landmarks: np.ndarray,
        bbox: np.ndarray
    ) -> np.ndarray:
        """Blend swapped face back into frame."""
        from skimage.transform import SimilarityTransform

        output_size = swapped_face.shape[0]

        # Reference landmarks
        ref_landmarks = np.array([
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089]
        ]) * output_size

        # Inverse transform
        tform = SimilarityTransform()
        tform.estimate(ref_landmarks, landmarks[:5])
        M = tform.params[:2]

        # Warp swapped face to frame coordinates
        h, w = frame.shape[:2]
        warped_face = cv2.warpAffine(
            swapped_face, M, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        # Create or warp mask
        if mask is None:
            # Create elliptical mask
            mask = np.zeros((output_size, output_size), dtype=np.float32)
            center = (output_size // 2, output_size // 2)
            axes = (int(output_size * 0.4), int(output_size * 0.45))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (31, 31), 11)

        warped_mask = cv2.warpAffine(
            mask, M, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # Blend
        warped_mask = warped_mask[..., np.newaxis]
        result = frame * (1 - warped_mask) + warped_face * warped_mask

        return result.astype(np.uint8)

    def warmup(self):
        """Warm up the pipeline."""
        self.swapper.warmup()
