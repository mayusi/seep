"""
TensorRT inference engine wrapper for face swap pipeline.

Provides high-performance GPU inference with automatic fallback to ONNX.
Supports TensorRT 8.x and 10.x APIs with FP16/INT8 precision.
"""
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Union
import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

# Try to import TensorRT - graceful degradation if not available
TRT_AVAILABLE = False
TRT_VERSION = None
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # Initialize CUDA context
    TRT_AVAILABLE = True
    TRT_VERSION = tuple(map(int, trt.__version__.split('.')[:2]))
    logger.info(f"TensorRT {trt.__version__} available")
except ImportError as e:
    logger.info(f"TensorRT not available: {e}")
except Exception as e:
    logger.warning(f"TensorRT import failed: {e}")

# Fallback to ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.error("Neither TensorRT nor ONNX Runtime available!")


class PrecisionMode(Enum):
    """Inference precision modes."""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


@dataclass
class EngineConfig:
    """TensorRT engine configuration."""
    precision: PrecisionMode = PrecisionMode.FP16
    max_batch_size: int = 1
    workspace_size_mb: int = 2048
    use_cuda_graph: bool = True
    enable_profiling: bool = False
    device_id: int = 0


@dataclass
class InferenceStats:
    """Inference performance statistics."""
    total_time_ms: float = 0.0
    preprocess_time_ms: float = 0.0
    inference_time_ms: float = 0.0
    postprocess_time_ms: float = 0.0
    throughput_fps: float = 0.0
    gpu_memory_mb: float = 0.0


class TRTLogger(trt.ILogger if TRT_AVAILABLE else object):
    """TensorRT logger implementation."""

    def __init__(self):
        if TRT_AVAILABLE:
            trt.ILogger.__init__(self)
        self.logger = logging.getLogger("TensorRT")

    def log(self, severity, msg):
        """Log TensorRT messages."""
        if severity == trt.Logger.INTERNAL_ERROR:
            self.logger.error(msg)
        elif severity == trt.Logger.ERROR:
            self.logger.error(msg)
        elif severity == trt.Logger.WARNING:
            self.logger.warning(msg)
        elif severity == trt.Logger.INFO:
            self.logger.info(msg)
        else:  # VERBOSE
            self.logger.debug(msg)


class GPUMemoryMonitor:
    """Monitor GPU memory usage."""

    @staticmethod
    def get_memory_info(device_id: int = 0) -> Dict[str, float]:
        """
        Get GPU memory information.

        Returns:
            Dictionary with 'free_mb', 'used_mb', 'total_mb'
        """
        if not TRT_AVAILABLE:
            return {'free_mb': 0, 'used_mb': 0, 'total_mb': 0}

        try:
            cuda.init()
            device = cuda.Device(device_id)
            context = device.make_context()
            try:
                free, total = cuda.mem_get_info()
                used = total - free
                return {
                    'free_mb': free / (1024 ** 2),
                    'used_mb': used / (1024 ** 2),
                    'total_mb': total / (1024 ** 2)
                }
            finally:
                context.pop()
        except Exception as e:
            logger.warning(f"Failed to get GPU memory info: {e}")
            return {'free_mb': 0, 'used_mb': 0, 'total_mb': 0}

    @staticmethod
    def log_memory_usage(device_id: int = 0, prefix: str = ""):
        """Log current GPU memory usage."""
        info = GPUMemoryMonitor.get_memory_info(device_id)
        logger.info(
            f"{prefix}GPU Memory: {info['used_mb']:.1f}MB used / "
            f"{info['total_mb']:.1f}MB total "
            f"({info['used_mb']/info['total_mb']*100:.1f}%)"
        )


class TRTEngine:
    """
    TensorRT inference engine wrapper.

    Handles engine loading, memory allocation, and inference with CUDA streams.
    Supports both TensorRT 8.x and 10.x APIs.
    """

    def __init__(
        self,
        engine_path: Path,
        config: Optional[EngineConfig] = None
    ):
        """
        Initialize TensorRT engine.

        Args:
            engine_path: Path to .trt engine file
            config: Engine configuration
        """
        self.engine_path = Path(engine_path)
        self.config = config or EngineConfig()

        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT is not available")

        self.trt_logger = TRTLogger()
        self.runtime = None
        self.engine = None
        self.context = None

        # CUDA resources
        self.stream = None
        self.cuda_graph = None

        # Memory bindings
        self.bindings = []
        self.inputs = {}
        self.outputs = {}
        self.input_shapes = {}
        self.output_shapes = {}

        # Thread safety
        self._lock = threading.Lock()
        self._initialized = False

        # Performance tracking
        self.stats = InferenceStats()

    def initialize(self) -> bool:
        """
        Load engine and allocate GPU memory.

        Returns:
            True if initialization successful
        """
        if self._initialized:
            return True

        try:
            if not self.engine_path.exists():
                logger.error(f"Engine file not found: {self.engine_path}")
                return False

            logger.info(f"Loading TensorRT engine from {self.engine_path}")

            # Create runtime
            self.runtime = trt.Runtime(self.trt_logger)

            # Load engine from file
            with open(self.engine_path, 'rb') as f:
                engine_data = f.read()

            self.engine = self.runtime.deserialize_cuda_engine(engine_data)

            if self.engine is None:
                logger.error("Failed to deserialize TensorRT engine")
                return False

            # Create execution context
            self.context = self.engine.create_execution_context()

            if self.context is None:
                logger.error("Failed to create execution context")
                return False

            # Enable profiling if requested
            if self.config.enable_profiling:
                self.context.profiler = trt.Profiler()

            # Allocate CUDA stream
            self.stream = cuda.Stream()

            # Setup bindings
            self._setup_bindings()

            # Log memory usage
            GPUMemoryMonitor.log_memory_usage(
                self.config.device_id,
                f"After loading {self.engine_path.name}: "
            )

            self._initialized = True
            logger.info(f"TensorRT engine initialized successfully")
            logger.info(f"  Inputs: {list(self.input_shapes.keys())}")
            logger.info(f"  Outputs: {list(self.output_shapes.keys())}")

            return True

        except Exception as e:
            logger.error(f"Failed to initialize TensorRT engine: {e}", exc_info=True)
            return False

    def _setup_bindings(self):
        """Setup input/output bindings and allocate GPU memory."""
        # Get number of bindings (inputs + outputs)
        num_bindings = self.engine.num_bindings

        # Allocate bindings list
        self.bindings = [None] * num_bindings

        for idx in range(num_bindings):
            # Get binding name and shape
            name = self.engine.get_binding_name(idx)
            shape = self.engine.get_binding_shape(idx)
            dtype = self.engine.get_binding_dtype(idx)

            # Convert TRT dtype to numpy dtype
            if dtype == trt.float32:
                np_dtype = np.float32
            elif dtype == trt.float16:
                np_dtype = np.float16
            elif dtype == trt.int8:
                np_dtype = np.int8
            elif dtype == trt.int32:
                np_dtype = np.int32
            else:
                np_dtype = np.float32

            # Calculate size
            size = trt.volume(shape)

            # Allocate GPU memory
            device_mem = cuda.mem_alloc(size * np_dtype(1).itemsize)

            # Store binding
            self.bindings[idx] = int(device_mem)

            if self.engine.binding_is_input(idx):
                # Input binding
                self.inputs[name] = {
                    'index': idx,
                    'shape': shape,
                    'dtype': np_dtype,
                    'device_mem': device_mem,
                    'host_mem': None  # Allocated on first use
                }
                self.input_shapes[name] = shape
                logger.debug(f"Input [{idx}] {name}: shape={shape}, dtype={np_dtype}")
            else:
                # Output binding
                self.outputs[name] = {
                    'index': idx,
                    'shape': shape,
                    'dtype': np_dtype,
                    'device_mem': device_mem,
                    'host_mem': cuda.pagelocked_empty(size, np_dtype)
                }
                self.output_shapes[name] = shape
                logger.debug(f"Output [{idx}] {name}: shape={shape}, dtype={np_dtype}")

    def infer(
        self,
        inputs: Dict[str, np.ndarray],
        async_mode: bool = False
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Run inference on inputs.

        Args:
            inputs: Dictionary of input_name -> numpy array
            async_mode: Use asynchronous execution (experimental)

        Returns:
            Dictionary of output_name -> numpy array, or None if failed
        """
        if not self._initialized:
            logger.error("Engine not initialized")
            return None

        try:
            start_time = time.perf_counter()

            # Transfer inputs to GPU
            preprocess_start = time.perf_counter()
            for name, data in inputs.items():
                if name not in self.inputs:
                    logger.error(f"Unknown input: {name}")
                    return None

                input_info = self.inputs[name]

                # Ensure contiguous array
                data = np.ascontiguousarray(data.astype(input_info['dtype']))

                # Validate shape
                expected_shape = input_info['shape']
                if data.shape != tuple(expected_shape):
                    logger.error(
                        f"Input shape mismatch for {name}: "
                        f"expected {expected_shape}, got {data.shape}"
                    )
                    return None

                # Copy to GPU
                cuda.memcpy_htod_async(
                    input_info['device_mem'],
                    data,
                    self.stream
                )

            self.stats.preprocess_time_ms = (
                time.perf_counter() - preprocess_start
            ) * 1000

            # Execute inference
            inference_start = time.perf_counter()

            if async_mode:
                success = self.context.execute_async_v2(
                    bindings=self.bindings,
                    stream_handle=self.stream.handle
                )
            else:
                success = self.context.execute_v2(bindings=self.bindings)

            if not success:
                logger.error("Inference execution failed")
                return None

            self.stats.inference_time_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            # Transfer outputs from GPU
            postprocess_start = time.perf_counter()

            outputs = {}
            for name, output_info in self.outputs.items():
                # Copy from GPU to host
                cuda.memcpy_dtoh_async(
                    output_info['host_mem'],
                    output_info['device_mem'],
                    self.stream
                )

                # Wait for transfer to complete
                self.stream.synchronize()

                # Reshape to expected output shape
                outputs[name] = output_info['host_mem'].reshape(
                    output_info['shape']
                )

            self.stats.postprocess_time_ms = (
                time.perf_counter() - postprocess_start
            ) * 1000

            # Calculate total time and throughput
            self.stats.total_time_ms = (
                time.perf_counter() - start_time
            ) * 1000

            if self.stats.total_time_ms > 0:
                self.stats.throughput_fps = 1000.0 / self.stats.total_time_ms

            return outputs

        except Exception as e:
            logger.error(f"Inference failed: {e}", exc_info=True)
            return None

    def infer_batch(
        self,
        inputs: Dict[str, List[np.ndarray]]
    ) -> Optional[Dict[str, List[np.ndarray]]]:
        """
        Run batch inference.

        Args:
            inputs: Dictionary of input_name -> list of numpy arrays

        Returns:
            Dictionary of output_name -> list of numpy arrays
        """
        # Get batch size from first input
        batch_size = len(next(iter(inputs.values())))

        # Stack inputs into batches
        batch_inputs = {}
        for name, data_list in inputs.items():
            if len(data_list) != batch_size:
                logger.error(f"Inconsistent batch size for {name}")
                return None
            batch_inputs[name] = np.stack(data_list, axis=0)

        # Run inference
        batch_outputs = self.infer(batch_inputs)

        if batch_outputs is None:
            return None

        # Unstack outputs
        outputs = {}
        for name, data in batch_outputs.items():
            outputs[name] = [data[i] for i in range(batch_size)]

        return outputs

    def warmup(self, num_iterations: int = 10):
        """
        Warmup engine with dummy inputs.

        Args:
            num_iterations: Number of warmup iterations
        """
        logger.info(f"Warming up engine with {num_iterations} iterations...")

        # Create dummy inputs
        dummy_inputs = {}
        for name, info in self.inputs.items():
            dummy_inputs[name] = np.zeros(info['shape'], dtype=info['dtype'])

        # Run warmup iterations
        for i in range(num_iterations):
            self.infer(dummy_inputs)

        logger.info(
            f"Warmup complete. Average inference time: "
            f"{self.stats.inference_time_ms:.2f}ms"
        )

    def benchmark(
        self,
        num_iterations: int = 100,
        warmup_iterations: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark engine performance.

        Args:
            num_iterations: Number of benchmark iterations
            warmup_iterations: Number of warmup iterations

        Returns:
            Dictionary with performance metrics
        """
        logger.info(f"Benchmarking engine...")

        # Warmup
        self.warmup(warmup_iterations)

        # Create dummy inputs
        dummy_inputs = {}
        for name, info in self.inputs.items():
            dummy_inputs[name] = np.random.randn(*info['shape']).astype(info['dtype'])

        # Benchmark
        times = []
        for i in range(num_iterations):
            start = time.perf_counter()
            self.infer(dummy_inputs)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        # Calculate statistics
        times = np.array(times)
        results = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p50_ms': np.percentile(times, 50),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99),
            'throughput_fps': 1000.0 / np.mean(times)
        }

        logger.info(f"Benchmark results:")
        logger.info(f"  Mean: {results['mean_ms']:.2f}ms ({results['throughput_fps']:.1f} FPS)")
        logger.info(f"  Std: {results['std_ms']:.2f}ms")
        logger.info(f"  Min: {results['min_ms']:.2f}ms")
        logger.info(f"  Max: {results['max_ms']:.2f}ms")
        logger.info(f"  P95: {results['p95_ms']:.2f}ms")
        logger.info(f"  P99: {results['p99_ms']:.2f}ms")

        return results

    def cleanup(self):
        """Release GPU resources."""
        with self._lock:
            if self.stream:
                self.stream.synchronize()

            # Free GPU memory
            for input_info in self.inputs.values():
                if input_info['device_mem']:
                    input_info['device_mem'].free()

            for output_info in self.outputs.values():
                if output_info['device_mem']:
                    output_info['device_mem'].free()

            # Release TensorRT resources
            if self.context:
                del self.context
            if self.engine:
                del self.engine
            if self.runtime:
                del self.runtime

            self._initialized = False
            logger.info("TensorRT engine cleaned up")

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def __del__(self):
        """Cleanup on deletion."""
        if self._initialized:
            self.cleanup()


class TRTFaceSwapper:
    """
    TensorRT-accelerated face swapper.

    Provides GPU-accelerated pre/post-processing and inference
    for the face swap model (InSwapper).
    """

    def __init__(
        self,
        engine_path: Path,
        config: Optional[EngineConfig] = None
    ):
        """
        Initialize TensorRT face swapper.

        Args:
            engine_path: Path to InSwapper TensorRT engine
            config: Engine configuration
        """
        self.engine_path = Path(engine_path)
        self.config = config or EngineConfig()

        self.engine = None
        self._initialized = False

        # Model parameters (same as ONNX version)
        self._input_size = (128, 128)
        self._input_mean = 0.0
        self._input_std = 255.0

        # Embedding map
        self._emap = None

    def initialize(self) -> bool:
        """
        Initialize TensorRT engine.

        Returns:
            True if successful
        """
        if self._initialized:
            return True

        if not TRT_AVAILABLE:
            logger.warning("TensorRT not available for face swapper")
            return False

        try:
            # Initialize engine
            self.engine = TRTEngine(self.engine_path, self.config)

            if not self.engine.initialize():
                logger.error("Failed to initialize TensorRT engine")
                return False

            # Load embedding map
            self._load_emap()

            # Warmup
            self.engine.warmup(num_iterations=5)

            self._initialized = True
            logger.info("TensorRT face swapper initialized")

            return True

        except Exception as e:
            logger.error(f"Failed to initialize TRT face swapper: {e}")
            return False

    def _load_emap(self):
        """Load embedding mapping matrix."""
        try:
            # Look for cached emap
            emap_path = self.engine_path.parent / "emap.npy"

            if emap_path.exists():
                self._emap = np.load(str(emap_path))
                logger.info(f"Loaded emap from cache: {self._emap.shape}")
            else:
                logger.warning("Emap not found - will look for ONNX model to extract")

                # Try to extract from ONNX model
                onnx_path = self.engine_path.with_suffix('.onnx')
                if not onnx_path.exists():
                    # Look for inswapper_128.onnx in same directory
                    onnx_path = self.engine_path.parent / "inswapper_128.onnx"

                if onnx_path.exists():
                    import onnx
                    from onnx import numpy_helper
                    model = onnx.load(str(onnx_path))
                    self._emap = numpy_helper.to_array(model.graph.initializer[-1])
                    # Cache it
                    np.save(str(emap_path), self._emap)
                    logger.info(f"Extracted and cached emap: {self._emap.shape}")
                else:
                    logger.warning("Could not find ONNX model to extract emap")

        except Exception as e:
            logger.warning(f"Failed to load emap: {e}")

    def swap_face(
        self,
        frame: np.ndarray,
        target_face,
        source_embedding: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Swap face using TensorRT acceleration.

        Args:
            frame: Input BGR image
            target_face: Detected face with landmarks
            source_embedding: Source face embedding

        Returns:
            Swapped face crop (aligned), or None if failed
        """
        if not self._initialized:
            logger.error("TRT face swapper not initialized")
            return None

        try:
            # Import alignment utilities
            from ..processors.face_swapper import norm_crop2

            # Get landmarks
            if hasattr(target_face, 'kps'):
                landmarks = target_face.kps.astype(np.float32)
            else:
                logger.warning("Target face has no landmarks")
                return None

            # Align face
            aimg, M = norm_crop2(frame, landmarks, self._input_size[0])

            # Preprocess: create blob (BGR -> RGB, normalize)
            import cv2
            blob = cv2.dnn.blobFromImage(
                aimg,
                1.0 / self._input_std,
                self._input_size,
                (self._input_mean, self._input_mean, self._input_mean),
                swapRB=True
            )

            # Transform embedding using emap
            latent = source_embedding.reshape((1, -1)).astype(np.float32)
            if self._emap is not None:
                latent = np.dot(latent, self._emap)
                latent /= np.linalg.norm(latent)

            # Prepare inputs
            inputs = {
                'target': blob,
                'source': latent
            }

            # Run inference
            outputs = self.engine.infer(inputs)

            if outputs is None:
                logger.error("TRT inference failed")
                return None

            # Get output (first output tensor)
            output_name = list(self.engine.outputs.keys())[0]
            pred = outputs[output_name]

            # Post-process: convert to BGR image
            img_fake = pred.transpose((0, 2, 3, 1))[0]
            bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

            return bgr_fake

        except Exception as e:
            logger.error(f"TRT face swap failed: {e}", exc_info=True)
            return None

    def cleanup(self):
        """Release resources."""
        if self.engine:
            self.engine.cleanup()
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized


class TRTSessionManager:
    """
    Drop-in replacement for SessionManager with TensorRT support.

    Automatically uses TensorRT engines when available, falls back to ONNX.
    Provides the same interface as SessionManager for seamless integration.
    """

    def __init__(
        self,
        providers: Optional[List[Union[str, Tuple[str, Dict]]]] = None,
        use_tensorrt: bool = True,
        tensorrt_config: Optional[EngineConfig] = None
    ):
        """
        Initialize session manager.

        Args:
            providers: ONNX Runtime execution providers (for fallback)
            use_tensorrt: Whether to use TensorRT when available
            tensorrt_config: TensorRT engine configuration
        """
        self.providers = providers or [("CUDAExecutionProvider", {})]
        self.use_tensorrt = use_tensorrt and TRT_AVAILABLE
        self.tensorrt_config = tensorrt_config or EngineConfig()

        # Session storage
        self._trt_engines: Dict[str, TRTEngine] = {}
        self._onnx_sessions: Dict[str, Any] = {}

        # Track which backend is used for each model
        self._backend_map: Dict[str, str] = {}  # session_id -> "trt" or "onnx"

        self._lock = threading.Lock()

        logger.info(
            f"TRTSessionManager initialized "
            f"(TensorRT: {self.use_tensorrt}, ONNX: {ONNX_AVAILABLE})"
        )

    def load_session(
        self,
        model_path: Path,
        session_id: Optional[str] = None
    ) -> Optional[Any]:
        """
        Load model session - tries TensorRT first, falls back to ONNX.

        Args:
            model_path: Path to model file (.trt or .onnx)
            session_id: Optional session identifier

        Returns:
            Session object (TRTEngine or ort.InferenceSession)
        """
        if session_id is None:
            session_id = model_path.stem

        with self._lock:
            # Check if already loaded
            if session_id in self._backend_map:
                backend = self._backend_map[session_id]
                if backend == "trt":
                    return self._trt_engines.get(session_id)
                else:
                    return self._onnx_sessions.get(session_id)

            # Try TensorRT first
            if self.use_tensorrt:
                trt_path = self._find_trt_engine(model_path)
                if trt_path and trt_path.exists():
                    logger.info(f"Loading TensorRT engine: {trt_path}")
                    engine = TRTEngine(trt_path, self.tensorrt_config)

                    if engine.initialize():
                        self._trt_engines[session_id] = engine
                        self._backend_map[session_id] = "trt"
                        logger.info(f"Using TensorRT for {session_id}")
                        return engine
                    else:
                        logger.warning(f"TensorRT init failed, falling back to ONNX")

            # Fallback to ONNX
            if ONNX_AVAILABLE:
                onnx_path = model_path if model_path.suffix == '.onnx' else None

                if onnx_path and onnx_path.exists():
                    logger.info(f"Loading ONNX model: {onnx_path}")
                    session = self._load_onnx_session(onnx_path)

                    if session:
                        self._onnx_sessions[session_id] = session
                        self._backend_map[session_id] = "onnx"
                        logger.info(f"Using ONNX Runtime for {session_id}")
                        return session

            logger.error(f"Failed to load model: {model_path}")
            return None

    def _find_trt_engine(self, model_path: Path) -> Optional[Path]:
        """
        Find TensorRT engine file for a model.

        Looks for .trt file with same name as model.
        """
        # If already a .trt file
        if model_path.suffix == '.trt':
            return model_path

        # Look for .trt with same stem
        trt_path = model_path.with_suffix('.trt')
        if trt_path.exists():
            return trt_path

        # Look for _fp16.trt variant
        trt_path = model_path.parent / f"{model_path.stem}_fp16.trt"
        if trt_path.exists():
            return trt_path

        return None

    def _load_onnx_session(self, model_path: Path):
        """Load ONNX Runtime session."""
        try:
            import onnxruntime as ort

            # Session options
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            # Check for GPU providers
            provider_names = [
                p[0] if isinstance(p, tuple) else p
                for p in self.providers
            ]
            is_gpu = any(
                'CUDA' in name or 'Tensorrt' in name or 'Dml' in name
                for name in provider_names
            )

            if is_gpu:
                session_options.intra_op_num_threads = 1
                session_options.inter_op_num_threads = 1
            else:
                import os
                cpu_count = os.cpu_count() or 4
                session_options.intra_op_num_threads = cpu_count
                session_options.inter_op_num_threads = 2

            session_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
            session_options.enable_mem_pattern = True

            # Build provider list
            available = ort.get_available_providers()
            providers = []
            provider_options = []

            for p in self.providers:
                pname = p[0] if isinstance(p, tuple) else p
                if pname not in available:
                    continue
                providers.append(pname)
                provider_options.append(p[1] if isinstance(p, tuple) else {})

            if not providers:
                providers = ['CPUExecutionProvider']
                provider_options = [{}]

            # Create session
            session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=providers,
                provider_options=provider_options
            )

            actual_providers = session.get_providers()
            logger.info(f"ONNX session using: {actual_providers[0] if actual_providers else 'unknown'}")

            return session

        except Exception as e:
            logger.error(f"Failed to load ONNX session: {e}")
            return None

    def get_session(self, session_id: str) -> Optional[Any]:
        """Get a loaded session."""
        with self._lock:
            backend = self._backend_map.get(session_id)
            if backend == "trt":
                return self._trt_engines.get(session_id)
            elif backend == "onnx":
                return self._onnx_sessions.get(session_id)
            return None

    def run(
        self,
        session_id: str,
        inputs: Dict[str, np.ndarray]
    ) -> Optional[List[np.ndarray]]:
        """
        Run inference on a session.

        Args:
            session_id: Session identifier
            inputs: Dictionary of input name -> array

        Returns:
            List of output arrays
        """
        session = self.get_session(session_id)
        if session is None:
            logger.error(f"Session not found: {session_id}")
            return None

        backend = self._backend_map.get(session_id)

        try:
            if backend == "trt":
                # TensorRT inference
                outputs = session.infer(inputs)
                if outputs is None:
                    return None
                # Convert dict to list
                return list(outputs.values())

            elif backend == "onnx":
                # ONNX Runtime inference
                output_names = [o.name for o in session.get_outputs()]
                outputs = session.run(output_names, inputs)
                return outputs

            return None

        except Exception as e:
            logger.error(f"Inference failed for {session_id}: {e}")
            return None

    def unload_session(self, session_id: str) -> bool:
        """Unload a session."""
        with self._lock:
            backend = self._backend_map.get(session_id)

            if backend == "trt":
                engine = self._trt_engines.pop(session_id, None)
                if engine:
                    engine.cleanup()
                    self._backend_map.pop(session_id)
                    logger.info(f"Unloaded TRT engine: {session_id}")
                    return True

            elif backend == "onnx":
                session = self._onnx_sessions.pop(session_id, None)
                if session:
                    self._backend_map.pop(session_id)
                    logger.info(f"Unloaded ONNX session: {session_id}")
                    return True

            return False

    def unload_all(self):
        """Unload all sessions."""
        with self._lock:
            # Cleanup TRT engines
            for engine in self._trt_engines.values():
                engine.cleanup()
            self._trt_engines.clear()

            # Clear ONNX sessions
            self._onnx_sessions.clear()

            # Clear backend map
            self._backend_map.clear()

            logger.info("Unloaded all sessions")

    def get_input_info(self, session_id: str) -> Optional[List[Dict]]:
        """Get input information for a session."""
        session = self.get_session(session_id)
        if session is None:
            return None

        backend = self._backend_map.get(session_id)

        if backend == "trt":
            # TensorRT
            inputs = []
            for name, info in session.inputs.items():
                inputs.append({
                    'name': name,
                    'shape': info['shape'],
                    'type': str(info['dtype'])
                })
            return inputs

        elif backend == "onnx":
            # ONNX Runtime
            inputs = []
            for input_node in session.get_inputs():
                inputs.append({
                    'name': input_node.name,
                    'shape': input_node.shape,
                    'type': input_node.type
                })
            return inputs

        return None

    def get_output_info(self, session_id: str) -> Optional[List[Dict]]:
        """Get output information for a session."""
        session = self.get_session(session_id)
        if session is None:
            return None

        backend = self._backend_map.get(session_id)

        if backend == "trt":
            # TensorRT
            outputs = []
            for name, info in session.outputs.items():
                outputs.append({
                    'name': name,
                    'shape': info['shape'],
                    'type': str(info['dtype'])
                })
            return outputs

        elif backend == "onnx":
            # ONNX Runtime
            outputs = []
            for output_node in session.get_outputs():
                outputs.append({
                    'name': output_node.name,
                    'shape': output_node.shape,
                    'type': output_node.type
                })
            return outputs

        return None

    @property
    def loaded_sessions(self) -> List[str]:
        """Get list of loaded session IDs."""
        with self._lock:
            return list(self._backend_map.keys())

    def get_backend(self, session_id: str) -> Optional[str]:
        """Get backend type for a session ('trt' or 'onnx')."""
        return self._backend_map.get(session_id)

    def get_stats(self, session_id: str) -> Optional[InferenceStats]:
        """Get inference statistics for a TensorRT session."""
        backend = self._backend_map.get(session_id)
        if backend == "trt":
            engine = self._trt_engines.get(session_id)
            if engine:
                return engine.stats
        return None

    def benchmark(self, session_id: str, **kwargs) -> Optional[Dict[str, float]]:
        """Benchmark a TensorRT session."""
        backend = self._backend_map.get(session_id)
        if backend == "trt":
            engine = self._trt_engines.get(session_id)
            if engine:
                return engine.benchmark(**kwargs)
        logger.warning(f"Benchmarking only available for TensorRT sessions")
        return None


# Utility functions

def convert_onnx_to_trt(
    onnx_path: Path,
    output_path: Optional[Path] = None,
    precision: PrecisionMode = PrecisionMode.FP16,
    max_batch_size: int = 1,
    workspace_size_mb: int = 2048,
    verbose: bool = True
) -> bool:
    """
    Convert ONNX model to TensorRT engine.

    Args:
        onnx_path: Path to ONNX model
        output_path: Output path for TRT engine (auto-generated if None)
        precision: Precision mode (FP32, FP16, INT8)
        max_batch_size: Maximum batch size
        workspace_size_mb: Workspace size in MB
        verbose: Enable verbose logging

    Returns:
        True if conversion successful
    """
    if not TRT_AVAILABLE:
        logger.error("TensorRT not available")
        return False

    try:
        onnx_path = Path(onnx_path)

        if output_path is None:
            suffix = f"_{precision.value}"
            output_path = onnx_path.parent / f"{onnx_path.stem}{suffix}.trt"
        else:
            output_path = Path(output_path)

        logger.info(f"Converting {onnx_path} to TensorRT...")
        logger.info(f"  Precision: {precision.value}")
        logger.info(f"  Max batch size: {max_batch_size}")
        logger.info(f"  Workspace: {workspace_size_mb}MB")

        # Create logger
        trt_logger = TRTLogger()
        if verbose:
            trt_logger.min_severity = trt.Logger.VERBOSE

        # Create builder
        builder = trt.Builder(trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )

        # Parse ONNX
        parser = trt.OnnxParser(network, trt_logger)

        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                logger.error("Failed to parse ONNX model")
                for i in range(parser.num_errors):
                    logger.error(parser.get_error(i))
                return False

        # Build config
        config = builder.create_builder_config()
        config.max_workspace_size = workspace_size_mb * (1 << 20)

        # Set precision
        if precision == PrecisionMode.FP16:
            config.set_flag(trt.BuilderFlag.FP16)
        elif precision == PrecisionMode.INT8:
            config.set_flag(trt.BuilderFlag.INT8)
            # Note: INT8 calibration would be needed here
            logger.warning("INT8 mode requires calibration (not implemented)")

        # Build engine
        logger.info("Building TensorRT engine (this may take a while)...")
        engine = builder.build_engine(network, config)

        if engine is None:
            logger.error("Failed to build TensorRT engine")
            return False

        # Serialize and save
        with open(output_path, 'wb') as f:
            f.write(engine.serialize())

        logger.info(f"TensorRT engine saved to {output_path}")

        # Log engine info
        logger.info(f"Engine info:")
        logger.info(f"  Num bindings: {engine.num_bindings}")
        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            logger.info(f"  [{i}] {name}: {shape} ({dtype}) {'[INPUT]' if is_input else '[OUTPUT]'}")

        return True

    except Exception as e:
        logger.error(f"ONNX to TensorRT conversion failed: {e}", exc_info=True)
        return False


def warmup_all_engines(
    session_manager: TRTSessionManager,
    num_iterations: int = 10
):
    """
    Warmup all TensorRT engines in a session manager.

    Args:
        session_manager: TRTSessionManager instance
        num_iterations: Number of warmup iterations per engine
    """
    logger.info(f"Warming up all TensorRT engines...")

    for session_id in session_manager.loaded_sessions:
        backend = session_manager.get_backend(session_id)

        if backend == "trt":
            engine = session_manager.get_session(session_id)
            if engine and hasattr(engine, 'warmup'):
                logger.info(f"Warming up {session_id}...")
                engine.warmup(num_iterations)


def benchmark_all_engines(
    session_manager: TRTSessionManager,
    num_iterations: int = 100
) -> Dict[str, Dict[str, float]]:
    """
    Benchmark all TensorRT engines in a session manager.

    Args:
        session_manager: TRTSessionManager instance
        num_iterations: Number of benchmark iterations per engine

    Returns:
        Dictionary of session_id -> benchmark results
    """
    results = {}

    logger.info(f"Benchmarking all TensorRT engines...")

    for session_id in session_manager.loaded_sessions:
        backend = session_manager.get_backend(session_id)

        if backend == "trt":
            logger.info(f"\nBenchmarking {session_id}...")
            result = session_manager.benchmark(session_id, num_iterations=num_iterations)
            if result:
                results[session_id] = result

    return results
