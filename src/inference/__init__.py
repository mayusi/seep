"""Inference module."""

from .session_manager import SessionManager

# TensorRT support (optional)
try:
    from .tensorrt_engine import (
        TRTEngine,
        TRTSessionManager,
        TRTFaceSwapper,
        EngineConfig,
        PrecisionMode,
        InferenceStats,
        GPUMemoryMonitor,
        convert_onnx_to_trt,
        warmup_all_engines,
        benchmark_all_engines,
        TRT_AVAILABLE
    )

    __all__ = [
        'SessionManager',
        'TRTEngine',
        'TRTSessionManager',
        'TRTFaceSwapper',
        'EngineConfig',
        'PrecisionMode',
        'InferenceStats',
        'GPUMemoryMonitor',
        'convert_onnx_to_trt',
        'warmup_all_engines',
        'benchmark_all_engines',
        'TRT_AVAILABLE'
    ]
except ImportError:
    # TensorRT not available
    __all__ = ['SessionManager']
