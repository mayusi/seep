"""
GPU execution provider detection and management.
"""
import platform
from enum import Enum
from typing import List, Tuple, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ExecutionProvider(Enum):
    """Available execution providers."""
    TENSORRT = "TensorrtExecutionProvider"  # Fastest for NVIDIA (30-50% faster than CUDA)
    CUDA = "CUDAExecutionProvider"
    DIRECTML = "DmlExecutionProvider"
    COREML = "CoreMLExecutionProvider"
    ROCM = "ROCMExecutionProvider"
    CPU = "CPUExecutionProvider"


def get_available_providers() -> List[str]:
    """Get list of available ONNX Runtime execution providers."""
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except ImportError:
        logger.warning("onnxruntime not installed")
        return []


def get_execution_providers(
    preferred: str = "auto",
    device_id: int = 0
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Get execution providers based on system capabilities.

    Args:
        preferred: Preferred provider ("auto", "cuda", "directml", "coreml", "cpu")
        device_id: GPU device ID to use

    Returns:
        List of (provider_name, options) tuples for ONNX Runtime
    """
    available = get_available_providers()
    system = platform.system()

    # If specific provider requested
    if preferred != "auto":
        provider_map = {
            "tensorrt": ExecutionProvider.TENSORRT,
            "cuda": ExecutionProvider.CUDA,
            "directml": ExecutionProvider.DIRECTML,
            "coreml": ExecutionProvider.COREML,
            "rocm": ExecutionProvider.ROCM,
            "cpu": ExecutionProvider.CPU,
        }
        if preferred in provider_map:
            provider = provider_map[preferred]
            if provider.value in available:
                return [_get_provider_config(provider, device_id)]

    # Auto-detect best provider
    providers = []

    # Try TensorRT first (fastest for NVIDIA - 30-50% faster than CUDA)
    # BUT only if nvinfer DLL is actually available (common issue on Windows)
    if ExecutionProvider.TENSORRT.value in available:
        try:
            import ctypes
            ctypes.CDLL("nvinfer_10.dll")  # Check if TensorRT libs are installed
            providers.append(_get_provider_config(ExecutionProvider.TENSORRT, device_id))
            logger.info(f"Using TensorRT execution provider (device {device_id})")
            return providers
        except OSError:
            logger.info("TensorRT provider listed but libs not found, trying CUDA")

    # Try CUDA (NVIDIA) - but verify it actually works first
    if ExecutionProvider.CUDA.value in available:
        # Test if CUDA runtime libraries are available
        cuda_works = False
        try:
            import ctypes
            # Try to load cuBLAS which is required by onnxruntime CUDA
            ctypes.CDLL("cublas64_12.dll")
            cuda_works = True
        except OSError:
            try:
                # Try cublas64_11 for older CUDA versions
                ctypes.CDLL("cublas64_11.dll")
                cuda_works = True
            except OSError:
                logger.info("CUDA provider listed but cuBLAS DLLs not found (need CUDA 11.x or 12.x)")

        if cuda_works:
            providers.append(_get_provider_config(ExecutionProvider.CUDA, device_id))
            logger.info(f"Using CUDA execution provider (device {device_id})")
            return providers
        else:
            logger.info("CUDA DLLs missing, trying DirectML")

    # Try DirectML on Windows (any GPU via DirectX 12)
    if system == "Windows" and ExecutionProvider.DIRECTML.value in available:
        providers.append(_get_provider_config(ExecutionProvider.DIRECTML, device_id))
        logger.info(f"Using DirectML execution provider (device {device_id})")
        return providers

    # Try CoreML on macOS
    if system == "Darwin" and ExecutionProvider.COREML.value in available:
        providers.append(_get_provider_config(ExecutionProvider.COREML, device_id))
        logger.info("Using CoreML execution provider")
        return providers

    # Try ROCm on Linux (AMD)
    if system == "Linux" and ExecutionProvider.ROCM.value in available:
        providers.append(_get_provider_config(ExecutionProvider.ROCM, device_id))
        logger.info(f"Using ROCm execution provider (device {device_id})")
        return providers

    # Fallback to CPU
    providers.append(_get_provider_config(ExecutionProvider.CPU, device_id))
    logger.warning("Falling back to CPU execution provider - performance will be limited")
    return providers


def _get_provider_config(
    provider: ExecutionProvider,
    device_id: int
) -> Tuple[str, Dict[str, Any]]:
    """Get provider configuration tuple."""

    if provider == ExecutionProvider.TENSORRT:
        import os
        cache_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'cache', 'tensorrt')
        os.makedirs(cache_dir, exist_ok=True)
        return (provider.value, {
            'device_id': device_id,
            'trt_max_workspace_size': 2 * 1024 * 1024 * 1024,  # 2GB workspace
            'trt_fp16_enable': True,  # FP16 for speed
            'trt_engine_cache_enable': True,  # Cache compiled engines
            'trt_engine_cache_path': cache_dir,
        })

    elif provider == ExecutionProvider.CUDA:
        return (provider.value, {
            'device_id': device_id,
            'cudnn_conv_algo_search': 'HEURISTIC',  # Fast startup (was EXHAUSTIVE - 30s+!)
            'gpu_mem_limit': 6 * 1024 * 1024 * 1024,  # 6GB limit
            'arena_extend_strategy': 'kSameAsRequested',  # Better memory management
            'do_copy_in_default_stream': True,  # Faster transfers
        })

    elif provider == ExecutionProvider.DIRECTML:
        return (provider.value, {
            'device_id': device_id,
        })

    elif provider == ExecutionProvider.COREML:
        return (provider.value, {
            'coreml_flags': 0,
        })

    elif provider == ExecutionProvider.ROCM:
        return (provider.value, {
            'device_id': device_id,
        })

    else:  # CPU
        return (provider.value, {})


def check_gpu_available() -> Tuple[bool, str]:
    """
    Check if GPU acceleration is available.

    Returns:
        Tuple of (is_available, provider_name)
    """
    available = get_available_providers()

    if ExecutionProvider.TENSORRT.value in available:
        return True, "NVIDIA TensorRT"
    elif ExecutionProvider.CUDA.value in available:
        return True, "NVIDIA CUDA"
    elif ExecutionProvider.DIRECTML.value in available:
        return True, "DirectML"
    elif ExecutionProvider.COREML.value in available:
        return True, "Apple CoreML"
    elif ExecutionProvider.ROCM.value in available:
        return True, "AMD ROCm"

    return False, "CPU (No GPU detected)"
