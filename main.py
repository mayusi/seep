#!/usr/bin/env python3
"""
Real-Time Face Swap Application

A cross-platform application for real-time face swapping using deep learning.

Usage:
    python main.py              Run the GUI application
    python main.py --download   Download required models
    python main.py --check      Check system requirements

Requirements:
    - Python 3.10+
    - NVIDIA GPU with CUDA (recommended)
    - See requirements.txt for dependencies
"""

import sys
import os
import argparse
import logging
from pathlib import Path

# Setup CUDA paths FIRST before any other imports
def _setup_cuda_paths() -> None:
    """Add NVIDIA CUDA/cuDNN DLL paths to system PATH."""
    import site

    # Get all possible site-packages directories
    site_dirs = []
    try:
        site_dirs.extend(site.getsitepackages())
    except AttributeError:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_dirs.append(user_site)
    except AttributeError:
        pass

    # Also check the venv's site-packages directly
    venv_site = Path(__file__).parent / "venv" / "Lib" / "site-packages"
    if venv_site.exists():
        site_dirs.insert(0, str(venv_site))

    for site_dir in site_dirs:
        if site_dir is None:
            continue
        nvidia_path = Path(site_dir) / "nvidia"
        if nvidia_path.exists():
            # Add all bin directories to PATH and DLL search path
            for subdir in nvidia_path.iterdir():
                if subdir.is_dir():
                    bin_path = subdir / "bin"
                    if bin_path.exists():
                        os.environ["PATH"] = str(bin_path) + os.pathsep + os.environ.get("PATH", "")
                        # Use os.add_dll_directory for Python 3.8+ on Windows
                        if hasattr(os, "add_dll_directory"):
                            try:
                                os.add_dll_directory(str(bin_path))
                            except OSError:
                                pass
            break

_setup_cuda_paths()

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_execution_providers() -> None:
    """
    Set up ONNX execution providers BEFORE any model loading.

    This follows Deep-Live-Cam's pattern of configuring globals
    before importing modules that use them.
    """
    import onnxruntime
    from src import globals
    from config.settings import get_settings

    # Get available providers
    available = onnxruntime.get_available_providers()
    print(f"Available ONNX providers: {available}")

    # Priority: CUDA > DirectML > CPU
    if 'CUDAExecutionProvider' in available:
        globals.execution_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    elif 'DmlExecutionProvider' in available:
        globals.execution_providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
    else:
        globals.execution_providers = ['CPUExecutionProvider']

    print(f"Using providers: {globals.execution_providers}")

    # Set models directory in globals
    settings = get_settings()
    globals.models_dir = str(settings.models_dir)


def setup_logging(debug: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def check_requirements() -> bool:
    """Check system requirements."""
    print("Checking system requirements...")
    print("=" * 50)

    all_ok = True

    # Check Python version
    py_version = sys.version_info
    py_ok = py_version >= (3, 10)
    print(f"Python {py_version.major}.{py_version.minor}: {'OK' if py_ok else 'FAIL (need 3.10+)'}")
    all_ok = all_ok and py_ok

    # Check required packages
    packages = [
        ("numpy", "numpy"),
        ("opencv-python", "cv2"),
        ("pillow", "PIL"),
        ("onnxruntime", "onnxruntime"),
        ("mediapipe", "mediapipe"),
        ("customtkinter", "customtkinter"),
    ]

    for name, import_name in packages:
        try:
            __import__(import_name)
            print(f"{name}: OK")
        except ImportError:
            print(f"{name}: MISSING")
            all_ok = False

    # Check GPU
    print("\nGPU Status:")
    try:
        from src.core.execution import check_gpu_available
        gpu_available, gpu_name = check_gpu_available()
        print(f"  {gpu_name}")
        if not gpu_available:
            print("  Warning: No GPU detected, performance will be limited")
    except Exception as e:
        print(f"  Error checking GPU: {e}")

    # Check models
    print("\nModel Status:")
    from config.settings import get_settings
    settings = get_settings()
    model_path = settings.get_model_path(settings.inswapper_model)
    alt_model_path = settings.models_dir / "swapper" / settings.inswapper_model
    if not model_path.exists() and alt_model_path.exists():
        model_path = alt_model_path
    alt_model_path = settings.models_dir / "swapper" / settings.inswapper_model
    if not model_path.exists() and alt_model_path.exists():
        model_path = alt_model_path

    if model_path.exists():
        print(f"  {settings.inswapper_model}: OK")
    else:
        print(f"  {settings.inswapper_model}: MISSING")
        print(f"  Run: python main.py --download")
        all_ok = False

    print("=" * 50)
    print(f"Overall: {'READY' if all_ok else 'ISSUES FOUND'}")

    return all_ok


def download_models() -> bool:
    """Download required models."""
    print("Downloading models...")

    from config.settings import get_settings
    from models.download import download_all_models, check_models

    settings = get_settings()
    settings.ensure_models_dir()

    # Check current status
    status = check_models(settings.models_dir)
    print("\nCurrent status:")
    for model, exists in status.items():
        print(f"  {model}: {'OK' if exists else 'MISSING'}")

    # Download missing
    missing = [m for m, exists in status.items() if not exists]
    if missing:
        print(f"\nDownloading {len(missing)} model(s)...")
        success = download_all_models(settings.models_dir)
        if success:
            print("\nAll models downloaded successfully!")
        else:
            print("\nSome downloads failed. Please check your internet connection.")
        return success
    else:
        print("\nAll models already downloaded!")
        return True


def run_gui() -> None:
    """Run the GUI application."""

    # Setup execution providers FIRST - before any model loading
    setup_execution_providers()

    # Check if models exist
    from config.settings import get_settings
    settings = get_settings()
    model_path = settings.get_model_path(settings.inswapper_model)

    # Try alternate paths
    if not model_path.exists():
        alt_paths = [
            settings.models_dir / "swapper" / settings.inswapper_model,
            settings.models_dir / settings.inswapper_model,
            Path("models") / settings.inswapper_model,
        ]
        for alt in alt_paths:
            if alt.exists():
                model_path = alt
                break

    if not model_path.exists():
        print("Required model not found!")
        print(f"Expected: {model_path}")
        print("\nRun: python main.py --download")
        print("\nOr manually download from:")
        print("https://huggingface.co/ezioruan/inswapper_128.onnx")
        sys.exit(1)

    # Run app - now globals are configured
    # Use improved window with DLCPipeline (has swap caching for higher FPS)
    from src.ui.main_window_improved import run_improved_app
    run_improved_app()


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Real-Time Face Swap Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              Run the application
  python main.py --download   Download required models
  python main.py --check      Check system requirements
  python main.py --debug      Run with debug logging
        """
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Download required models"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check system requirements"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    setup_logging(args.debug)

    if args.check:
        check_requirements()
    elif args.download:
        download_models()
    else:
        run_gui()


if __name__ == "__main__":
    main()
