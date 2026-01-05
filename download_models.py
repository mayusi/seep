"""
Advanced Face Swap Model Downloader

Downloads all required models for the professional-grade face swap pipeline.
Models are sourced from public repositories (InsightFace, FaceFusion, etc.)
"""
import os
import sys
import hashlib
import requests
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Model definitions with download URLs and checksums
# Using verified working HuggingFace URLs (December 2024)
MODELS = {
    # Detection models - from verified HuggingFace mirrors
    "detection/det_10g.onnx": {
        "url": "https://huggingface.co/kunkunlin1221/face-detection_scrfd-10g-gnkps/resolve/main/scrfd_10g_gnkps_fp32.onnx",
        "alt_url": "https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx",
        "size": 16_300_000,
        "description": "RetinaFace SCRFD face detector"
    },
    "detection/2d106det.onnx": {
        "url": "https://github.com/yakhyo/uniface/releases/download/weights/2d106det.onnx",
        "size": 5_000_000,
        "description": "106-point facial landmark detector"
    },

    # Recognition models - ArcFace (from public GitHub release)
    "recognition/w600k_r50.onnx": {
        "url": "https://github.com/yakhyo/uniface/releases/download/weights/w600k_r50.onnx",
        "size": 174_000_000,
        "description": "ArcFace face embedding model"
    },

    # Face swap model - from verified HuggingFace sources
    "swapper/inswapper_128.onnx": {
        "url": "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "alt_url": "https://huggingface.co/thebiglaskowski/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "size": 554_000_000,
        "description": "InsightFace face swapper model"
    },

    # Face parsing models - from GitHub releases (public, no auth required)
    "parsing/bisenet.onnx": {
        "url": "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.onnx",
        "alt_url": "https://github.com/yakhyo/face-parsing/releases/download/v0.0.2/resnet34.onnx",
        "size": 50_000_000,
        "description": "BiSeNet face parsing (19 classes)"
    },

    # Enhancement models - from verified HuggingFace sources
    "enhancement/codeformer.onnx": {
        "url": "https://huggingface.co/yuvraj108c/codeformer-onnx/resolve/main/codeformer.onnx",
        "alt_url": "https://huggingface.co/bluefoxcreation/Codeformer-ONNX/resolve/main/codeformer.onnx",
        "size": 337_000_000,
        "description": "CodeFormer face restoration",
        "optional": True
    },
    "enhancement/codeformer_fp16.onnx": {
        "url": "https://huggingface.co/Oil3/faster_codeformer_onnx/resolve/main/CodeFormerFP16.onnx",
        "size": 189_000_000,
        "description": "CodeFormer FP16 (faster, smaller)",
        "optional": True
    },
    "enhancement/gfpgan_1.4.onnx": {
        "url": "https://huggingface.co/Meeperomi/GFPGANv1.4-onnx/resolve/main/GFPGANv1.4.onnx",
        "size": 340_000_000,
        "description": "GFPGAN 1.4 face restoration",
        "optional": True
    }
}


def get_models_dir() -> Path:
    """Get the models directory path."""
    return Path(__file__).parent / "models"


def download_file(url: str, dest_path: Path, description: str = "", alt_url: str = None) -> bool:
    """
    Download a file with progress bar.

    Args:
        url: Download URL
        dest_path: Destination file path
        description: Description for progress bar
        alt_url: Alternative URL to try if primary fails

    Returns:
        True if successful
    """
    urls_to_try = [url]
    if alt_url:
        urls_to_try.append(alt_url)

    for try_url in urls_to_try:
        try:
            # Create parent directory
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            # Check if file already exists
            if dest_path.exists():
                logger.info(f"  Already exists: {dest_path.name}")
                return True

            # Start download
            response = requests.get(try_url, stream=True, timeout=30, allow_redirects=True)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            # Download with progress bar
            with open(dest_path, 'wb') as f:
                with tqdm(
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    desc=f"  {dest_path.name}",
                    ncols=80
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            logger.info(f"  Downloaded: {dest_path.name}")
            return True

        except requests.exceptions.RequestException as e:
            logger.warning(f"  Failed from {try_url}: {e}")
            if dest_path.exists():
                dest_path.unlink()
            continue
        except Exception as e:
            logger.error(f"  Error downloading {dest_path.name}: {e}")
            if dest_path.exists():
                dest_path.unlink()
            continue

    logger.error(f"  All download attempts failed for {dest_path.name}")
    return False


def verify_model(path: Path, expected_size: int, tolerance: float = 0.1) -> bool:
    """
    Verify a model file exists and has reasonable size.

    Args:
        path: Model file path
        expected_size: Expected file size in bytes
        tolerance: Size tolerance (0.1 = 10%)

    Returns:
        True if valid
    """
    if not path.exists():
        return False

    actual_size = path.stat().st_size
    min_size = int(expected_size * (1 - tolerance))
    max_size = int(expected_size * (1 + tolerance))

    return min_size <= actual_size <= max_size


def download_all_models(force: bool = False) -> Dict[str, bool]:
    """
    Download all required models.

    Args:
        force: Force re-download even if files exist

    Returns:
        Dict of model paths to success status
    """
    models_dir = get_models_dir()
    results = {}

    logger.info("=" * 60)
    logger.info("Advanced Face Swap - Model Downloader")
    logger.info("=" * 60)
    logger.info(f"Models directory: {models_dir}")
    logger.info("")

    total_size = sum(m["size"] for m in MODELS.values())
    logger.info(f"Total download size: ~{total_size / 1_000_000_000:.1f} GB")
    logger.info("")

    for rel_path, info in MODELS.items():
        dest_path = models_dir / rel_path

        logger.info(f"{info['description']}:")

        # Check if already exists and valid
        if not force and verify_model(dest_path, info["size"]):
            logger.info(f"  Already exists: {dest_path.name}")
            results[rel_path] = True
            continue

        # Download
        alt_url = info.get("alt_url")
        success = download_file(info["url"], dest_path, info["description"], alt_url=alt_url)
        results[rel_path] = success

        if success:
            # Verify download
            if not verify_model(dest_path, info["size"]):
                logger.warning(f"  Warning: File size doesn't match expected")

        logger.info("")

    # Summary
    logger.info("=" * 60)
    successful = sum(1 for v in results.values() if v)
    logger.info(f"Downloaded {successful}/{len(MODELS)} models successfully")

    if successful < len(MODELS):
        failed = [k for k, v in results.items() if not v]
        logger.error("Failed models:")
        for path in failed:
            logger.error(f"  - {path}")

    return results


def check_models() -> Dict[str, bool]:
    """
    Check which models are available.

    Returns:
        Dict of model paths to availability status
    """
    models_dir = get_models_dir()
    results = {}

    logger.info("Checking available models...")
    logger.info("")

    for rel_path, info in MODELS.items():
        dest_path = models_dir / rel_path
        available = verify_model(dest_path, info["size"])
        results[rel_path] = available

        status = "OK" if available else "MISSING"
        logger.info(f"  [{status}] {info['description']}: {rel_path}")

    return results


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Download face swap models")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    parser.add_argument("--check", action="store_true", help="Check available models")
    args = parser.parse_args()

    if args.check:
        results = check_models()
        available = sum(1 for v in results.values() if v)
        print(f"\n{available}/{len(MODELS)} models available")
        sys.exit(0 if available == len(MODELS) else 1)
    else:
        results = download_all_models(force=args.force)
        successful = sum(1 for v in results.values() if v)
        sys.exit(0 if successful == len(MODELS) else 1)


if __name__ == "__main__":
    main()
