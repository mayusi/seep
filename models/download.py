"""
Model download utility for Face Swap application.
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

# Model definitions
MODELS = {
    "inswapper_128": {
        "url": "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "filename": "inswapper_128.onnx",
        "size_mb": 554,
        "description": "Face swap model (InsightFace)"
    },
    "w600k_r50": {
        "url": "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
        "filename": "w600k_r50.onnx",
        "size_mb": 174,
        "description": "ArcFace recognition model for embeddings"
    },
    "det_10g": {
        "url": "https://huggingface.co/DeeperNetwork/SCRFD_10G_KPS/resolve/main/det_10g.onnx",
        "filename": "detection/det_10g.onnx",
        "size_mb": 16,
        "description": "RetinaFace SCRFD detector (10G)"
    },
    "2d106det": {
        "url": "https://huggingface.co/DeeperNetwork/SCRFD_10G_KPS/resolve/main/2d106det.onnx",
        "filename": "detection/2d106det.onnx",
        "size_mb": 2,
        "description": "106-point landmark detector"
    },
    "bisenet": {
        "url": "https://huggingface.co/spaces/deepfashion/fashion_parsing/resolve/main/bisenet.onnx",
        "filename": "parsing/bisenet.onnx",
        "size_mb": 50,
        "description": "BiSeNet face parsing for occlusion handling"
    },
    "codeformer": {
        "url": "https://huggingface.co/sczhou/CodeFormer/resolve/main/CodeFormer/codeformer.onnx",
        "filename": "enhancement/codeformer.onnx",
        "size_mb": 337,
        "description": "CodeFormer face enhancement"
    },
    "gfpgan": {
        "url": "https://huggingface.co/AdamCope/v2ex-7/resolve/main/gfpgan_1.4.onnx",
        "filename": "enhancement/gfpgan_1.4.onnx",
        "size_mb": 340,
        "description": "GFPGAN face enhancement"
    },
}


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""

    def update_to(self, b: int = 1, bsize: int = 1, tsize: int = None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, output_path: Path, description: str = "Downloading") -> bool:
    """
    Download a file with progress bar.

    Args:
        url: URL to download from
        output_path: Path to save file
        description: Description for progress bar

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=description) as t:
            urllib.request.urlretrieve(url, output_path, reporthook=t.update_to)

        logger.info(f"Downloaded: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def download_model(model_name: str, models_dir: Path) -> bool:
    """
    Download a specific model.

    Args:
        model_name: Name of the model to download
        models_dir: Directory to save models

    Returns:
        True if successful or already exists, False otherwise
    """
    if model_name not in MODELS:
        logger.error(f"Unknown model: {model_name}")
        return False

    model_info = MODELS[model_name]
    output_path = models_dir / model_info["filename"]

    # Create subdirectories if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if already exists
    if output_path.exists():
        logger.info(f"Model already exists: {output_path}")
        return True

    logger.info(f"Downloading {model_name} ({model_info['size_mb']} MB)...")
    return download_file(model_info["url"], output_path, model_info["description"])


def download_all_models(models_dir: Path) -> bool:
    """
    Download all required models.

    Args:
        models_dir: Directory to save models

    Returns:
        True if all downloads successful, False otherwise
    """
    models_dir.mkdir(parents=True, exist_ok=True)

    success = True
    for model_name in MODELS:
        if not download_model(model_name, models_dir):
            success = False

    return success


def check_models(models_dir: Path) -> dict:
    """
    Check which models are available.

    Args:
        models_dir: Directory containing models

    Returns:
        Dict of model_name -> exists
    """
    status = {}
    for model_name, model_info in MODELS.items():
        model_path = models_dir / model_info["filename"]
        status[model_name] = model_path.exists()
    return status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Default models directory
    models_dir = Path(__file__).parent

    print("Face Swap Model Downloader")
    print("=" * 40)

    # Check current status
    status = check_models(models_dir)
    print("\nModel Status:")
    for model_name, exists in status.items():
        status_str = "OK" if exists else "MISSING"
        print(f"  {model_name}: {status_str}")

    # Download missing models
    missing = [name for name, exists in status.items() if not exists]
    if missing:
        print(f"\nDownloading {len(missing)} missing model(s)...")
        download_all_models(models_dir)
    else:
        print("\nAll models are available!")
