"""
Configuration management for Seep By Naxte - Face Swap Application.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Tuple
from pathlib import Path


def _get_default_models_dir() -> Path:
    """Get the default models directory, checking env var first."""
    # Check if launcher set the models dir (for packaged .exe)
    env_models = os.environ.get('SEEP_MODELS_DIR')
    if env_models:
        return Path(env_models)

    # Check AppData for packaged app
    if getattr(sys, 'frozen', False):
        if sys.platform == 'win32':
            base = os.environ.get('APPDATA', os.path.expanduser('~'))
        else:
            base = os.path.expanduser('~/.config')
        return Path(base) / 'SeepByNaxte' / 'models'

    # Development: use local models folder
    return Path(__file__).parent.parent / "models"


@dataclass
class Settings:
    """Application settings for Seep By Naxte."""

    # Paths - auto-detect based on environment
    models_dir: Path = field(default_factory=_get_default_models_dir)

    # Video settings
    camera_index: int = 1  # Use Camera 1 (better quality camera)
    frame_width: int = 1280  # 720p for balance of quality and speed
    frame_height: int = 720
    target_fps: int = 30

    # Processing settings
    face_detection_score: float = 0.5  # Higher threshold = faster (less false positives)
    face_swap_enabled: bool = False  # Disabled by default - user must enable

    # GPU settings - DirectML for RTX 5070 (Blackwell not supported by CUDA onnxruntime)
    execution_provider: str = "directml"  # auto, cuda, directml, coreml, cpu
    gpu_device_id: int = 0

    # Performance - Optimized for RTX 5070 + DirectML
    skip_frames: int = 0  # Skip N frames between processing (0 = process all)
    max_faces: int = 1  # Maximum faces to process per frame
    process_scale: float = 0.75  # Scale down for faster processing (0.75 = 75%)
    detection_interval: int = 3  # Detect face every 3 frames (cached between)

    # Enhancement settings
    use_lightweight_enhance: bool = True  # Fast enhancement (5-8ms) vs GFPGAN (100ms)
    skin_smoothing: float = 0.0  # 0 = off (fast), 0.3 = subtle, 1.0 = max

    # Model paths
    inswapper_model: str = "inswapper_128.onnx"

    def get_model_path(self, model_name: str) -> Path:
        """Get full path to a model file."""
        return self.models_dir / model_name

    def ensure_models_dir(self) -> None:
        """Ensure models directory exists."""
        self.models_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
