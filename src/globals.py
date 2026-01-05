"""
Global state module - Deep-Live-Cam architecture.

All shared configuration and state in one place.
"""

from typing import List, Dict, Any, Optional

# === Execution Providers ===
# Set BEFORE any model loading
execution_providers: List[str] = []
execution_threads: int = 2  # Reduced from 8 - GPU handles parallelism

# === Face State ===
# The source face object (from insightface/compat)
source_face: Any = None

# Swap enabled toggle - must be True to perform swaps
swap_enabled: bool = False

# Face mapping for multi-face scenarios
source_target_map: List[Dict[str, Any]] = []
simple_map: Dict[str, Any] = {}

# === Processing Options ===
many_faces: bool = False          # Process all detected faces
map_faces: bool = False           # Use source_target_map for specific swaps
color_correction: bool = True     # Enable color correction
mouth_mask: bool = False          # Enable mouth masking
nsfw_filter: bool = False         # Enable NSFW filtering

# Swap parameters
opacity: float = 1.0              # Blend factor (0.0-1.0)
sharpness: float = 0.0            # Sharpening amount (0.0-1.0+)

# Enhancement options - Optimized for performance
enhance_face: bool = False        # Face enhancement OFF for speed
skin_smooth: float = 0.0          # Skin smoothing OFF for speed (was 0.5)
enhanced_blending: bool = False   # Laplacian pyramid OFF for speed (was True)
laplacian_levels: int = 2         # Pyramid levels (2=fast, was 3)
fast_detection: bool = True       # Use fast detection (smaller image = faster)

# === Performance Tuning (RTX 5070 Optimized) ===
detect_every_n_frames: int = 5    # Cache face detection for N frames (1=every frame)
detection_size: int = 480         # Detection resolution (640 default, 480 faster)
use_lightweight_enhance: bool = True  # Use lightweight (5ms) vs GFPGAN (100ms)
use_swap_cache: bool = True       # Cache swap results and warp for FPS boost (40-50+ FPS)

# === Mouth Quality (Prevents Rubbery Teeth) ===
preserve_inner_mouth: bool = True   # Keep REAL teeth/tongue, only swap skin
mouth_change_threshold: float = 0.08  # Force full swap when mouth changes by this much

# === Face Tracking & Jitter Reduction ===
# Higher smoothing_factor = more jitter reduction, less responsiveness
# Lower ema_alpha = more temporal stability, slower response to fast movements
tracker_smoothing_factor: float = 0.85  # Kalman smoothing (0=none, 1=full)
tracker_ema_alpha: float = 0.25         # EMA alpha (lower = more smoothing)
tracker_min_hits: int = 2               # Min detections before track confirmed
tracker_max_age: int = 10               # Frames before track deletion

# === UI State ===
live_mirror: bool = False         # Mirror webcam preview
show_fps: bool = True             # Show FPS counter
live_resizable: bool = True       # Allow resizing preview window

# === Paths ===
source_path: Optional[str] = None
target_path: Optional[str] = None
output_path: Optional[str] = None

# === Video Options ===
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
video_encoder: Optional[str] = None
video_quality: Optional[int] = None

# === Model Paths ===
# Will be set by main.py based on settings
models_dir: Optional[str] = None
inswapper_model: str = "inswapper_128.onnx"
