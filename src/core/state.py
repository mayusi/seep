"""
Global application state manager.
"""
from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np
import threading


@dataclass
class AppState:
    """Global application state."""

    # Source face (the target identity to swap to)
    source_face: Optional[Any] = None
    source_embedding: Optional[np.ndarray] = None
    source_image: Optional[np.ndarray] = None

    # Processing state
    is_running: bool = False
    is_swapping: bool = False

    # Performance metrics
    current_fps: float = 0.0
    processing_time_ms: float = 0.0

    # Thread safety
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set_source_face(self, face: Any, embedding: np.ndarray, image: np.ndarray) -> None:
        """Set the source face for swapping."""
        with self._lock:
            self.source_face = face
            self.source_embedding = embedding
            self.source_image = image

    def clear_source_face(self) -> None:
        """Clear the source face."""
        with self._lock:
            self.source_face = None
            self.source_embedding = None
            self.source_image = None

    def has_source_face(self) -> bool:
        """Check if source face is loaded."""
        with self._lock:
            return self.source_face is not None

    def update_metrics(self, fps: float, processing_time: float) -> None:
        """Update performance metrics."""
        with self._lock:
            self.current_fps = fps
            self.processing_time_ms = processing_time
