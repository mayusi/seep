"""
Pre-allocated buffer pool for reduced memory allocations.

Reuses numpy arrays to avoid allocation overhead during processing.
"""
import numpy as np
import threading
from typing import Optional, Tuple, Dict, List
import logging

logger = logging.getLogger(__name__)


class BufferPool:
    """
    Thread-safe pool of pre-allocated numpy buffers.

    Benefits:
    - Reduces memory allocation overhead
    - Reduces garbage collection pressure
    - Improves cache locality
    """

    def __init__(self, max_buffers: int = 8):
        """
        Initialize buffer pool.

        Args:
            max_buffers: Maximum number of buffers to keep per shape
        """
        self._max_buffers = max_buffers
        self._pools: Dict[Tuple, List[np.ndarray]] = {}
        self._lock = threading.Lock()
        self._stats = {
            'hits': 0,
            'misses': 0,
            'allocations': 0
        }

    def get(
        self,
        shape: Tuple[int, ...],
        dtype: np.dtype = np.uint8
    ) -> np.ndarray:
        """
        Get a buffer from the pool or allocate a new one.

        Args:
            shape: Buffer shape (e.g., (480, 640, 3))
            dtype: Data type (default np.uint8)

        Returns:
            Numpy array of requested shape and dtype
        """
        key = (shape, str(dtype))

        with self._lock:
            if key in self._pools and self._pools[key]:
                self._stats['hits'] += 1
                return self._pools[key].pop()

            self._stats['misses'] += 1
            self._stats['allocations'] += 1

        # Allocate outside lock
        return np.empty(shape, dtype=dtype)

    def release(self, buffer: np.ndarray) -> None:
        """
        Return a buffer to the pool for reuse.

        Args:
            buffer: Numpy array to return to pool
        """
        key = (buffer.shape, str(buffer.dtype))

        with self._lock:
            if key not in self._pools:
                self._pools[key] = []

            if len(self._pools[key]) < self._max_buffers:
                self._pools[key].append(buffer)
            # If pool is full, let GC handle it

    def get_like(self, template: np.ndarray) -> np.ndarray:
        """
        Get a buffer with same shape and dtype as template.

        Args:
            template: Array to match shape and dtype from

        Returns:
            Numpy array matching template specifications
        """
        return self.get(template.shape, template.dtype)

    def clear(self) -> None:
        """Clear all pooled buffers."""
        with self._lock:
            self._pools.clear()
            logger.debug("Buffer pool cleared")

    @property
    def stats(self) -> Dict[str, int]:
        """Get pool statistics."""
        with self._lock:
            return self._stats.copy()

    @property
    def hit_rate(self) -> float:
        """Get cache hit rate."""
        total = self._stats['hits'] + self._stats['misses']
        if total == 0:
            return 0.0
        return self._stats['hits'] / total


class FrameBuffer:
    """
    Specialized buffer for frame processing with common operations.

    Pre-allocates buffers for typical frame processing pipeline.
    """

    def __init__(
        self,
        frame_shape: Tuple[int, int, int],
        pool: Optional[BufferPool] = None
    ):
        """
        Initialize frame buffer.

        Args:
            frame_shape: (height, width, channels) for frames
            pool: Buffer pool to use (creates new if None)
        """
        self.frame_shape = frame_shape
        self.pool = pool or BufferPool()

        # Pre-allocate common buffers
        self._frame_buffer: Optional[np.ndarray] = None
        self._rgb_buffer: Optional[np.ndarray] = None
        self._gray_buffer: Optional[np.ndarray] = None
        self._mask_buffer: Optional[np.ndarray] = None

    def get_frame_buffer(self) -> np.ndarray:
        """Get buffer for BGR frame."""
        if self._frame_buffer is None or self._frame_buffer.shape != self.frame_shape:
            self._frame_buffer = self.pool.get(self.frame_shape, np.uint8)
        return self._frame_buffer

    def get_rgb_buffer(self) -> np.ndarray:
        """Get buffer for RGB frame."""
        if self._rgb_buffer is None or self._rgb_buffer.shape != self.frame_shape:
            self._rgb_buffer = self.pool.get(self.frame_shape, np.uint8)
        return self._rgb_buffer

    def get_gray_buffer(self) -> np.ndarray:
        """Get buffer for grayscale frame."""
        gray_shape = (self.frame_shape[0], self.frame_shape[1])
        if self._gray_buffer is None or self._gray_buffer.shape != gray_shape:
            self._gray_buffer = self.pool.get(gray_shape, np.uint8)
        return self._gray_buffer

    def get_mask_buffer(self) -> np.ndarray:
        """Get buffer for mask (single channel float)."""
        mask_shape = (self.frame_shape[0], self.frame_shape[1])
        if self._mask_buffer is None or self._mask_buffer.shape != mask_shape:
            self._mask_buffer = self.pool.get(mask_shape, np.float32)
        return self._mask_buffer

    def copy_to(self, src: np.ndarray, dst: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Copy source to destination buffer (in-place if possible).

        Args:
            src: Source array
            dst: Destination buffer (allocates if None)

        Returns:
            Destination buffer with copied data
        """
        if dst is None:
            dst = self.pool.get(src.shape, src.dtype)

        if dst.shape == src.shape and dst.dtype == src.dtype:
            np.copyto(dst, src)
        else:
            # Fallback to regular copy
            dst = src.copy()

        return dst

    def resize(self) -> None:
        """Update buffer sizes based on new frame shape."""
        # Release old buffers
        for buf in [self._frame_buffer, self._rgb_buffer,
                    self._gray_buffer, self._mask_buffer]:
            if buf is not None:
                self.pool.release(buf)

        self._frame_buffer = None
        self._rgb_buffer = None
        self._gray_buffer = None
        self._mask_buffer = None


# Global buffer pool singleton
_GLOBAL_POOL: Optional[BufferPool] = None
_POOL_LOCK = threading.Lock()


def get_buffer_pool() -> BufferPool:
    """Get or create the global buffer pool."""
    global _GLOBAL_POOL

    with _POOL_LOCK:
        if _GLOBAL_POOL is None:
            _GLOBAL_POOL = BufferPool(max_buffers=16)
            logger.info("Global buffer pool initialized")

    return _GLOBAL_POOL


def get_buffer(shape: Tuple[int, ...], dtype: np.dtype = np.uint8) -> np.ndarray:
    """Get a buffer from the global pool."""
    return get_buffer_pool().get(shape, dtype)


def release_buffer(buffer: np.ndarray) -> None:
    """Release a buffer back to the global pool."""
    get_buffer_pool().release(buffer)
