"""
Threaded webcam capture.
"""
import cv2
import numpy as np
import threading
import queue
import time
from typing import Optional, Callable
import logging

logger = logging.getLogger(__name__)


class WebcamCapture:
    """
    Threaded webcam capture with frame queue.

    Runs capture in a separate thread for smooth performance.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        queue_size: int = 2
    ):
        """
        Initialize webcam capture.

        Args:
            camera_index: Camera device index
            width: Capture width
            height: Capture height
            fps: Target FPS
            queue_size: Maximum frames to buffer
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.queue_size = queue_size

        self._capture: Optional[cv2.VideoCapture] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._capture_thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

        # Stats
        self._frame_count = 0
        self._start_time = 0
        self._current_fps = 0.0

    def start(self) -> bool:
        """
        Start webcam capture.

        Returns:
            True if started successfully
        """
        with self._lock:
            if self._running:
                return True

            # Open camera with DirectShow backend on Windows for better compatibility
            self._capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self._capture.isOpened():
                # Fallback to default backend
                self._capture = cv2.VideoCapture(self.camera_index)
                if not self._capture.isOpened():
                    logger.error(f"Failed to open camera {self.camera_index}")
                    return False

            # Configure camera
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._capture.set(cv2.CAP_PROP_FPS, self.fps)
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Get actual settings
            actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._capture.get(cv2.CAP_PROP_FPS)

            logger.info(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps} FPS")

            # Start capture thread
            self._running = True
            self._start_time = time.time()
            self._frame_count = 0
            self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._capture_thread.start()

            return True

    def stop(self) -> None:
        """Stop webcam capture."""
        with self._lock:
            self._running = False

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
            self._capture_thread = None

        if self._capture is not None:
            self._capture.release()
            self._capture = None

        # Clear queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

        logger.info("Camera stopped")

    def _capture_loop(self) -> None:
        """Internal capture loop running in thread."""
        while self._running:
            if self._capture is None:
                break

            ret, frame = self._capture.read()
            if not ret:
                logger.warning("Failed to read frame")
                time.sleep(0.01)
                continue

            # Update stats
            self._frame_count += 1
            elapsed = time.time() - self._start_time
            if elapsed > 0:
                self._current_fps = self._frame_count / elapsed

            # Add to queue (drop old frames if full)
            try:
                if self._frame_queue.full():
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def read(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """
        Read a frame from the queue.

        Args:
            timeout: Maximum time to wait for frame

        Returns:
            Frame or None if no frame available
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def read_latest(self) -> Optional[np.ndarray]:
        """
        Read the latest frame, discarding older ones.

        Returns:
            Latest frame or None
        """
        frame = None
        while True:
            try:
                frame = self._frame_queue.get_nowait()
            except queue.Empty:
                break
        return frame

    @property
    def is_running(self) -> bool:
        """Check if capture is running."""
        return self._running

    @property
    def current_fps(self) -> float:
        """Get current capture FPS."""
        return self._current_fps

    @property
    def frame_size(self) -> tuple:
        """Get frame size (width, height)."""
        if self._capture is not None:
            return (
                int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )
        return (self.width, self.height)


def list_cameras(max_index: int = 10) -> list:
    """
    List available camera indices.

    Args:
        max_index: Maximum index to check

    Returns:
        List of available camera indices
    """
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available
