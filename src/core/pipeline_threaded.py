"""
Threaded face swap pipeline for improved FPS.

Separates capture, processing, and display into parallel threads.
Overlaps detection with previous frame's swap for better throughput.
"""
import threading
import queue
import time
import numpy as np
import cv2
from typing import Optional, Callable, Any
import logging

from src import globals
from src.face_swapper import swap_face, get_face_swapper
from src.face_analyser import get_one_face, get_many_faces
from src.core.buffer_pool import get_buffer_pool, BufferPool

logger = logging.getLogger(__name__)


class ThreadedPipeline:
    """
    Producer-consumer pipeline for face swapping.

    Architecture:
    [Capture Thread] → Queue → [Process Thread] → Queue → [Display Callback]

    Benefits:
    - Overlaps face detection with previous frame's swap
    - Drops stale frames to reduce latency
    - Maintains smooth display even during detection spikes
    """

    def __init__(
        self,
        webcam: Any,
        display_callback: Callable[[np.ndarray, float, float], None],
        process_width: int = 640,
        target_fps: int = 30
    ):
        """
        Initialize threaded pipeline.

        Args:
            webcam: Webcam capture object with read_latest() method
            display_callback: Function to call with (frame, fps, process_time_ms)
            process_width: Width to process frames at (smaller = faster)
            target_fps: Target display FPS (caps display updates)
        """
        self.webcam = webcam
        self.display_callback = display_callback
        self.process_width = process_width
        self.target_fps = target_fps

        # Queues for inter-thread communication (increased from 2 to 4 for smoother flow)
        self._capture_queue: queue.Queue = queue.Queue(maxsize=4)
        self._result_queue: queue.Queue = queue.Queue(maxsize=4)

        # Thread control
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._display_thread: Optional[threading.Thread] = None

        # Performance tracking
        self._fps_counter = 0
        self._fps_time = time.time()
        self._current_fps = 0.0
        self._last_process_time = 0.0

        # Virtual camera support
        self._vcam = None
        self._vcam_enabled = False

        # Buffer pool for reduced allocations
        self._buffer_pool: BufferPool = get_buffer_pool()

        # Face detection caching for performance
        self._detect_frame_counter = 0
        self._cached_face = None

    def start(self) -> None:
        """Start the threaded pipeline."""
        if self._running:
            return

        self._running = True
        self._frame_counter = 0

        # Clear queues
        self._clear_queue(self._capture_queue)
        self._clear_queue(self._result_queue)

        # Start threads
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name="CaptureThread"
        )
        self._process_thread = threading.Thread(
            target=self._process_loop,
            daemon=True,
            name="ProcessThread"
        )
        self._display_thread = threading.Thread(
            target=self._display_loop,
            daemon=True,
            name="DisplayThread"
        )

        self._capture_thread.start()
        self._process_thread.start()
        self._display_thread.start()

        logger.info("Threaded pipeline started (3 threads)")

    def stop(self) -> None:
        """Stop the threaded pipeline."""
        self._running = False

        # Wake up blocked threads
        try:
            self._capture_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._result_queue.put_nowait((None, 0))
        except queue.Full:
            pass

        # Wait for threads to finish
        for thread in [self._capture_thread, self._process_thread, self._display_thread]:
            if thread and thread.is_alive():
                thread.join(timeout=1.0)

        self._capture_thread = None
        self._process_thread = None
        self._display_thread = None

        logger.info("Threaded pipeline stopped")

    def set_virtual_camera(self, vcam: Any, enabled: bool) -> None:
        """Set virtual camera for output."""
        self._vcam = vcam
        self._vcam_enabled = enabled

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def current_fps(self) -> float:
        return self._current_fps

    @property
    def last_process_time(self) -> float:
        return self._last_process_time

    def _clear_queue(self, q: queue.Queue) -> None:
        """Clear all items from queue."""
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _capture_loop(self) -> None:
        """Capture frames from webcam and put in queue."""
        while self._running:
            try:
                # Get latest frame (skip stale ones)
                frame = self.webcam.read_latest()
                if frame is None:
                    frame = self.webcam.read(timeout=0.05)

                if frame is None:
                    time.sleep(0.001)
                    continue

                # Put in queue, drop old frame if full (reduces latency)
                try:
                    self._capture_queue.put_nowait(frame)
                except queue.Full:
                    try:
                        self._capture_queue.get_nowait()  # Drop oldest
                        self._capture_queue.put_nowait(frame)
                    except queue.Empty:
                        pass

            except Exception as e:
                if self._running:
                    logger.warning(f"Capture error: {e}")
                time.sleep(0.01)

    def _process_loop(self) -> None:
        """Process frames with face swap."""
        while self._running:
            try:
                # Get frame from capture queue
                frame = self._capture_queue.get(timeout=0.1)
                if frame is None:
                    continue

                process_start = time.time()
                original_size = (frame.shape[1], frame.shape[0])

                # Process frame - only if swap is enabled AND source face loaded
                if globals.swap_enabled and globals.source_face is not None:
                    result = self._process_frame(frame, original_size)
                else:
                    result = frame

                process_time = (time.time() - process_start) * 1000
                self._last_process_time = process_time

                # Put result in display queue
                try:
                    self._result_queue.put_nowait((result, process_time))
                except queue.Full:
                    try:
                        self._result_queue.get_nowait()
                        self._result_queue.put_nowait((result, process_time))
                    except queue.Empty:
                        pass

            except queue.Empty:
                continue
            except Exception as e:
                if self._running:
                    logger.warning(f"Process error: {e}")

    def _process_frame(self, frame: np.ndarray, original_size: tuple) -> np.ndarray:
        """Process a single frame with face swap - uses caching for performance."""
        h, w = frame.shape[:2]

        # Downscale for faster processing (use buffer pool)
        if w > self.process_width:
            scale = self.process_width / w
            small_h = int(h * scale)
            small_shape = (small_h, self.process_width, 3)

            # Get buffer from pool for downscaled frame
            small_buffer = self._buffer_pool.get(small_shape, np.uint8)
            cv2.resize(frame, (self.process_width, small_h), dst=small_buffer)
            work_frame = small_buffer
            needs_upscale = True
        else:
            work_frame = frame
            needs_upscale = False

        # Face detection with caching for performance
        detect_interval = getattr(globals, 'detect_every_n_frames', 3)
        self._detect_frame_counter += 1

        if globals.many_faces:
            # Multi-face mode - always detect all faces (no caching for multi)
            faces = get_many_faces(work_frame)
            result = work_frame.copy()
            for face in faces:
                result = swap_face(globals.source_face, face, result)
        else:
            # Single face mode - use cached detection for speed
            fast_mode = getattr(globals, 'fast_detection', True)

            # Only detect every N frames, use cache in between
            if self._detect_frame_counter >= detect_interval or self._cached_face is None:
                target_face = get_one_face(work_frame, fast_mode=fast_mode)
                if target_face is not None:
                    self._cached_face = target_face
                self._detect_frame_counter = 0
            else:
                # Use cached face (skip detection = major speedup)
                target_face = self._cached_face

            if target_face is not None:
                result = swap_face(globals.source_face, target_face, work_frame)
            else:
                result = work_frame

        # Upscale back to original size (use buffer pool)
        if needs_upscale:
            output_shape = (original_size[1], original_size[0], 3)
            output_buffer = self._buffer_pool.get(output_shape, np.uint8)
            cv2.resize(result, original_size, dst=output_buffer)

            # Release the small buffer back to pool
            self._buffer_pool.release(work_frame)

            return output_buffer

        return result

    def _display_loop(self) -> None:
        """Display processed frames."""
        display_interval = 1.0 / self.target_fps
        last_display_time = 0

        while self._running:
            try:
                # Get processed frame
                result = self._result_queue.get(timeout=0.1)
                if result[0] is None:
                    continue

                frame, process_time = result
                current_time = time.time()

                # Update FPS
                self._fps_counter += 1
                elapsed = current_time - self._fps_time
                if elapsed >= 1.0:
                    self._current_fps = self._fps_counter / elapsed
                    self._fps_counter = 0
                    self._fps_time = current_time

                # Send to virtual camera
                if self._vcam_enabled and self._vcam is not None:
                    try:
                        vcam_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self._vcam.send(vcam_frame)
                        self._vcam.sleep_until_next_frame()
                    except Exception:
                        pass

                # Throttle display updates
                if current_time - last_display_time >= display_interval:
                    self.display_callback(frame, self._current_fps, process_time)
                    last_display_time = current_time

            except queue.Empty:
                continue
            except Exception as e:
                if self._running:
                    logger.warning(f"Display error: {e}")


def create_pipeline(
    webcam: Any,
    display_callback: Callable[[np.ndarray, float, float], None],
    process_width: int = 640
) -> ThreadedPipeline:
    """
    Create a threaded pipeline instance.

    Args:
        webcam: Webcam capture object
        display_callback: Function to display frames
        process_width: Processing resolution width

    Returns:
        ThreadedPipeline instance
    """
    return ThreadedPipeline(
        webcam=webcam,
        display_callback=display_callback,
        process_width=process_width
    )
