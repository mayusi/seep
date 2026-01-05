"""
Audio streaming for real-time voice conversion.

Handles:
- Microphone input capture
- Audio buffering with low latency
- Virtual microphone output (via VB-Cable or similar)
"""
import threading
import queue
import logging
import numpy as np
from typing import Optional, Callable, List, Tuple
import time

logger = logging.getLogger(__name__)

# Audio parameters
SAMPLE_RATE = 16000  # 16kHz for RVC
CHUNK_SIZE = 1024    # ~64ms chunks at 16kHz
CHANNELS = 1         # Mono


def list_audio_devices() -> List[Tuple[int, str, str]]:
    """
    List available audio input/output devices.

    Returns:
        List of (index, name, type) tuples where type is 'input' or 'output'
    """
    devices = []
    try:
        import sounddevice as sd
        device_list = sd.query_devices()

        for i, dev in enumerate(device_list):
            if dev['max_input_channels'] > 0:
                devices.append((i, dev['name'], 'input'))
            if dev['max_output_channels'] > 0:
                devices.append((i, dev['name'], 'output'))

    except ImportError:
        logger.warning("sounddevice not installed. Run: pip install sounddevice")
    except Exception as e:
        logger.error(f"Error listing audio devices: {e}")

    return devices


class AudioStreamer:
    """
    Real-time audio streaming with processing callback.

    Captures audio from microphone, processes it through a callback,
    and outputs to a device (speaker or virtual microphone).
    """

    def __init__(
        self,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        sample_rate: int = SAMPLE_RATE,
        chunk_size: int = CHUNK_SIZE,
        buffer_size: int = 4  # Number of chunks to buffer
    ):
        """
        Initialize audio streamer.

        Args:
            input_device: Input device index (None = default)
            output_device: Output device index (None = default)
            sample_rate: Audio sample rate
            chunk_size: Samples per chunk
            buffer_size: Number of chunks to buffer
        """
        self.input_device = input_device
        self.output_device = output_device
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.buffer_size = buffer_size

        # Processing callback
        self._process_callback: Optional[Callable] = None

        # Streaming state
        self._running = False
        self._stream = None
        self._input_stream = None
        self._output_stream = None

        # Audio queues
        self._input_queue = queue.Queue(maxsize=buffer_size * 2)
        self._output_queue = queue.Queue(maxsize=buffer_size * 2)

        # Processing thread
        self._process_thread: Optional[threading.Thread] = None

        # Latency tracking
        self._latency_samples = []
        self._last_input_time = 0

    def set_processor(self, callback: Callable[[np.ndarray], np.ndarray]) -> None:
        """
        Set the audio processing callback.

        Args:
            callback: Function that takes audio array and returns processed audio
        """
        self._process_callback = callback

    def start(self) -> bool:
        """
        Start audio streaming.

        Returns:
            True if started successfully
        """
        if self._running:
            return True

        try:
            import sounddevice as sd

            # Create input stream
            self._input_stream = sd.InputStream(
                device=self.input_device,
                channels=CHANNELS,
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                dtype=np.float32,
                callback=self._input_callback
            )

            # Create output stream
            self._output_stream = sd.OutputStream(
                device=self.output_device,
                channels=CHANNELS,
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                dtype=np.float32,
                callback=self._output_callback
            )

            # Start processing thread
            self._running = True
            self._process_thread = threading.Thread(
                target=self._process_loop,
                daemon=True
            )
            self._process_thread.start()

            # Start streams
            self._input_stream.start()
            self._output_stream.start()

            logger.info(f"Audio streaming started (rate={self.sample_rate}, chunk={self.chunk_size})")
            return True

        except ImportError:
            logger.error("sounddevice not installed. Run: pip install sounddevice")
            return False
        except Exception as e:
            logger.error(f"Failed to start audio streaming: {e}")
            self._running = False
            return False

    def stop(self) -> None:
        """Stop audio streaming."""
        self._running = False

        if self._input_stream:
            try:
                self._input_stream.stop()
                self._input_stream.close()
            except:
                pass
            self._input_stream = None

        if self._output_stream:
            try:
                self._output_stream.stop()
                self._output_stream.close()
            except:
                pass
            self._output_stream = None

        # Clear queues
        while not self._input_queue.empty():
            try:
                self._input_queue.get_nowait()
            except:
                pass

        while not self._output_queue.empty():
            try:
                self._output_queue.get_nowait()
            except:
                pass

        logger.info("Audio streaming stopped")

    def _input_callback(self, indata, frames, time_info, status):
        """Callback for audio input."""
        if status:
            logger.debug(f"Input status: {status}")

        self._last_input_time = time.time()

        try:
            # Copy audio data to queue
            self._input_queue.put_nowait(indata.copy())
        except queue.Full:
            # Drop oldest if queue is full
            try:
                self._input_queue.get_nowait()
                self._input_queue.put_nowait(indata.copy())
            except:
                pass

    def _output_callback(self, outdata, frames, time_info, status):
        """Callback for audio output."""
        if status:
            logger.debug(f"Output status: {status}")

        try:
            # Get processed audio from queue
            data = self._output_queue.get_nowait()
            outdata[:] = data.reshape(-1, 1)
        except queue.Empty:
            # Output silence if no data
            outdata.fill(0)

    def _process_loop(self) -> None:
        """Main processing loop running in background thread."""
        while self._running:
            try:
                # Get input audio
                audio = self._input_queue.get(timeout=0.1)

                # Process if callback set
                if self._process_callback is not None:
                    processed = self._process_callback(audio.flatten())
                else:
                    processed = audio.flatten()

                # Track latency
                if self._last_input_time > 0:
                    latency = (time.time() - self._last_input_time) * 1000
                    self._latency_samples.append(latency)
                    if len(self._latency_samples) > 100:
                        self._latency_samples.pop(0)

                # Queue for output
                try:
                    self._output_queue.put_nowait(processed)
                except queue.Full:
                    # Drop oldest
                    try:
                        self._output_queue.get_nowait()
                        self._output_queue.put_nowait(processed)
                    except:
                        pass

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Processing error: {e}")

    @property
    def is_running(self) -> bool:
        """Check if streaming is active."""
        return self._running

    @property
    def average_latency_ms(self) -> float:
        """Get average processing latency in milliseconds."""
        if not self._latency_samples:
            return 0.0
        return sum(self._latency_samples) / len(self._latency_samples)

    @property
    def current_latency_ms(self) -> float:
        """Get most recent latency measurement."""
        if not self._latency_samples:
            return 0.0
        return self._latency_samples[-1]


class PassthroughProcessor:
    """Simple passthrough processor for testing audio pipeline."""

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        return audio


class GainProcessor:
    """Simple gain adjustment processor."""

    def __init__(self, gain: float = 1.0):
        self.gain = gain

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        return audio * self.gain
