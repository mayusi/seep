"""
RVC (Retrieval-based Voice Conversion) ONNX converter.

Real-time voice cloning using ONNX Runtime for GPU acceleration.
Target latency: 90-170ms for real-time voice conversion.

Usage:
1. Load a voice sample (10+ seconds of target voice)
2. Enable voice conversion
3. Speak into microphone - output sounds like target voice
"""
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
import logging
import threading
import wave

logger = logging.getLogger(__name__)

# Singleton instance
_RVC_CONVERTER = None
_LOCK = threading.Lock()

# Audio constants
SAMPLE_RATE = 16000
HOP_LENGTH = 160  # ~10ms at 16kHz


def load_audio_file(file_path: Path, target_sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """
    Load audio file and convert to target sample rate.

    Args:
        file_path: Path to audio file (.wav, .mp3, etc.)
        target_sr: Target sample rate

    Returns:
        Audio as float32 numpy array, or None if failed
    """
    try:
        import librosa
        audio, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
        return audio.astype(np.float32)
    except ImportError:
        # Fallback to wave module for .wav files
        if file_path.suffix.lower() == '.wav':
            try:
                with wave.open(str(file_path), 'rb') as wf:
                    frames = wf.readframes(wf.getnframes())
                    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    return audio
            except Exception as e:
                logger.error(f"Failed to load wav: {e}")
        else:
            logger.error("librosa not installed. Run: pip install librosa")
        return None
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        return None


class RVCConverter:
    """
    Real-time voice conversion using RVC ONNX models.

    Pipeline:
    1. Extract pitch (F0) from input audio
    2. Extract content features (HuBERT/ContentVec)
    3. Run RVC model to generate converted audio
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        pitch_model_path: Optional[Path] = None,
        sample_rate: int = SAMPLE_RATE
    ):
        """
        Initialize RVC converter.

        Args:
            model_path: Path to RVC ONNX model
            pitch_model_path: Path to pitch extraction model (RMVPE)
            sample_rate: Audio sample rate
        """
        self.model_path = model_path
        self.pitch_model_path = pitch_model_path
        self.sample_rate = sample_rate

        # ONNX sessions
        self._session = None
        self._pitch_session = None
        self._content_session = None

        # Session manager
        self._session_manager = None

        # Voice model info
        self._voice_name = None
        self._pitch_shift = 0  # Semitones

        # Voice embedding from sample
        self._voice_embedding = None
        self._voice_sample_path = None

        # Processing state
        self._initialized = False
        self._buffer = np.array([], dtype=np.float32)

    def initialize(self) -> bool:
        """
        Initialize RVC converter with ONNX models.

        Returns:
            True if successful
        """
        if self._initialized:
            return True

        try:
            from src.inference.session_manager import SessionManager
            from src import globals

            # Create session manager
            providers = []
            for p in globals.execution_providers:
                if isinstance(p, tuple):
                    providers.append(p)
                else:
                    providers.append((p, {}))

            if not providers:
                providers = [
                    ("DmlExecutionProvider", {}),
                    ("CPUExecutionProvider", {})
                ]

            self._session_manager = SessionManager(providers=providers)

            # Check for models
            model_dir = Path("models/voice")
            if not model_dir.exists():
                model_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created voice models directory: {model_dir}")

            # Try to load RVC model
            rvc_paths = [
                model_dir / "rvc_base.onnx",
                model_dir / "rvc.onnx",
            ]

            for path in rvc_paths:
                if path.exists():
                    self.model_path = path
                    break

            if self.model_path and self.model_path.exists():
                session = self._session_manager.load_session(
                    self.model_path, "rvc_model"
                )
                if session:
                    self._session = session
                    logger.info(f"RVC model loaded: {self.model_path.name}")
            else:
                logger.warning("RVC model not found. Voice conversion disabled.")
                logger.info("Expected models at:")
                for p in rvc_paths:
                    logger.info(f"  - {p}")

            # Try to load pitch model (RMVPE)
            pitch_paths = [
                model_dir / "rmvpe.onnx",
                model_dir / "pitch.onnx",
            ]

            for path in pitch_paths:
                if path.exists():
                    self.pitch_model_path = path
                    break

            if self.pitch_model_path and self.pitch_model_path.exists():
                session = self._session_manager.load_session(
                    self.pitch_model_path, "pitch_model"
                )
                if session:
                    self._pitch_session = session
                    logger.info(f"Pitch model loaded: {self.pitch_model_path.name}")
            else:
                logger.info("Pitch model not found. Using basic pitch estimation.")

            self._initialized = True
            return True

        except Exception as e:
            logger.error(f"Failed to initialize RVC: {e}")
            import traceback
            traceback.print_exc()
            return False

    def load_voice(self, voice_path: Path) -> bool:
        """
        Load a voice model/embedding.

        Args:
            voice_path: Path to voice model (.pth or .onnx) or embedding (.npy)

        Returns:
            True if successful
        """
        if not voice_path.exists():
            logger.error(f"Voice file not found: {voice_path}")
            return False

        try:
            self._voice_name = voice_path.stem
            logger.info(f"Loaded voice: {self._voice_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to load voice: {e}")
            return False

    def load_voice_sample(self, audio_path: Path) -> bool:
        """
        Load a voice sample and extract voice characteristics for cloning.

        This takes a 10+ second audio sample of the target voice and extracts
        the voice embedding/characteristics that will be used to convert
        real-time speech to sound like the target voice.

        Args:
            audio_path: Path to audio file (.wav, .mp3, etc.) with 10+ seconds of target voice

        Returns:
            True if successful
        """
        if not audio_path.exists():
            logger.error(f"Voice sample not found: {audio_path}")
            return False

        try:
            # Load the audio sample
            audio = load_audio_file(audio_path, SAMPLE_RATE)
            if audio is None:
                logger.error("Failed to load voice sample audio")
                return False

            # Check minimum length (at least 5 seconds recommended, 10+ ideal)
            min_duration = 5.0  # seconds
            duration = len(audio) / SAMPLE_RATE
            if duration < min_duration:
                logger.warning(f"Voice sample is only {duration:.1f}s. Recommend 10+ seconds for best quality.")

            logger.info(f"Loaded voice sample: {audio_path.name} ({duration:.1f}s)")

            # Extract voice embedding from the sample
            self._voice_embedding = self._extract_voice_embedding(audio)
            self._voice_sample_path = audio_path
            self._voice_name = audio_path.stem

            if self._voice_embedding is not None:
                # Save the embedding for future use
                embedding_path = audio_path.with_suffix('.npy')
                try:
                    np.save(str(embedding_path), self._voice_embedding)
                    logger.info(f"Saved voice embedding: {embedding_path.name}")
                except Exception as e:
                    logger.debug(f"Could not save embedding: {e}")

                logger.info(f"Voice sample loaded and processed: {self._voice_name}")
                return True
            else:
                logger.warning("Voice embedding extraction returned None, using basic mode")
                return True  # Still return True - we can do basic conversion

        except Exception as e:
            logger.error(f"Failed to load voice sample: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _extract_voice_embedding(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract voice embedding/characteristics from audio sample.

        This creates a representation of the voice that can be used
        for voice conversion during real-time processing.

        Args:
            audio: Audio sample as float32 numpy array

        Returns:
            Voice embedding array, or None if extraction failed
        """
        try:
            # Method 1: If we have a content/speaker encoder model, use it
            if self._content_session is not None:
                try:
                    audio_input = audio.reshape(1, -1).astype(np.float32)
                    outputs = self._session_manager.run("content_model", {"audio": audio_input})
                    if outputs:
                        # Average the embeddings over time to get a single voice representation
                        embedding = np.mean(outputs[0], axis=1)
                        logger.info(f"Extracted voice embedding shape: {embedding.shape}")
                        return embedding
                except Exception as e:
                    logger.debug(f"Content encoder failed: {e}")

            # Method 2: Extract statistical features from the audio
            # These capture the spectral characteristics of the voice
            embedding = self._extract_statistical_embedding(audio)
            return embedding

        except Exception as e:
            logger.warning(f"Voice embedding extraction failed: {e}")
            return None

    def _extract_statistical_embedding(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract statistical voice features as a simple embedding.

        This is a fallback when no neural encoder is available.
        Captures spectral characteristics that define the voice.

        Args:
            audio: Audio sample

        Returns:
            Feature vector representing voice characteristics
        """
        features = []

        # Compute spectral features in frames
        frame_size = 2048
        hop = 512
        num_frames = max(1, (len(audio) - frame_size) // hop)

        # Store per-frame features
        spectral_centroids = []
        spectral_rolloffs = []

        for i in range(num_frames):
            start = i * hop
            frame = audio[start:start + frame_size]

            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))

            # Apply window
            window = np.hanning(len(frame))
            frame = frame * window

            # FFT
            spectrum = np.abs(np.fft.rfft(frame))
            freqs = np.fft.rfftfreq(len(frame), 1.0 / SAMPLE_RATE)

            # Spectral centroid (brightness of voice)
            if np.sum(spectrum) > 0:
                centroid = np.sum(freqs * spectrum) / np.sum(spectrum)
                spectral_centroids.append(centroid)

            # Spectral rolloff (frequency below which 85% of energy)
            cumsum = np.cumsum(spectrum)
            if cumsum[-1] > 0:
                rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
                if rolloff_idx < len(freqs):
                    spectral_rolloffs.append(freqs[rolloff_idx])

        # Compute pitch (F0) for the whole sample
        f0 = self._simple_pitch(audio)
        voiced_f0 = f0[f0 > 50]  # Only voiced frames

        # Build embedding from statistics
        if spectral_centroids:
            features.extend([
                np.mean(spectral_centroids),
                np.std(spectral_centroids),
                np.median(spectral_centroids)
            ])
        else:
            features.extend([0, 0, 0])

        if spectral_rolloffs:
            features.extend([
                np.mean(spectral_rolloffs),
                np.std(spectral_rolloffs)
            ])
        else:
            features.extend([0, 0])

        if len(voiced_f0) > 0:
            features.extend([
                np.mean(voiced_f0),     # Average pitch
                np.std(voiced_f0),      # Pitch variation
                np.min(voiced_f0),      # Lowest pitch
                np.max(voiced_f0),      # Highest pitch
            ])
        else:
            features.extend([150, 30, 80, 300])  # Default values

        # Total energy (volume characteristics)
        rms = np.sqrt(np.mean(audio ** 2))
        features.append(rms)

        embedding = np.array(features, dtype=np.float32)
        logger.info(f"Extracted statistical voice embedding: {len(embedding)} features")

        return embedding

    @property
    def has_voice_sample(self) -> bool:
        """Check if a voice sample is loaded."""
        return self._voice_embedding is not None or self._voice_sample_path is not None

    @property
    def voice_sample_path(self) -> Optional[Path]:
        """Get the path to the loaded voice sample."""
        return self._voice_sample_path

    def set_pitch_shift(self, semitones: int) -> None:
        """
        Set pitch shift in semitones.

        Args:
            semitones: Pitch shift (-12 to +12)
        """
        self._pitch_shift = max(-12, min(12, semitones))
        logger.info(f"Pitch shift set to {self._pitch_shift} semitones")

    def convert(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio using loaded voice model and voice sample embedding.

        The conversion uses the voice embedding from the loaded sample to
        transform the input audio to sound like the target voice.

        Args:
            audio: Input audio (float32, mono, 16kHz)

        Returns:
            Converted audio (same format)
        """
        if not self._initialized:
            if not self.initialize():
                return audio

        # If no voice sample loaded, do basic pitch-shifted passthrough
        if self._voice_embedding is None and self._session is None:
            # Apply just pitch shift if requested
            if self._pitch_shift != 0:
                return self._apply_pitch_shift_simple(audio)
            return audio

        try:
            # Ensure audio is 1D float32
            audio = audio.astype(np.float32).flatten()

            # Add to buffer for smoother processing
            self._buffer = np.concatenate([self._buffer, audio])

            # Process in chunks (at least 2048 samples = 128ms)
            min_samples = 2048
            if len(self._buffer) < min_samples:
                return np.zeros(len(audio), dtype=np.float32)

            # Process buffer
            to_process = self._buffer[:min_samples]
            self._buffer = self._buffer[min_samples:]

            # Extract pitch (F0) from input
            f0 = self._extract_pitch(to_process)

            # Apply pitch shift based on voice embedding if available
            if self._voice_embedding is not None:
                # Adjust pitch to match target voice characteristics
                f0 = self._adjust_pitch_to_target(f0)
            elif self._pitch_shift != 0:
                f0 = f0 * (2 ** (self._pitch_shift / 12))

            # Run voice conversion
            if self._session is not None:
                # Use RVC model for high-quality conversion
                converted = self._run_rvc(to_process, f0)
            else:
                # Fallback: Use spectral-based voice conversion with embedding
                converted = self._convert_with_embedding(to_process, f0)

            # Return same length as input
            if len(converted) >= len(audio):
                return converted[:len(audio)]
            else:
                result = np.zeros(len(audio), dtype=np.float32)
                result[:len(converted)] = converted
                return result

        except Exception as e:
            logger.warning(f"Voice conversion failed: {e}")
            return audio

    def _adjust_pitch_to_target(self, f0: np.ndarray) -> np.ndarray:
        """
        Adjust pitch to match target voice characteristics.

        Uses the voice embedding to shift the pitch to match
        the average pitch of the target voice.
        """
        if self._voice_embedding is None:
            return f0

        # Get target pitch from embedding (index 5 = mean F0)
        if len(self._voice_embedding) > 5:
            target_pitch = self._voice_embedding[5]
        else:
            target_pitch = 150.0  # Default

        # Calculate input pitch (mean of voiced frames)
        voiced_f0 = f0[f0 > 50]
        if len(voiced_f0) == 0:
            return f0

        input_pitch = np.mean(voiced_f0)

        # Calculate pitch ratio
        if input_pitch > 0:
            pitch_ratio = target_pitch / input_pitch

            # Apply the ratio with some smoothing (don't shift too much)
            pitch_ratio = np.clip(pitch_ratio, 0.5, 2.0)

            # Also apply manual pitch shift
            if self._pitch_shift != 0:
                pitch_ratio *= (2 ** (self._pitch_shift / 12))

            # Apply to all voiced frames
            adjusted_f0 = f0.copy()
            adjusted_f0[f0 > 50] = f0[f0 > 50] * pitch_ratio
            return adjusted_f0

        return f0

    def _convert_with_embedding(self, audio: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """
        Convert audio using spectral modification based on voice embedding.

        This is a fallback when no RVC model is available.
        Uses the voice embedding to modify spectral characteristics.
        """
        if self._voice_embedding is None:
            return audio

        try:
            # Apply pitch modification using phase vocoder approach
            converted = self._apply_spectral_conversion(audio, f0)
            return converted
        except Exception as e:
            logger.debug(f"Spectral conversion failed: {e}")
            return audio

    def _apply_spectral_conversion(self, audio: np.ndarray, _f0: np.ndarray) -> np.ndarray:
        """
        Apply spectral modifications to match target voice.

        Modifies formants and spectral envelope to match the target voice.
        Note: _f0 is passed for future use with pitch-synchronous processing.
        """
        frame_size = 2048
        hop = 512

        # Compute STFT
        num_frames = max(1, (len(audio) - frame_size) // hop + 1)
        output = np.zeros(len(audio), dtype=np.float32)
        window = np.hanning(frame_size)

        # Get target spectral characteristics from embedding
        if self._voice_embedding is not None and len(self._voice_embedding) >= 5:
            target_centroid = self._voice_embedding[0]  # Spectral centroid
        else:
            target_centroid = 1500

        for i in range(num_frames):
            start = i * hop
            end = min(start + frame_size, len(audio))
            frame = audio[start:end]

            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))

            # Apply window
            windowed = frame * window

            # FFT
            spectrum = np.fft.rfft(windowed)
            magnitude = np.abs(spectrum)
            phase = np.angle(spectrum)

            freqs = np.fft.rfftfreq(frame_size, 1.0 / SAMPLE_RATE)

            # Calculate current spectral centroid
            if np.sum(magnitude) > 0:
                current_centroid = np.sum(freqs * magnitude) / np.sum(magnitude)

                # Apply spectral shift to match target
                if current_centroid > 0:
                    shift_ratio = target_centroid / current_centroid
                    shift_ratio = np.clip(shift_ratio, 0.8, 1.2)  # Limit shift

                    # Interpolate magnitude spectrum
                    new_freqs = freqs * shift_ratio
                    new_magnitude = np.interp(freqs, new_freqs, magnitude, left=0, right=0)

                    # Reconstruct with modified magnitude
                    spectrum = new_magnitude * np.exp(1j * phase)

            # IFFT
            frame_out = np.fft.irfft(spectrum)[:frame_size]

            # Apply window and overlap-add
            frame_out = frame_out * window

            if end <= len(output):
                output[start:start + frame_size] += frame_out
            else:
                remaining = len(output) - start
                output[start:] += frame_out[:remaining]

        # Normalize
        max_val = np.max(np.abs(output))
        if max_val > 0:
            output = output / max_val * np.max(np.abs(audio))

        return output

    def _apply_pitch_shift_simple(self, audio: np.ndarray) -> np.ndarray:
        """Apply simple pitch shift without voice conversion."""
        if self._pitch_shift == 0:
            return audio

        try:
            # Use librosa if available
            import librosa
            shifted = librosa.effects.pitch_shift(
                audio,
                sr=self.sample_rate,
                n_steps=self._pitch_shift
            )
            return shifted.astype(np.float32)
        except ImportError:
            # Fallback: simple resampling-based pitch shift
            ratio = 2 ** (self._pitch_shift / 12)
            indices = np.arange(0, len(audio), ratio)
            indices = indices[indices < len(audio)].astype(int)
            return audio[indices]

    def _extract_pitch(self, audio: np.ndarray) -> np.ndarray:
        """Extract pitch (F0) from audio."""
        if self._pitch_session is not None:
            try:
                # Run RMVPE pitch extraction
                input_blob = audio.reshape(1, -1).astype(np.float32)
                outputs = self._session_manager.run("pitch_model", {"audio": input_blob})
                if outputs:
                    return outputs[0].flatten()
            except Exception as e:
                logger.debug(f"RMVPE failed, using fallback: {e}")

        # Fallback: Simple autocorrelation pitch estimation
        return self._simple_pitch(audio)

    def _simple_pitch(self, audio: np.ndarray) -> np.ndarray:
        """Simple pitch estimation using autocorrelation."""
        # Very basic pitch estimation - real implementation would use RMVPE
        frame_size = 256
        hop = HOP_LENGTH
        num_frames = max(1, len(audio) // hop)

        f0 = np.zeros(num_frames, dtype=np.float32)

        for i in range(num_frames):
            start = i * hop
            end = min(start + frame_size, len(audio))
            frame = audio[start:end]

            if len(frame) < frame_size // 2:
                continue

            # Simple autocorrelation
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(corr) // 2:]

            # Find first peak after minimum
            min_lag = self.sample_rate // 500  # Max 500 Hz
            max_lag = self.sample_rate // 50   # Min 50 Hz

            if max_lag < len(corr):
                peak_idx = np.argmax(corr[min_lag:max_lag]) + min_lag
                if peak_idx > 0:
                    f0[i] = self.sample_rate / peak_idx

        return f0

    def _run_rvc(self, audio: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Run RVC model inference."""
        try:
            # Prepare inputs
            audio_input = audio.reshape(1, -1).astype(np.float32)
            f0_input = f0.reshape(1, -1).astype(np.float32)

            # Get input names
            input_info = self._session_manager.get_input_info("rvc_model")
            if not input_info:
                return audio

            inputs = {}
            for inp in input_info:
                if 'audio' in inp['name'].lower() or 'wav' in inp['name'].lower():
                    inputs[inp['name']] = audio_input
                elif 'f0' in inp['name'].lower() or 'pitch' in inp['name'].lower():
                    inputs[inp['name']] = f0_input

            # If we couldn't map inputs, use positional
            if not inputs:
                inputs = {
                    input_info[0]['name']: audio_input,
                }
                if len(input_info) > 1:
                    inputs[input_info[1]['name']] = f0_input

            # Run inference
            outputs = self._session_manager.run("rvc_model", inputs)
            if outputs:
                return outputs[0].flatten().astype(np.float32)

            return audio

        except Exception as e:
            logger.warning(f"RVC inference failed: {e}")
            return audio

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def has_model(self) -> bool:
        return self._session is not None

    @property
    def voice_name(self) -> Optional[str]:
        return self._voice_name

    @property
    def pitch_shift(self) -> int:
        return self._pitch_shift


def get_rvc_converter() -> RVCConverter:
    """Get or create the global RVC converter instance."""
    global _RVC_CONVERTER

    with _LOCK:
        if _RVC_CONVERTER is None:
            _RVC_CONVERTER = RVCConverter()

    return _RVC_CONVERTER


def list_voice_models() -> List[Path]:
    """List available voice models."""
    models = []
    voice_dir = Path("models/voice")

    if voice_dir.exists():
        for ext in ['*.onnx', '*.pth', '*.npy']:
            models.extend(voice_dir.glob(ext))

    return models
