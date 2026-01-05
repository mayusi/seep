"""
Real-time voice deepfaking module.

Provides voice cloning and conversion using RVC (Retrieval-based Voice Conversion).
Target latency: <200ms for real-time applications.
"""

from .audio_stream import AudioStreamer, list_audio_devices
from .rvc_converter import RVCConverter, get_rvc_converter

__all__ = [
    'AudioStreamer',
    'list_audio_devices',
    'RVCConverter',
    'get_rvc_converter',
]
