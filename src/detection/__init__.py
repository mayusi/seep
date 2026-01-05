"""
Advanced face detection module.

Uses RetinaFace SCRFD for detection and 106-point landmarks.
"""
from .retinaface import RetinaFaceDetector
from .landmark import LandmarkDetector
from .tracker import FaceTracker

__all__ = ['RetinaFaceDetector', 'LandmarkDetector', 'FaceTracker']
