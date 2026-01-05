"""
Body avatar system using MediaPipe pose detection.

Provides:
- Real-time body pose detection (33 landmarks)
- Pose-driven avatar rendering
- Body region replacement
"""

from .pose_detector import PoseDetector, get_pose_detector
from .avatar_renderer import AvatarRenderer, AvatarType

__all__ = [
    'PoseDetector',
    'get_pose_detector',
    'AvatarRenderer',
    'AvatarType',
]
