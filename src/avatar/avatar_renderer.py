"""
Pose-driven avatar renderer.

Renders avatars that follow detected body pose.
"""
import cv2
import numpy as np
from typing import Optional, Tuple, List
from enum import Enum
import logging
from pathlib import Path

from .pose_detector import PoseResult, PoseLandmarkIndex

logger = logging.getLogger(__name__)


class AvatarType(Enum):
    """Available avatar types."""
    SILHOUETTE = "silhouette"      # Colored body shape
    SKELETON = "skeleton"          # Wireframe skeleton
    OUTLINE = "outline"            # Body outline only
    CUSTOM = "custom"              # Custom image avatar


class AvatarRenderer:
    """
    Render pose-driven avatars.

    Features:
    - Silhouette mode: Colored body shape following pose
    - Skeleton mode: Wireframe skeleton visualization
    - Custom mode: Deform custom image to match pose
    """

    def __init__(
        self,
        avatar_type: AvatarType = AvatarType.SILHOUETTE,
        color: Tuple[int, int, int] = (100, 150, 255),
        line_thickness: int = 3,
        custom_avatar_path: Optional[Path] = None
    ):
        """
        Initialize avatar renderer.

        Args:
            avatar_type: Type of avatar to render
            color: BGR color for avatar
            line_thickness: Line thickness for skeleton/outline
            custom_avatar_path: Path to custom avatar image
        """
        self.avatar_type = avatar_type
        self.color = color
        self.line_thickness = line_thickness
        self.custom_avatar_path = custom_avatar_path

        self._custom_avatar = None
        if custom_avatar_path and custom_avatar_path.exists():
            self._custom_avatar = cv2.imread(str(custom_avatar_path), cv2.IMREAD_UNCHANGED)

    # Body part connections for skeleton rendering
    BODY_CONNECTIONS = [
        # Torso
        (PoseLandmarkIndex.LEFT_SHOULDER, PoseLandmarkIndex.RIGHT_SHOULDER),
        (PoseLandmarkIndex.LEFT_SHOULDER, PoseLandmarkIndex.LEFT_HIP),
        (PoseLandmarkIndex.RIGHT_SHOULDER, PoseLandmarkIndex.RIGHT_HIP),
        (PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.RIGHT_HIP),
        # Left arm
        (PoseLandmarkIndex.LEFT_SHOULDER, PoseLandmarkIndex.LEFT_ELBOW),
        (PoseLandmarkIndex.LEFT_ELBOW, PoseLandmarkIndex.LEFT_WRIST),
        # Right arm
        (PoseLandmarkIndex.RIGHT_SHOULDER, PoseLandmarkIndex.RIGHT_ELBOW),
        (PoseLandmarkIndex.RIGHT_ELBOW, PoseLandmarkIndex.RIGHT_WRIST),
        # Left leg
        (PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.LEFT_KNEE),
        (PoseLandmarkIndex.LEFT_KNEE, PoseLandmarkIndex.LEFT_ANKLE),
        # Right leg
        (PoseLandmarkIndex.RIGHT_HIP, PoseLandmarkIndex.RIGHT_KNEE),
        (PoseLandmarkIndex.RIGHT_KNEE, PoseLandmarkIndex.RIGHT_ANKLE),
    ]

    # Polygon regions for silhouette
    TORSO_INDICES = [
        PoseLandmarkIndex.LEFT_SHOULDER,
        PoseLandmarkIndex.RIGHT_SHOULDER,
        PoseLandmarkIndex.RIGHT_HIP,
        PoseLandmarkIndex.LEFT_HIP,
    ]

    def render(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        replace_body: bool = False,
        face_preserve: bool = True
    ) -> np.ndarray:
        """
        Render avatar on frame.

        Args:
            frame: BGR frame
            pose_result: Pose detection result
            replace_body: Replace body region with avatar (vs overlay)
            face_preserve: Keep original face area

        Returns:
            Frame with avatar rendered
        """
        if pose_result is None:
            return frame

        h, w = frame.shape[:2]

        # Get landmark coordinates
        coords = np.zeros((33, 2), dtype=np.int32)
        visibility = np.zeros(33, dtype=np.float32)

        for i, lm in enumerate(pose_result.landmarks):
            coords[i] = (int(lm.x * w), int(lm.y * h))
            visibility[i] = lm.visibility

        # Render based on type
        if self.avatar_type == AvatarType.SKELETON:
            result = self._render_skeleton(frame, coords, visibility, replace_body)
        elif self.avatar_type == AvatarType.SILHOUETTE:
            result = self._render_silhouette(frame, coords, visibility, replace_body, pose_result)
        elif self.avatar_type == AvatarType.OUTLINE:
            result = self._render_outline(frame, coords, visibility)
        else:  # CUSTOM
            result = self._render_custom(frame, coords, visibility, replace_body)

        # Preserve face area if requested
        if face_preserve and replace_body:
            result = self._preserve_face(frame, result, coords, visibility)

        return result

    def _render_skeleton(
        self,
        frame: np.ndarray,
        coords: np.ndarray,
        visibility: np.ndarray,
        replace_body: bool
    ) -> np.ndarray:
        """Render wireframe skeleton."""
        if replace_body:
            # Start with black background
            result = np.zeros_like(frame)
        else:
            result = frame.copy()

        # Draw connections
        for start_idx, end_idx in self.BODY_CONNECTIONS:
            if visibility[start_idx] > 0.5 and visibility[end_idx] > 0.5:
                start_pt = tuple(coords[start_idx])
                end_pt = tuple(coords[end_idx])
                cv2.line(result, start_pt, end_pt, self.color, self.line_thickness)

        # Draw joints
        for i, (x, y) in enumerate(coords):
            if visibility[i] > 0.5:
                cv2.circle(result, (x, y), self.line_thickness + 2, self.color, -1)

        return result

    def _render_silhouette(
        self,
        frame: np.ndarray,
        coords: np.ndarray,
        visibility: np.ndarray,
        replace_body: bool,
        pose_result: Optional[PoseResult] = None
    ) -> np.ndarray:
        """Render filled body silhouette."""
        result = frame.copy()

        # If segmentation mask available, use it
        if pose_result and pose_result.segmentation_mask is not None:
            mask = pose_result.segmentation_mask
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            mask = (mask > 0.5).astype(np.float32)

            # Create colored silhouette
            silhouette = np.zeros_like(frame)
            silhouette[:] = self.color

            # Blend
            mask_3ch = np.stack([mask] * 3, axis=-1)
            if replace_body:
                result = (mask_3ch * silhouette + (1 - mask_3ch) * frame).astype(np.uint8)
            else:
                result = (0.7 * mask_3ch * silhouette + (1 - 0.3 * mask_3ch) * frame).astype(np.uint8)

            return result

        # Fallback: Draw polygon silhouette from landmarks
        # Draw torso
        torso_pts = []
        for idx in self.TORSO_INDICES:
            if visibility[idx] > 0.5:
                torso_pts.append(coords[idx])

        if len(torso_pts) >= 3:
            pts = np.array(torso_pts, dtype=np.int32)
            cv2.fillPoly(result, [pts], self.color)

        # Draw limbs as thick lines
        limb_thickness = max(20, min(frame.shape[:2]) // 20)

        for start_idx, end_idx in self.BODY_CONNECTIONS:
            if visibility[start_idx] > 0.5 and visibility[end_idx] > 0.5:
                start_pt = tuple(coords[start_idx])
                end_pt = tuple(coords[end_idx])
                cv2.line(result, start_pt, end_pt, self.color, limb_thickness)

        return result

    def _render_outline(
        self,
        frame: np.ndarray,
        coords: np.ndarray,
        visibility: np.ndarray
    ) -> np.ndarray:
        """Render body outline only."""
        result = frame.copy()

        # Draw connections as outline
        for start_idx, end_idx in self.BODY_CONNECTIONS:
            if visibility[start_idx] > 0.5 and visibility[end_idx] > 0.5:
                start_pt = tuple(coords[start_idx])
                end_pt = tuple(coords[end_idx])
                cv2.line(result, start_pt, end_pt, self.color, self.line_thickness)

        return result

    def _render_custom(
        self,
        frame: np.ndarray,
        coords: np.ndarray,
        visibility: np.ndarray,
        replace_body: bool
    ) -> np.ndarray:
        """Render custom avatar image deformed to pose."""
        if self._custom_avatar is None:
            return self._render_silhouette(frame, coords, visibility, replace_body)

        # TODO: Implement pose-driven deformation of custom avatar
        # This requires more complex warping logic
        return self._render_silhouette(frame, coords, visibility, replace_body)

    def _preserve_face(
        self,
        original: np.ndarray,
        rendered: np.ndarray,
        coords: np.ndarray,
        visibility: np.ndarray
    ) -> np.ndarray:
        """Preserve original face area."""
        result = rendered.copy()
        h, w = original.shape[:2]

        # Get face landmarks
        face_indices = [
            PoseLandmarkIndex.NOSE,
            PoseLandmarkIndex.LEFT_EYE,
            PoseLandmarkIndex.RIGHT_EYE,
            PoseLandmarkIndex.LEFT_EAR,
            PoseLandmarkIndex.RIGHT_EAR,
            PoseLandmarkIndex.MOUTH_LEFT,
            PoseLandmarkIndex.MOUTH_RIGHT,
        ]

        face_pts = []
        for idx in face_indices:
            if visibility[idx] > 0.5:
                face_pts.append(coords[idx])

        if len(face_pts) < 3:
            return result

        face_pts = np.array(face_pts)

        # Get face bounding box with padding
        x1, y1 = face_pts.min(axis=0)
        x2, y2 = face_pts.max(axis=0)

        face_w, face_h = x2 - x1, y2 - y1
        pad = max(face_w, face_h) // 2

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        # Create elliptical mask for face
        mask = np.zeros((h, w), dtype=np.float32)
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = ((x2 - x1) // 2, (y2 - y1) // 2)

        if axes[0] > 0 and axes[1] > 0:
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (21, 21), 0)

            # Blend original face into result
            mask_3ch = np.stack([mask] * 3, axis=-1)
            result = (mask_3ch * original + (1 - mask_3ch) * result).astype(np.uint8)

        return result

    def set_color(self, color: Tuple[int, int, int]) -> None:
        """Set avatar color (BGR)."""
        self.color = color

    def set_type(self, avatar_type: AvatarType) -> None:
        """Set avatar type."""
        self.avatar_type = avatar_type


def create_avatar_mask(
    pose_result: PoseResult,
    image_shape: Tuple[int, int],
    include_face: bool = False
) -> np.ndarray:
    """
    Create body mask from pose detection.

    Args:
        pose_result: Pose detection result
        image_shape: (height, width)
        include_face: Include face region in mask

    Returns:
        Binary mask (0-255)
    """
    if pose_result.segmentation_mask is not None:
        mask = pose_result.segmentation_mask
        mask = cv2.resize(mask, (image_shape[1], image_shape[0]))
        mask = (mask > 0.5).astype(np.uint8) * 255

        if not include_face:
            # Remove face region
            h, w = image_shape

            face_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # Face landmarks
            face_pts = []

            for idx in face_indices:
                if pose_result.landmarks[idx].visibility > 0.5:
                    lm = pose_result.landmarks[idx]
                    face_pts.append((int(lm.x * w), int(lm.y * h)))

            if len(face_pts) >= 3:
                face_pts = np.array(face_pts)
                x1, y1 = face_pts.min(axis=0)
                x2, y2 = face_pts.max(axis=0)

                face_w, face_h = x2 - x1, y2 - y1
                pad = max(face_w, face_h) // 2

                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)

                mask[y1:y2, x1:x2] = 0

        return mask

    return np.zeros(image_shape, dtype=np.uint8)
