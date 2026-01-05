"""
RetinaFace SCRFD face detector.

High-accuracy face detection using SCRFD (Sample and Computation Redistribution for Face Detection).
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Detected face with bounding box and landmarks."""
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    kps: np.ndarray  # 5-point landmarks [left_eye, right_eye, nose, left_mouth, right_mouth]
    landmarks_106: Optional[np.ndarray] = None  # 106-point landmarks


class RetinaFaceDetector:
    """
    RetinaFace SCRFD face detector.

    Features:
    - Multi-scale detection
    - High accuracy on small faces
    - Fast inference with ONNX
    - Returns 5-point landmarks (kps) for alignment
    """

    def __init__(
        self,
        model_path: Path,
        session_manager,
        det_thresh: float = 0.3,  # Lower threshold for more reliable detection
        nms_thresh: float = 0.4,
        input_size: Tuple[int, int] = (640, 640)
    ):
        """
        Initialize RetinaFace detector.

        Args:
            model_path: Path to det_10g.onnx model
            session_manager: SessionManager instance
            det_thresh: Detection confidence threshold
            nms_thresh: NMS IoU threshold
            input_size: Model input size (width, height)
        """
        self.model_path = model_path
        self.session_manager = session_manager
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size
        self.session_id = "retinaface"
        self._initialized = False

        # Feature map strides for anchor generation
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2

    def initialize(self) -> bool:
        """Initialize the detector by loading the model."""
        if self._initialized:
            return True

        session = self.session_manager.load_session(
            self.model_path,
            self.session_id
        )

        if session is None:
            logger.error("Failed to load RetinaFace model")
            return False

        # Get input name
        input_info = self.session_manager.get_input_info(self.session_id)
        if input_info:
            self._input_name = input_info[0]['name']
            logger.info(f"RetinaFace input: {input_info[0]}")

        self._initialized = True
        logger.info("RetinaFace detector initialized")
        return True

    def detect(
        self,
        image: np.ndarray,
        max_faces: int = 10
    ) -> List[DetectedFace]:
        """
        Detect faces in image.

        Args:
            image: BGR image array
            max_faces: Maximum number of faces to return

        Returns:
            List of DetectedFace objects sorted by size (largest first)
        """
        if not self._initialized:
            logger.warning("Detector not initialized")
            return []

        try:
            # Preprocess
            input_blob, scale, padding = self._preprocess(image)

            # Run inference
            outputs = self.session_manager.run(
                self.session_id,
                {self._input_name: input_blob}
            )

            if outputs is None:
                return []

            # Post-process
            faces = self._postprocess(outputs, scale, padding, image.shape[:2])

            # Sort by face size (largest first) and limit
            faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)

            return faces[:max_faces]

        except Exception as e:
            logger.error(f"Detection failed: {e}", exc_info=True)
            return []

    def detect_single(self, image: np.ndarray) -> Optional[DetectedFace]:
        """Detect the largest face in image."""
        faces = self.detect(image, max_faces=1)
        return faces[0] if faces else None

    def detect_fast(
        self,
        image: np.ndarray,
        max_faces: int = 1
    ) -> List[DetectedFace]:
        """
        Fast face detection at reduced resolution.

        4x faster than regular detect (320x320 vs 640x640).
        Good for real-time tracking, use regular detect for first frame.

        Args:
            image: BGR image array
            max_faces: Maximum number of faces to return

        Returns:
            List of DetectedFace objects
        """
        if not self._initialized:
            return []

        try:
            # Downscale image first for faster processing
            h, w = image.shape[:2]
            fast_size = 320  # Half resolution

            # Calculate scale to fit in fast_size
            scale_down = min(fast_size / w, fast_size / h)

            if scale_down < 1.0:
                # Downscale image
                new_w = int(w * scale_down)
                new_h = int(h * scale_down)
                small_image = cv2.resize(image, (new_w, new_h))
            else:
                small_image = image
                scale_down = 1.0

            # Detect on smaller image
            faces = self.detect(small_image, max_faces=max_faces)

            # Scale results back to original image coordinates
            if scale_down < 1.0:
                for face in faces:
                    face.bbox /= scale_down
                    face.kps /= scale_down

            return faces

        except Exception as e:
            logger.error(f"Fast detection failed: {e}")
            return []

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for inference.

        Returns:
            (input_blob, scale, (pad_w, pad_h))
        """
        img_h, img_w = image.shape[:2]
        target_w, target_h = self.input_size

        # Calculate scale to fit image in input size
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize image
        resized = cv2.resize(image, (new_w, new_h))

        # Pad to input size
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2

        padded = np.zeros((target_h, target_w, 3), dtype=np.float32)
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

        # Normalize and transpose
        blob = padded.astype(np.float32)
        blob = (blob - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)  # HWC -> CHW
        blob = np.expand_dims(blob, 0)  # Add batch dim

        return blob, scale, (pad_w, pad_h)

    def _postprocess(
        self,
        outputs: List[np.ndarray],
        scale: float,
        padding: Tuple[int, int],
        orig_shape: Tuple[int, int]
    ) -> List[DetectedFace]:
        """
        Post-process model outputs.

        Args:
            outputs: Model output tensors
            scale: Preprocessing scale factor
            padding: (pad_w, pad_h)
            orig_shape: Original image (height, width)

        Returns:
            List of DetectedFace objects
        """
        scores_list = []
        bboxes_list = []
        kps_list = []

        pad_w, pad_h = padding
        orig_h, orig_w = orig_shape

        # Process each feature stride
        for idx, stride in enumerate(self._feat_stride_fpn):
            # Get outputs for this stride
            # SCRFD outputs are organized as: [box_8, score_8, lmk_8, box_16, score_16, lmk_16, box_32, score_32, lmk_32]
            # Order per stride is: box, score, lmk (3 outputs per stride)
            base_idx = idx * 3
            bbox_idx = base_idx + 0
            score_idx = base_idx + 1
            kps_idx = base_idx + 2

            if kps_idx >= len(outputs):
                # Model may not have kps outputs
                bboxes = outputs[bbox_idx]
                scores = outputs[score_idx]
                kps = None
            else:
                bboxes = outputs[bbox_idx]
                scores = outputs[score_idx]
                kps = outputs[kps_idx]

            # Generate anchor centers
            height = self.input_size[1] // stride
            width = self.input_size[0] // stride
            anchor_centers = self._generate_anchor_centers(height, width, stride)

            # Process detections - scores are already sigmoidized by the model
            scores = scores.reshape(-1)
            bboxes = bboxes.reshape(-1, 4)

            if kps is not None:
                kps = kps.reshape(-1, 10)

            # Filter by score
            pos_inds = np.where(scores >= self.det_thresh)[0]

            if len(pos_inds) == 0:
                continue

            pos_scores = scores[pos_inds]

            # Ensure indices are within bounds
            max_bbox_idx = bboxes.shape[0]
            max_anchor_idx = anchor_centers.shape[0]

            # Filter indices to be in bounds
            valid_mask = pos_inds < min(max_bbox_idx, max_anchor_idx)
            pos_inds = pos_inds[valid_mask]
            pos_scores = pos_scores[valid_mask]

            if len(pos_inds) == 0:
                continue

            pos_bboxes = bboxes[pos_inds]

            # Decode bboxes
            pos_bboxes = self._decode_bboxes(pos_bboxes, anchor_centers[pos_inds], stride)

            if kps is not None:
                # Check kps bounds too
                max_kps_idx = kps.shape[0]
                kps_valid_mask = pos_inds < max_kps_idx
                kps_inds = pos_inds[kps_valid_mask]
                if len(kps_inds) > 0:
                    pos_kps = kps[kps_inds]
                    pos_kps = self._decode_kps(pos_kps, anchor_centers[kps_inds], stride)
                else:
                    pos_kps = None
            else:
                pos_kps = None

            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if pos_kps is not None:
                kps_list.append(pos_kps)

        if len(scores_list) == 0:
            return []

        # Concatenate all detections
        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list)

        # Handle kps carefully - may have different size than bboxes
        kps = None
        if kps_list:
            kps = np.concatenate(kps_list)

        # Apply NMS
        keep = self._nms(bboxes, scores, self.nms_thresh)

        # Create DetectedFace objects
        faces = []
        for i in keep:
            # Transform bbox back to original image coords
            bbox = bboxes[i].copy()
            bbox[0] = (bbox[0] - pad_w) / scale
            bbox[1] = (bbox[1] - pad_h) / scale
            bbox[2] = (bbox[2] - pad_w) / scale
            bbox[3] = (bbox[3] - pad_h) / scale

            # Clip to image bounds
            bbox[0] = max(0, bbox[0])
            bbox[1] = max(0, bbox[1])
            bbox[2] = min(orig_w, bbox[2])
            bbox[3] = min(orig_h, bbox[3])

            # Skip invalid bboxes (negative size or too small)
            if bbox[2] <= bbox[0] + 10 or bbox[3] <= bbox[1] + 10:
                continue

            # Transform kps - check bounds
            if kps is not None and i < len(kps):
                face_kps = kps[i].copy().reshape(-1, 2)
                face_kps[:, 0] = (face_kps[:, 0] - pad_w) / scale
                face_kps[:, 1] = (face_kps[:, 1] - pad_h) / scale
            else:
                # Estimate kps from bbox
                face_kps = self._estimate_kps_from_bbox(bbox)

            faces.append(DetectedFace(
                bbox=bbox.astype(np.float32),
                score=float(scores[i]),
                kps=face_kps.astype(np.float32)
            ))

        return faces

    def _generate_anchor_centers(
        self,
        height: int,
        width: int,
        stride: int
    ) -> np.ndarray:
        """Generate anchor centers for a feature map."""
        y, x = np.mgrid[:height, :width]
        anchor_centers = np.stack([x, y], axis=-1).reshape(-1, 2)
        anchor_centers = (anchor_centers * stride + stride // 2).astype(np.float32)

        # Repeat for num_anchors - interleave instead of tile
        anchor_centers = np.repeat(anchor_centers, self._num_anchors, axis=0)

        return anchor_centers

    def _decode_bboxes(
        self,
        bboxes: np.ndarray,
        anchor_centers: np.ndarray,
        stride: int
    ) -> np.ndarray:
        """Decode predicted bboxes to absolute coordinates."""
        # bboxes format: [distance_left, distance_top, distance_right, distance_bottom]
        # Distances are absolute pixel offsets from anchor (NOT multiplied by stride)
        x1 = anchor_centers[:, 0] - bboxes[:, 0]
        y1 = anchor_centers[:, 1] - bboxes[:, 1]
        x2 = anchor_centers[:, 0] + bboxes[:, 2]
        y2 = anchor_centers[:, 1] + bboxes[:, 3]

        return np.stack([x1, y1, x2, y2], axis=1)

    def _decode_kps(
        self,
        kps: np.ndarray,
        anchor_centers: np.ndarray,
        stride: int  # unused but kept for API consistency
    ) -> np.ndarray:
        """Decode predicted keypoints to absolute coordinates."""
        # kps format: [x1, y1, x2, y2, ..., x5, y5] offsets from anchor
        # Offsets are absolute pixel values (NOT multiplied by stride)
        kps = kps.reshape(-1, 5, 2)
        kps[:, :, 0] = kps[:, :, 0] + anchor_centers[:, 0:1]
        kps[:, :, 1] = kps[:, :, 1] + anchor_centers[:, 1:2]
        return kps.reshape(-1, 10)

    def _nms(
        self,
        bboxes: np.ndarray,
        scores: np.ndarray,
        thresh: float
    ) -> List[int]:
        """Non-maximum suppression."""
        x1 = bboxes[:, 0]
        y1 = bboxes[:, 1]
        x2 = bboxes[:, 2]
        y2 = bboxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= thresh)[0]
            order = order[inds + 1]

        return keep

    def _estimate_kps_from_bbox(self, bbox: np.ndarray) -> np.ndarray:
        """Estimate 5-point landmarks from bounding box (fallback)."""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        # Estimate landmark positions
        kps = np.array([
            [x1 + w * 0.3, y1 + h * 0.35],   # left eye
            [x1 + w * 0.7, y1 + h * 0.35],   # right eye
            [x1 + w * 0.5, y1 + h * 0.55],   # nose
            [x1 + w * 0.35, y1 + h * 0.75],  # left mouth
            [x1 + w * 0.65, y1 + h * 0.75],  # right mouth
        ], dtype=np.float32)

        return kps

    @property
    def is_initialized(self) -> bool:
        """Check if detector is initialized."""
        return self._initialized
