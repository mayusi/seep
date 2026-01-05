"""
Real-time preview panel with advanced visualization.

Features:
- Dual view modes: single/side-by-side comparison
- FPS counter and performance statistics
- Face detection visualization (landmarks, bounding boxes)
- Recording capability
"""
import customtkinter as ctk
from customtkinter import CTkFont
import cv2
import numpy as np
from PIL import Image
from typing import Optional, Tuple
import logging
import time

logger = logging.getLogger(__name__)


class PreviewPanel(ctk.CTkFrame):
    """Advanced preview panel with real-time visualization."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        # State
        self._view_mode = "single"  # "single", "side-by-side"
        self._show_landmarks = False
        self._show_bbox = False
        self._recording = False
        self._video_writer: Optional[cv2.VideoWriter] = None

        # Performance tracking
        self._fps_samples = []
        self._max_samples = 30

        # UI elements
        self._original_label: Optional[ctk.CTkLabel] = None
        self._swapped_label: Optional[ctk.CTkLabel] = None
        self._stats_frame: Optional[ctk.CTkFrame] = None
        self._fps_label: Optional[ctk.CTkLabel] = None
        self._timing_labels: dict = {}
        self._recording_indicator: Optional[ctk.CTkLabel] = None

        self._create_ui()

    def _create_ui(self):
        """Create the preview UI."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)  # Controls bar
        self.grid_rowconfigure(1, weight=1)  # Preview area
        self.grid_rowconfigure(2, weight=0)  # Stats bar

        # Top controls bar
        controls_bar = ctk.CTkFrame(self, height=40, fg_color="transparent")
        controls_bar.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        controls_bar.grid_columnconfigure(2, weight=1)

        # View mode selector
        ctk.CTkLabel(
            controls_bar,
            text="View:",
            font=CTkFont(size=12)
        ).grid(row=0, column=0, padx=5)

        self._view_var = ctk.StringVar(value="single")
        view_menu = ctk.CTkSegmentedButton(
            controls_bar,
            values=["single", "side-by-side"],
            variable=self._view_var,
            command=self._on_view_change
        )
        view_menu.grid(row=0, column=1, padx=5)

        # Visualization toggles
        viz_frame = ctk.CTkFrame(controls_bar, fg_color="transparent")
        viz_frame.grid(row=0, column=2, padx=5, sticky="e")

        self._landmarks_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            viz_frame,
            text="Landmarks",
            variable=self._landmarks_var,
            command=self._on_landmarks_toggle,
            width=90
        ).pack(side="left", padx=3)

        self._bbox_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            viz_frame,
            text="BBox",
            variable=self._bbox_var,
            command=self._on_bbox_toggle,
            width=70
        ).pack(side="left", padx=3)

        # Recording button
        self._record_button = ctk.CTkButton(
            controls_bar,
            text="Record",
            width=80,
            height=28,
            fg_color="red",
            command=self._toggle_recording
        )
        self._record_button.grid(row=0, column=3, padx=5)

        # Preview area
        self._preview_container = ctk.CTkFrame(self)
        self._preview_container.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self._preview_container.grid_columnconfigure(0, weight=1)
        self._preview_container.grid_rowconfigure(0, weight=1)

        # Single view label (default)
        self._single_label = ctk.CTkLabel(
            self._preview_container,
            text="Preview will appear here\n\nStart camera to begin",
            font=CTkFont(size=16)
        )
        self._single_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Side-by-side view (hidden initially)
        self._side_by_side_frame = ctk.CTkFrame(self._preview_container)

        # Stats bar at bottom
        self._stats_frame = ctk.CTkFrame(self, height=80, fg_color=("gray85", "gray20"))
        self._stats_frame.grid(row=2, column=0, sticky="ew", padx=5, pady=5)
        self._stats_frame.grid_propagate(False)

        self._create_stats_ui()

    def _create_stats_ui(self):
        """Create statistics display."""
        stats_container = ctk.CTkFrame(self._stats_frame, fg_color="transparent")
        stats_container.pack(fill="both", expand=True, padx=10, pady=5)

        # FPS display (large and prominent)
        fps_frame = ctk.CTkFrame(stats_container, fg_color="transparent")
        fps_frame.pack(side="left", fill="y", padx=10)

        ctk.CTkLabel(
            fps_frame,
            text="FPS",
            font=CTkFont(size=10),
            text_color="gray"
        ).pack()

        self._fps_label = ctk.CTkLabel(
            fps_frame,
            text="--",
            font=CTkFont(size=32, weight="bold"),
            text_color="green"
        )
        self._fps_label.pack()

        # Separator
        ctk.CTkFrame(
            stats_container,
            width=2,
            fg_color="gray"
        ).pack(side="left", fill="y", padx=10)

        # Timing breakdown
        timing_frame = ctk.CTkFrame(stats_container, fg_color="transparent")
        timing_frame.pack(side="left", fill="both", expand=True, padx=5)

        # Create grid of timing stats
        timing_labels = [
            ("Detection", "detection"),
            ("Swap", "swap"),
            ("Enhancement", "enhance"),
            ("Blending", "blend"),
            ("Total", "total")
        ]

        for i, (label, key) in enumerate(timing_labels):
            col = i % 5

            # Label
            ctk.CTkLabel(
                timing_frame,
                text=label,
                font=CTkFont(size=9),
                text_color="gray"
            ).grid(row=0, column=col, padx=8, sticky="w")

            # Value
            value_label = ctk.CTkLabel(
                timing_frame,
                text="-- ms",
                font=CTkFont(size=13, weight="bold")
            )
            value_label.grid(row=1, column=col, padx=8, sticky="w")
            self._timing_labels[key] = value_label

        # Recording indicator (right side)
        self._recording_indicator = ctk.CTkLabel(
            stats_container,
            text="",
            font=CTkFont(size=12, weight="bold"),
            text_color="red"
        )
        self._recording_indicator.pack(side="right", padx=10)

    def _on_view_change(self, value: str):
        """Handle view mode change."""
        self._view_mode = value
        self._update_view_layout()

    def _update_view_layout(self):
        """Update layout based on view mode."""
        if self._view_mode == "single":
            # Hide side-by-side, show single
            self._side_by_side_frame.grid_forget()
            self._single_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        else:  # side-by-side
            # Hide single, show side-by-side
            self._single_label.grid_forget()
            self._side_by_side_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

            # Configure side-by-side layout
            self._side_by_side_frame.grid_columnconfigure(0, weight=1)
            self._side_by_side_frame.grid_columnconfigure(1, weight=1)
            self._side_by_side_frame.grid_rowconfigure(0, weight=0)
            self._side_by_side_frame.grid_rowconfigure(1, weight=1)

            # Original label (left)
            if not hasattr(self, '_original_label') or self._original_label is None:
                ctk.CTkLabel(
                    self._side_by_side_frame,
                    text="Original",
                    font=CTkFont(size=12, weight="bold")
                ).grid(row=0, column=0, pady=2)

                self._original_label = ctk.CTkLabel(
                    self._side_by_side_frame,
                    text="Original"
                )
                self._original_label.grid(row=1, column=0, sticky="nsew", padx=5)

            # Swapped label (right)
            if not hasattr(self, '_swapped_label') or self._swapped_label is None:
                ctk.CTkLabel(
                    self._side_by_side_frame,
                    text="Face Swapped",
                    font=CTkFont(size=12, weight="bold")
                ).grid(row=0, column=1, pady=2)

                self._swapped_label = ctk.CTkLabel(
                    self._side_by_side_frame,
                    text="Swapped"
                )
                self._swapped_label.grid(row=1, column=1, sticky="nsew", padx=5)

    def _on_landmarks_toggle(self):
        """Toggle landmark visualization."""
        self._show_landmarks = self._landmarks_var.get()

    def _on_bbox_toggle(self):
        """Toggle bounding box visualization."""
        self._show_bbox = self._bbox_var.get()

    def _toggle_recording(self):
        """Toggle video recording."""
        if self._recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        """Start video recording."""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = f"output_video_{timestamp}.mp4"

            # Get frame size (will be set on first frame)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._video_writer = cv2.VideoWriter(
                output_path,
                fourcc,
                30.0,
                (640, 480)  # Will be updated with actual size
            )

            self._recording = True
            self._record_button.configure(text="Stop", fg_color="darkred")
            self._recording_indicator.configure(text="● REC")

            logger.info(f"Recording started: {output_path}")

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")

    def _stop_recording(self):
        """Stop video recording."""
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        self._recording = False
        self._record_button.configure(text="Record", fg_color="red")
        self._recording_indicator.configure(text="")

        logger.info("Recording stopped")

    def update_frame(
        self,
        frame: np.ndarray,
        swapped_frame: Optional[np.ndarray] = None,
        faces: Optional[list] = None,
        stats: Optional[dict] = None
    ):
        """
        Update preview with new frame.

        Args:
            frame: Original frame (BGR)
            swapped_frame: Face-swapped frame (BGR)
            faces: List of detected faces (for visualization)
            stats: Performance statistics dict
        """
        try:
            # Draw visualizations if enabled
            display_frame = frame.copy()
            if self._show_landmarks or self._show_bbox:
                display_frame = self._draw_face_overlays(display_frame, faces)

            # Update view based on mode
            if self._view_mode == "single":
                # Show swapped if available, otherwise original
                to_display = swapped_frame if swapped_frame is not None else display_frame
                self._update_single_view(to_display)
            else:
                # Show both original and swapped
                self._update_side_by_side_view(
                    display_frame,
                    swapped_frame if swapped_frame is not None else frame
                )

            # Update stats
            if stats:
                self._update_stats(stats)

            # Record frame if recording
            if self._recording and swapped_frame is not None:
                self._record_frame(swapped_frame)

        except Exception as e:
            logger.error(f"Failed to update frame: {e}")

    def _draw_face_overlays(self, frame: np.ndarray, faces: Optional[list]) -> np.ndarray:
        """Draw face detection overlays."""
        if faces is None:
            return frame

        result = frame.copy()

        for face in faces:
            # Draw bounding box
            if self._show_bbox and hasattr(face, 'bbox'):
                bbox = face.bbox.astype(int)
                cv2.rectangle(
                    result,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    (0, 255, 0),
                    2
                )

                # Draw confidence
                if hasattr(face, 'det_score'):
                    conf_text = f"{face.det_score:.2f}"
                    cv2.putText(
                        result,
                        conf_text,
                        (bbox[0], bbox[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1
                    )

            # Draw landmarks
            if self._show_landmarks and hasattr(face, 'kps'):
                kps = face.kps.astype(int)
                for point in kps:
                    cv2.circle(result, tuple(point), 2, (0, 0, 255), -1)

        return result

    def _update_single_view(self, frame: np.ndarray):
        """Update single view display."""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Get available size
        width = self._preview_container.winfo_width()
        height = self._preview_container.winfo_height()

        if width < 100 or height < 100:
            width, height = 800, 600

        # Resize maintaining aspect ratio
        h, w = frame_rgb.shape[:2]
        scale = min(width / w, height / h)
        new_w, new_h = int(w * scale), int(h * scale)

        if new_w > 0 and new_h > 0:
            frame_resized = cv2.resize(frame_rgb, (new_w, new_h))

            # Convert to PIL and display
            pil_image = Image.fromarray(frame_resized)
            photo = ctk.CTkImage(pil_image, size=(new_w, new_h))

            self._single_label.configure(image=photo, text="")
            self._single_label._image = photo

    def _update_side_by_side_view(
        self,
        original: np.ndarray,
        swapped: np.ndarray
    ):
        """Update side-by-side comparison view."""
        # Get available size (half width for each)
        container_width = self._side_by_side_frame.winfo_width()
        container_height = self._side_by_side_frame.winfo_height()

        if container_width < 100 or container_height < 100:
            container_width, container_height = 800, 600

        # Each preview gets half the width (minus padding)
        preview_width = (container_width - 40) // 2
        preview_height = container_height - 60  # Account for title

        # Update original
        self._update_preview_label(
            self._original_label,
            original,
            preview_width,
            preview_height
        )

        # Update swapped
        self._update_preview_label(
            self._swapped_label,
            swapped,
            preview_width,
            preview_height
        )

    def _update_preview_label(
        self,
        label: ctk.CTkLabel,
        frame: np.ndarray,
        max_width: int,
        max_height: int
    ):
        """Update a preview label with frame."""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize maintaining aspect ratio
        h, w = frame_rgb.shape[:2]
        scale = min(max_width / w, max_height / h)
        new_w, new_h = int(w * scale), int(h * scale)

        if new_w > 0 and new_h > 0:
            frame_resized = cv2.resize(frame_rgb, (new_w, new_h))

            # Convert to PIL and display
            pil_image = Image.fromarray(frame_resized)
            photo = ctk.CTkImage(pil_image, size=(new_w, new_h))

            label.configure(image=photo, text="")
            label._image = photo

    def _update_stats(self, stats: dict):
        """Update performance statistics."""
        # Update FPS (with smoothing)
        if hasattr(stats, 'fps'):
            fps = stats.fps
            self._fps_samples.append(fps)
            if len(self._fps_samples) > self._max_samples:
                self._fps_samples.pop(0)

            avg_fps = sum(self._fps_samples) / len(self._fps_samples)

            # Color code FPS
            if avg_fps >= 25:
                color = "green"
            elif avg_fps >= 15:
                color = "orange"
            else:
                color = "red"

            self._fps_label.configure(
                text=f"{avg_fps:.1f}",
                text_color=color
            )

        # Update timing breakdown (support both old pipeline and DLC stats)
        timing_map = {
            'detection': ['detection_time_ms', 'detection_ms'],  # Old / DLC
            'swap': ['swap_time_ms', 'swap_ms'],
            'enhance': ['enhance_time_ms'],
            'blend': ['blend_time_ms'],
            'total': ['total_time_ms', 'total_ms']
        }

        for key, stat_keys in timing_map.items():
            value = None
            for stat_key in stat_keys:
                if hasattr(stats, stat_key):
                    value = getattr(stats, stat_key)
                    break
            if value is not None and value > 0:
                self._timing_labels[key].configure(text=f"{value:.0f} ms")
            else:
                self._timing_labels[key].configure(text="-- ms")

    def _record_frame(self, frame: np.ndarray):
        """Record a frame to video file."""
        if self._video_writer is not None:
            try:
                # Reinitialize writer with correct size on first frame
                if self._video_writer.get(cv2.CAP_PROP_FRAME_WIDTH) == 640:
                    h, w = frame.shape[:2]
                    self._video_writer.release()

                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    output_path = f"output_video_{timestamp}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    self._video_writer = cv2.VideoWriter(
                        output_path,
                        fourcc,
                        30.0,
                        (w, h)
                    )

                self._video_writer.write(frame)
            except Exception as e:
                logger.error(f"Failed to record frame: {e}")

    def cleanup(self):
        """Clean up resources."""
        self._stop_recording()
