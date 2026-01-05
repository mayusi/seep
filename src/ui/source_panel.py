"""
Source face panel with drag-and-drop support.

Features:
- Source face preview with crop indicator
- Multiple source face support
- Face quality score display
- Drag-and-drop image loading
- Face selection and management
"""
import customtkinter as ctk
from customtkinter import CTkFont
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Callable, List
import logging
from tkinterdnd2 import DND_FILES, TkinterDnD

logger = logging.getLogger(__name__)


class SourceFaceCard(ctk.CTkFrame):
    """Card displaying a single source face."""

    def __init__(
        self,
        parent,
        face_data: dict,
        on_select: Optional[Callable] = None,
        on_remove: Optional[Callable] = None,
        **kwargs
    ):
        super().__init__(parent, **kwargs)

        self.face_data = face_data
        self._on_select = on_select
        self._on_remove = on_remove
        self._selected = False

        self._create_ui()

    def _create_ui(self):
        """Create card UI."""
        self.configure(fg_color=("gray85", "gray20"), corner_radius=8)

        # Preview image
        self._preview_label = ctk.CTkLabel(
            self,
            text="",
            width=150,
            height=150
        )
        self._preview_label.pack(pady=5, padx=5)

        # Update preview
        if 'image' in self.face_data:
            self._update_preview(self.face_data['image'])

        # Info section
        info_frame = ctk.CTkFrame(self, fg_color="transparent")
        info_frame.pack(fill="x", padx=5, pady=5)

        # Quality score
        quality = self.face_data.get('quality_score', 0)
        quality_color = self._get_quality_color(quality)

        ctk.CTkLabel(
            info_frame,
            text=f"Quality: {quality:.2f}",
            font=CTkFont(size=10),
            text_color=quality_color
        ).pack()

        # Face details
        if 'face' in self.face_data:
            face = self.face_data['face']
            if hasattr(face, 'det_score'):
                ctk.CTkLabel(
                    info_frame,
                    text=f"Confidence: {face.det_score:.2f}",
                    font=CTkFont(size=9),
                    text_color="gray"
                ).pack()

        # Buttons
        button_frame = ctk.CTkFrame(self, fg_color="transparent")
        button_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkButton(
            button_frame,
            text="Select",
            width=60,
            height=24,
            command=self._handle_select
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            button_frame,
            text="Remove",
            width=60,
            height=24,
            fg_color="red",
            command=self._handle_remove
        ).pack(side="right", padx=2)

    def _update_preview(self, image: np.ndarray):
        """Update preview image."""
        try:
            # Resize for preview
            preview_size = 140
            h, w = image.shape[:2]
            scale = preview_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h))

            # Convert to PIL
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            photo = ctk.CTkImage(pil_image, size=(new_w, new_h))

            self._preview_label.configure(image=photo, text="")
            self._preview_label._image = photo

        except Exception as e:
            logger.error(f"Failed to update preview: {e}")

    def _get_quality_color(self, quality: float) -> str:
        """Get color based on quality score."""
        if quality >= 0.8:
            return "green"
        elif quality >= 0.6:
            return "orange"
        else:
            return "red"

    def _handle_select(self):
        """Handle select button click."""
        if self._on_select:
            self._on_select(self.face_data)

    def _handle_remove(self):
        """Handle remove button click."""
        if self._on_remove:
            self._on_remove(self.face_data)

    def set_selected(self, selected: bool):
        """Set selected state."""
        self._selected = selected
        if selected:
            self.configure(border_width=2, border_color="blue")
        else:
            self.configure(border_width=0)


class SourcePanel(ctk.CTkFrame):
    """Panel for managing source faces."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        # State
        self._source_faces: List[dict] = []
        self._selected_index: int = -1

        # Callbacks
        self._on_face_selected: Optional[Callable] = None
        self._on_face_loaded: Optional[Callable] = None

        self._create_ui()

    def _create_ui(self):
        """Create source panel UI."""
        # Title
        title_frame = ctk.CTkFrame(self, fg_color="transparent")
        title_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            title_frame,
            text="Source Face",
            font=CTkFont(size=16, weight="bold")
        ).pack(side="left")

        # Info button
        ctk.CTkButton(
            title_frame,
            text="?",
            width=24,
            height=24,
            font=CTkFont(size=12),
            command=self._show_help
        ).pack(side="right")

        # Drag-and-drop area
        self._drop_frame = ctk.CTkFrame(
            self,
            height=150,
            fg_color=("gray80", "gray25"),
            border_width=2,
            border_color=("gray60", "gray40")
        )
        self._drop_frame.pack(fill="x", padx=10, pady=10)
        self._drop_frame.pack_propagate(False)

        # Drop zone label
        self._drop_label = ctk.CTkLabel(
            self._drop_frame,
            text="Drag & Drop Image Here\nor\nClick to Browse",
            font=CTkFont(size=13),
            text_color="gray"
        )
        self._drop_label.place(relx=0.5, rely=0.5, anchor="center")

        # Make clickable
        self._drop_frame.bind("<Button-1>", lambda e: self._browse_file())
        self._drop_label.bind("<Button-1>", lambda e: self._browse_file())

        # Setup drag-and-drop (if available)
        try:
            self._drop_frame.drop_target_register(DND_FILES)
            self._drop_frame.dnd_bind('<<Drop>>', self._handle_drop)
        except Exception as e:
            logger.debug(f"Drag-and-drop not available: {e}")

        # Load button
        ctk.CTkButton(
            self,
            text="Load Face Image",
            command=self._browse_file,
            height=32
        ).pack(fill="x", padx=10, pady=5)

        # Source faces list
        faces_label = ctk.CTkLabel(
            self,
            text="Loaded Faces",
            font=CTkFont(size=12, weight="bold")
        )
        faces_label.pack(pady=(15, 5))

        # Scrollable container for face cards
        self._faces_container = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        self._faces_container.pack(fill="both", expand=True, padx=10, pady=5)

        # No faces label (shown when empty)
        self._no_faces_label = ctk.CTkLabel(
            self._faces_container,
            text="No faces loaded\n\nLoad an image to begin",
            font=CTkFont(size=11),
            text_color="gray"
        )
        self._no_faces_label.pack(pady=20)

        # Clear all button
        self._clear_button = ctk.CTkButton(
            self,
            text="Clear All",
            command=self._clear_all_faces,
            fg_color="transparent",
            border_width=1,
            height=28
        )
        self._clear_button.pack(fill="x", padx=10, pady=(5, 10))

    def _browse_file(self):
        """Open file browser."""
        from tkinter import filedialog

        filepath = filedialog.askopenfilename(
            title="Select Face Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )

        if filepath:
            self._load_image(filepath)

    def _handle_drop(self, event):
        """Handle drag-and-drop."""
        try:
            # Get file path from drop data
            files = self._drop_frame.tk.splitlist(event.data)
            if files:
                filepath = files[0]
                self._load_image(filepath)
        except Exception as e:
            logger.error(f"Failed to handle drop: {e}")

    def _load_image(self, filepath: str):
        """Load image and extract faces."""
        try:
            logger.info(f"Loading image: {filepath}")

            # Read image
            from ..utils.image import read_image
            image = read_image(filepath)

            if image is None:
                self._show_error("Failed to read image")
                return

            # Callback to process face
            if self._on_face_loaded:
                face_data = self._on_face_loaded(image, filepath)
                if face_data:
                    self._add_face(face_data)
                else:
                    self._show_error("No face detected in image")
            else:
                logger.warning("No face loaded callback set")

        except Exception as e:
            logger.error(f"Failed to load image: {e}", exc_info=True)
            self._show_error(f"Error: {str(e)}")

    def _add_face(self, face_data: dict):
        """Add face to list."""
        self._source_faces.append(face_data)
        self._update_faces_display()

        # Auto-select if first face
        if len(self._source_faces) == 1:
            self._select_face(0)

    def _update_faces_display(self):
        """Update the faces display."""
        # Clear existing cards
        for widget in self._faces_container.winfo_children():
            widget.destroy()

        if not self._source_faces:
            # Show empty state
            self._no_faces_label = ctk.CTkLabel(
                self._faces_container,
                text="No faces loaded\n\nLoad an image to begin",
                font=CTkFont(size=11),
                text_color="gray"
            )
            self._no_faces_label.pack(pady=20)
            return

        # Create cards for each face
        for i, face_data in enumerate(self._source_faces):
            card = SourceFaceCard(
                self._faces_container,
                face_data,
                on_select=lambda fd, idx=i: self._select_face(idx),
                on_remove=lambda fd, idx=i: self._remove_face(idx)
            )
            card.pack(fill="x", pady=5)

            # Set selected state
            if i == self._selected_index:
                card.set_selected(True)

    def _select_face(self, index: int):
        """Select a face."""
        if 0 <= index < len(self._source_faces):
            self._selected_index = index
            self._update_faces_display()

            # Notify callback
            if self._on_face_selected:
                self._on_face_selected(self._source_faces[index])

    def _remove_face(self, index: int):
        """Remove a face."""
        if 0 <= index < len(self._source_faces):
            self._source_faces.pop(index)

            # Adjust selection
            if self._selected_index == index:
                self._selected_index = -1
                if self._source_faces:
                    self._select_face(0)
            elif self._selected_index > index:
                self._selected_index -= 1

            self._update_faces_display()

    def _clear_all_faces(self):
        """Clear all faces."""
        self._source_faces.clear()
        self._selected_index = -1
        self._update_faces_display()

        # Notify callback with None
        if self._on_face_selected:
            self._on_face_selected(None)

    def _show_error(self, message: str):
        """Show error message."""
        # Create temporary error label
        error_label = ctk.CTkLabel(
            self._drop_frame,
            text=message,
            font=CTkFont(size=11),
            text_color="red"
        )
        error_label.place(relx=0.5, rely=0.5, anchor="center")

        # Remove after 3 seconds
        self.after(3000, error_label.destroy)

    def _show_help(self):
        """Show help dialog."""
        help_text = (
            "Source Face Panel\n\n"
            "1. Load an image containing a face\n"
            "2. The face will be automatically detected\n"
            "3. Multiple faces can be loaded\n"
            "4. Select a face to use for swapping\n"
            "5. Quality score indicates face quality\n\n"
            "Supported formats: JPG, PNG, BMP, WEBP"
        )

        # Create simple help dialog
        dialog = ctk.CTkToplevel(self)
        dialog.title("Help - Source Face")
        dialog.geometry("350x250")
        dialog.resizable(False, False)

        ctk.CTkLabel(
            dialog,
            text=help_text,
            font=CTkFont(size=11),
            justify="left"
        ).pack(padx=20, pady=20)

        ctk.CTkButton(
            dialog,
            text="Close",
            command=dialog.destroy,
            width=100
        ).pack(pady=10)

    # Callback setters
    def set_face_selected_callback(self, callback: Callable):
        """Set callback for face selection."""
        self._on_face_selected = callback

    def set_face_loaded_callback(self, callback: Callable):
        """Set callback for face loading."""
        self._on_face_loaded = callback

    # Getters
    def get_selected_face(self) -> Optional[dict]:
        """Get currently selected face data."""
        if 0 <= self._selected_index < len(self._source_faces):
            return self._source_faces[self._selected_index]
        return None

    def get_all_faces(self) -> List[dict]:
        """Get all loaded faces."""
        return self._source_faces.copy()

    def has_faces(self) -> bool:
        """Check if any faces are loaded."""
        return len(self._source_faces) > 0
