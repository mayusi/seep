"""
Main application window using CustomTkinter.

Updated to use Deep-Live-Cam singleton architecture.
"""
import customtkinter as ctk
from customtkinter import CTkFont
import cv2
import numpy as np
from PIL import Image
from typing import Optional
import threading
import logging
import time

from ..core.state import AppState
from ..core.execution import check_gpu_available
from ..capture.webcam import WebcamCapture, list_cameras
from ..utils.image import read_image
from config.settings import get_settings

# Import globals and singletons - Deep-Live-Cam architecture
from src import globals
from src.face_analyser import get_one_face, get_face_analyser
from src.face_swapper import process_frame, get_face_swapper
from src.core.pipeline_threaded import ThreadedPipeline

logger = logging.getLogger(__name__)

# Set appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class MainWindow(ctk.CTk):
    """Main application window with Deep-Live-Cam singleton architecture."""

    def __init__(self):
        super().__init__()

        self.title("Real-Time Face Swap - DLC")
        self.geometry("1280x750")
        self.minsize(1000, 650)

        # State
        self.settings = get_settings()
        self.app_state = AppState()

        # Webcam
        self.webcam: Optional[WebcamCapture] = None

        # Processing
        self._processing = False
        self._process_thread: Optional[threading.Thread] = None
        self._pipeline: Optional[ThreadedPipeline] = None  # Threaded pipeline
        self._initialized = False

        # Virtual camera
        self._virtual_cam = None
        self._vcam_enabled = False

        # Voice conversion
        self._voice_streamer = None
        self._voice_enabled = False

        # FPS tracking
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._current_fps = 0.0
        self._last_process_time = 0.0

        # UI elements
        self._preview_label: Optional[ctk.CTkLabel] = None
        self._source_label: Optional[ctk.CTkLabel] = None
        self._status_label: Optional[ctk.CTkLabel] = None
        self._fps_label: Optional[ctk.CTkLabel] = None
        self._timing_label: Optional[ctk.CTkLabel] = None
        self._pipeline_label: Optional[ctk.CTkLabel] = None
        self._start_button: Optional[ctk.CTkButton] = None
        self._swap_toggle: Optional[ctk.CTkSwitch] = None
        self._quality_mode_var: Optional[ctk.StringVar] = None

        # Build UI
        self._create_ui()

        # Initialize singletons
        self._initialize_singletons()

        # Handle window close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _create_ui(self) -> None:
        """Create the user interface."""

        # Main container
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left sidebar - scrollable
        sidebar = ctk.CTkScrollableFrame(self, width=260)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Title
        title = ctk.CTkLabel(
            sidebar,
            text="Face Swap Pro",
            font=CTkFont(size=24, weight="bold")
        )
        title.pack(pady=15)

        # Source face section
        source_frame = ctk.CTkFrame(sidebar)
        source_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            source_frame,
            text="Source Face",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=5)

        # Source face preview (smaller)
        self._source_label = ctk.CTkLabel(
            source_frame,
            text="No face loaded",
            width=150,
            height=150
        )
        self._source_label.pack(pady=3)

        # Load source button
        ctk.CTkButton(
            source_frame,
            text="Load Face Image",
            command=self._load_source_face
        ).pack(pady=10)

        # Clear source button
        ctk.CTkButton(
            source_frame,
            text="Clear",
            command=self._clear_source_face,
            fg_color="transparent",
            border_width=1
        ).pack(pady=5)

        # Process single image button (for testing)
        ctk.CTkButton(
            source_frame,
            text="Process Image",
            command=self._process_single_image,
            fg_color="#8B5CF6"
        ).pack(pady=10)

        # Controls section
        controls_frame = ctk.CTkFrame(sidebar)
        controls_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            controls_frame,
            text="Controls",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=5)

        # Swap toggle
        self._swap_toggle = ctk.CTkSwitch(
            controls_frame,
            text="Enable Face Swap",
            command=self._toggle_swap
        )
        self._swap_toggle.pack(pady=10)

        # Quality mode selector
        quality_frame = ctk.CTkFrame(controls_frame)
        quality_frame.pack(fill="x", pady=10)

        ctk.CTkLabel(quality_frame, text="Quality Mode:").pack(side="left", padx=5)

        self._quality_mode_var = ctk.StringVar(value="balanced")  # Default to BALANCED for quality
        quality_menu = ctk.CTkOptionMenu(
            quality_frame,
            values=["fast", "balanced", "quality"],
            variable=self._quality_mode_var,
            command=self._on_quality_change
        )
        quality_menu.pack(side="right", padx=5)

        # Enhancement settings (for quality mode)
        self._enhancement_frame = ctk.CTkFrame(controls_frame)
        self._enhancement_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(
            self._enhancement_frame,
            text="Enhancement",
            font=CTkFont(size=12, weight="bold")
        ).pack(pady=3)

        # Fidelity slider
        fidelity_frame = ctk.CTkFrame(self._enhancement_frame)
        fidelity_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(fidelity_frame, text="Fidelity:", font=CTkFont(size=11)).pack(side="left", padx=5)

        self._fidelity_slider = ctk.CTkSlider(
            fidelity_frame,
            from_=0,
            to=1,
            number_of_steps=10,
            command=self._on_fidelity_change
        )
        self._fidelity_slider.set(0.5)
        self._fidelity_slider.pack(side="right", padx=5, fill="x", expand=True)

        # Blend method
        blend_frame = ctk.CTkFrame(self._enhancement_frame)
        blend_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(blend_frame, text="Blend:", font=CTkFont(size=11)).pack(side="left", padx=5)

        self._blend_var = ctk.StringVar(value="laplacian")
        blend_menu = ctk.CTkOptionMenu(
            blend_frame,
            values=["laplacian", "poisson", "mixed", "alpha"],
            variable=self._blend_var,
            command=self._on_blend_change,
            width=90
        )
        blend_menu.pack(side="right", padx=5)

        # Color correction toggle
        self._color_var = ctk.BooleanVar(value=True)
        color_check = ctk.CTkCheckBox(
            self._enhancement_frame,
            text="Color Correction",
            variable=self._color_var,
            command=self._on_color_change
        )
        color_check.pack(pady=5)

        # GFPGAN Enhancement toggle (quality boost but slower)
        self._enhance_var = ctk.BooleanVar(value=False)
        self._enhance_check = ctk.CTkCheckBox(
            self._enhancement_frame,
            text="GFPGAN Enhance",
            variable=self._enhance_var,
            command=self._on_enhance_change
        )
        self._enhance_check.pack(pady=5)

        self._enhance_warning = ctk.CTkLabel(
            self._enhancement_frame,
            text="(Slower - better quality)",
            font=CTkFont(size=9),
            text_color="gray"
        )
        self._enhance_warning.pack(pady=0)

        # Start/Stop button - PROMINENT
        self._start_button = ctk.CTkButton(
            controls_frame,
            text="START CAMERA",
            command=self._toggle_camera,
            fg_color="#22c55e",
            hover_color="#16a34a",
            height=45,
            font=CTkFont(size=14, weight="bold")
        )
        self._start_button.pack(pady=10, fill="x")

        # Camera selector
        camera_frame = ctk.CTkFrame(controls_frame)
        camera_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(camera_frame, text="Camera:").pack(side="left", padx=5)

        cameras = list_cameras()
        camera_values = [f"Camera {i}" for i in cameras] if cameras else ["No cameras"]

        self._camera_menu = ctk.CTkOptionMenu(
            camera_frame,
            values=camera_values,
            command=self._on_camera_change
        )
        self._camera_menu.pack(side="right", padx=5)

        # Virtual Camera toggle (for Google Meet, Zoom, etc.)
        self._vcam_var = ctk.BooleanVar(value=False)
        self._vcam_toggle = ctk.CTkSwitch(
            controls_frame,
            text="Virtual Camera (for calls)",
            variable=self._vcam_var,
            command=self._toggle_virtual_camera
        )
        self._vcam_toggle.pack(pady=8)

        self._vcam_status = ctk.CTkLabel(
            controls_frame,
            text="",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._vcam_status.pack(pady=2)

        # Voice Deepfake section
        voice_frame = ctk.CTkFrame(sidebar)
        voice_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            voice_frame,
            text="Voice Cloning",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=5)

        # Load voice sample button
        ctk.CTkButton(
            voice_frame,
            text="Load Voice Sample",
            command=self._load_voice_sample,
            fg_color="#8B5CF6"
        ).pack(pady=5)

        # Voice sample label
        self._voice_sample_label = ctk.CTkLabel(
            voice_frame,
            text="No voice loaded",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._voice_sample_label.pack(pady=2)

        # Voice toggle
        self._voice_var = ctk.BooleanVar(value=False)
        self._voice_toggle = ctk.CTkSwitch(
            voice_frame,
            text="Enable Voice Conversion",
            variable=self._voice_var,
            command=self._toggle_voice
        )
        self._voice_toggle.pack(pady=5)

        # Pitch shift slider
        pitch_frame = ctk.CTkFrame(voice_frame)
        pitch_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(pitch_frame, text="Pitch:", font=CTkFont(size=11)).pack(side="left", padx=5)

        self._pitch_slider = ctk.CTkSlider(
            pitch_frame,
            from_=-12,
            to=12,
            number_of_steps=24,
            command=self._on_pitch_change
        )
        self._pitch_slider.set(0)
        self._pitch_slider.pack(side="right", padx=5, fill="x", expand=True)

        self._pitch_label = ctk.CTkLabel(
            voice_frame,
            text="0 semitones",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._pitch_label.pack(pady=2)

        self._voice_status = ctk.CTkLabel(
            voice_frame,
            text="Voice conversion ready",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._voice_status.pack(pady=2)

        # Status section
        status_frame = ctk.CTkFrame(sidebar)
        status_frame.pack(fill="x", padx=10, pady=10, side="bottom")

        self._status_label = ctk.CTkLabel(
            status_frame,
            text="Initializing...",
            font=CTkFont(size=12)
        )
        self._status_label.pack(pady=3)

        self._fps_label = ctk.CTkLabel(
            status_frame,
            text="FPS: --",
            font=CTkFont(size=12, weight="bold")
        )
        self._fps_label.pack(pady=3)

        self._timing_label = ctk.CTkLabel(
            status_frame,
            text="Det: -- | Swap: -- | Enh: --",
            font=CTkFont(size=10)
        )
        self._timing_label.pack(pady=3)

        self._pipeline_label = ctk.CTkLabel(
            status_frame,
            text="Pipeline: --",
            font=CTkFont(size=10)
        )
        self._pipeline_label.pack(pady=3)

        # GPU status
        gpu_available, gpu_name = check_gpu_available()
        gpu_text = f"GPU: {gpu_name}"
        gpu_color = "green" if gpu_available else "orange"

        self._gpu_label = ctk.CTkLabel(
            status_frame,
            text=gpu_text,
            font=CTkFont(size=11),
            text_color=gpu_color
        )
        self._gpu_label.pack(pady=3)

        # Main preview area
        preview_frame = ctk.CTkFrame(self)
        preview_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        preview_frame.grid_columnconfigure(0, weight=1)
        preview_frame.grid_rowconfigure(0, weight=1)

        self._preview_label = ctk.CTkLabel(
            preview_frame,
            text="Camera preview will appear here\n\nClick 'Start Camera' to begin",
            font=CTkFont(size=16)
        )
        self._preview_label.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

    def _initialize_singletons(self) -> None:
        """Initialize the face swap singletons - Deep-Live-Cam architecture."""

        def init():
            try:
                self._update_status("Initializing face analyser...")

                # Initialize the FaceAnalysis singleton
                # This will use globals.execution_providers set by main.py
                analyser = get_face_analyser()
                if analyser is None:
                    self._update_status("Failed to initialize face analyser", error=True)
                    return

                self._update_status("Initializing face swapper...")

                # Initialize the FaceSwapper singleton
                swapper = get_face_swapper()
                if swapper is None:
                    self._update_status("Failed to load face swapper - check models", error=True)
                    return

                self._initialized = True
                self._update_status("Ready (DLC Singletons)")
                self._update_pipeline_label()
                logger.info("DLC Singletons initialized successfully")

            except Exception as e:
                logger.error(f"Initialization failed: {e}", exc_info=True)
                self._update_status(f"Error: {e}", error=True)

        # Run in thread
        threading.Thread(target=init, daemon=True).start()

    def _update_status(self, text: str, error: bool = False) -> None:
        """Update status label."""
        def update():
            if self._status_label:
                self._status_label.configure(
                    text=text,
                    text_color="red" if error else "white"
                )
        self.after(0, update)

    def _update_pipeline_label(self) -> None:
        """Update pipeline capability status."""
        def update():
            if not self._pipeline_label:
                return
            # Show provider info
            providers = globals.execution_providers
            provider_str = providers[0] if providers else "CPU"
            self._pipeline_label.configure(
                text=f"Pipeline: DLC Singletons | {provider_str}"
            )

        self.after(0, update)

    def _load_source_face(self) -> None:
        """Load source face from file - sets globals.source_face."""
        from tkinter import filedialog, messagebox

        if not self._initialized:
            self._update_status("Not ready - wait for initialization", error=True)
            return

        filepath = filedialog.askopenfilename(
            title="Select Face Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )

        if not filepath:
            return

        try:
            self._update_status("Processing source face...")
            logger.info(f"=== LOADING SOURCE FACE FROM: {filepath}")

            # Read image
            image = read_image(filepath)
            if image is None:
                logger.error(f"Failed to read image from {filepath}")
                self._update_status("Failed to read image", error=True)
                messagebox.showerror("Error", f"Could not read image file:\n{filepath}")
                return

            logger.info(f"=== Image loaded successfully, shape: {image.shape}, dtype: {image.dtype}")

            # Detect face using singleton - this uses the NEW DLC architecture
            logger.info(f"=== Calling get_one_face() - DLC singleton pattern")
            face = get_one_face(image)

            if face is None:
                logger.error("=== get_one_face() returned None - no face detected!")
                self._update_status("No face detected in image", error=True)
                messagebox.showwarning("No Face", "No face was detected in the image.\nTry a clearer photo with a visible face.")
                return

            # Log face details
            logger.info(f"=== FACE DETECTED SUCCESSFULLY!")
            logger.info(f"    bbox: {face.bbox}")
            logger.info(f"    det_score: {face.det_score}")
            logger.info(f"    has kps: {face.kps is not None}")
            logger.info(f"    has embedding: {face.embedding is not None}")

            # Set source face in globals - Deep-Live-Cam pattern
            globals.source_face = face
            logger.info(f"=== globals.source_face SET - DLC pattern working!")

            # Update preview
            self._update_source_preview(image)
            self._update_status("Source face ready!")

            # Also update app state for compatibility
            self.app_state.source_image = image

            logger.info("=== Source face loading COMPLETE")

        except Exception as e:
            logger.error(f"=== EXCEPTION in _load_source_face: {e}", exc_info=True)
            self._update_status(f"Error: {e}", error=True)
            from tkinter import messagebox
            messagebox.showerror("Error", f"Failed to load face:\n{str(e)}")

    def _update_source_preview(self, image: np.ndarray) -> None:
        """Update source face preview."""
        try:
            # Resize for preview
            preview_size = 180
            h, w = image.shape[:2]
            scale = preview_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h))

            # Convert to PIL
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            photo = ctk.CTkImage(pil_image, size=(new_w, new_h))

            self._source_label.configure(image=photo, text="")
            self._source_label._image = photo

        except Exception as e:
            logger.error(f"Failed to update source preview: {e}")

    def _clear_source_face(self) -> None:
        """Clear source face from globals."""
        globals.source_face = None
        self.app_state.clear_source_face()
        self._source_label.configure(image=None, text="No face loaded")
        self._update_status("Source face cleared")

    def _process_single_image(self) -> None:
        """Process a single target image with face swap - for testing."""
        from tkinter import filedialog, messagebox
        import os

        if globals.source_face is None:
            messagebox.showwarning("No Source", "Please load a source face first!")
            return

        # Select target image
        target_path = filedialog.askopenfilename(
            title="Select Target Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )

        if not target_path:
            return

        try:
            self._update_status("Processing image...")
            logger.info(f"=== PROCESSING SINGLE IMAGE: {target_path}")

            # Read target image
            target_img = read_image(target_path)
            if target_img is None:
                messagebox.showerror("Error", f"Could not read target image:\n{target_path}")
                return

            logger.info(f"Target image shape: {target_img.shape}")

            # Detect face in target
            from src.face_analyser import get_one_face
            target_face = get_one_face(target_img)

            if target_face is None:
                messagebox.showerror("Error", "No face detected in target image!")
                return

            logger.info(f"Target face detected: bbox={target_face.bbox}")

            # Perform face swap
            from src.face_swapper import get_face_swapper
            swapper = get_face_swapper()

            if swapper is None:
                messagebox.showerror("Error", "Face swapper not loaded!")
                return

            logger.info("Performing face swap...")
            result = swapper.get(target_img, target_face, globals.source_face, paste_back=True)

            if result is None:
                messagebox.showerror("Error", "Face swap failed!")
                return

            logger.info(f"Swap complete, result shape: {result.shape}")

            # Save output
            output_dir = os.path.dirname(target_path)
            output_name = os.path.splitext(os.path.basename(target_path))[0] + "_swapped.jpg"
            output_path = os.path.join(output_dir, output_name)

            cv2.imwrite(output_path, result)
            logger.info(f"Saved to: {output_path}")

            self._update_status(f"Saved: {output_name}")
            messagebox.showinfo("Success", f"Face swap complete!\n\nSaved to:\n{output_path}")

            # Open the output folder
            os.startfile(output_dir)

        except Exception as e:
            logger.error(f"Error processing image: {e}", exc_info=True)
            messagebox.showerror("Error", f"Failed to process image:\n{str(e)}")
            self._update_status("Processing failed", error=True)

    def _toggle_swap(self) -> None:
        """Toggle face swap on/off."""
        self.app_state.is_swapping = self._swap_toggle.get() == 1
        # Also update global state for pipeline
        globals.swap_enabled = self.app_state.is_swapping

    def _toggle_virtual_camera(self) -> None:
        """Toggle virtual camera output for video calls."""
        if self._vcam_var.get():
            # Try to start virtual camera
            try:
                import pyvirtualcam
                # Standard webcam resolution
                width, height = 1280, 720
                self._virtual_cam = pyvirtualcam.Camera(width=width, height=height, fps=30)
                self._vcam_enabled = True
                # Update pipeline if running
                if self._pipeline:
                    self._pipeline.set_virtual_camera(self._virtual_cam, True)
                self._vcam_status.configure(
                    text=f"Virtual cam: {self._virtual_cam.device}",
                    text_color="#22c55e"
                )
                logger.info(f"Virtual camera started: {self._virtual_cam.device}")
            except Exception as e:
                self._vcam_var.set(False)
                self._vcam_enabled = False
                error_msg = str(e)
                if "OBS" in error_msg or "backend" in error_msg.lower():
                    self._vcam_status.configure(
                        text="Install OBS Studio first!",
                        text_color="#ef4444"
                    )
                else:
                    self._vcam_status.configure(
                        text=f"Error: {error_msg[:30]}",
                        text_color="#ef4444"
                    )
                logger.error(f"Failed to start virtual camera: {e}")
        else:
            # Stop virtual camera
            self._vcam_enabled = False
            # Update pipeline if running
            if self._pipeline:
                self._pipeline.set_virtual_camera(None, False)
            if self._virtual_cam is not None:
                try:
                    self._virtual_cam.close()
                except:
                    pass
                self._virtual_cam = None
            self._vcam_status.configure(text="", text_color="gray")
            logger.info("Virtual camera stopped")

    def _on_quality_change(self, value: str) -> None:
        """Handle quality mode change - adjust globals settings."""
        # Map quality modes to globals settings
        if value == "fast":
            globals.sharpness = 0.0
            globals.color_correction = False
            globals.enhance_face = False
            globals.laplacian_levels = 2  # Fast pyramid blending
            globals.fast_detection = True  # Fast detection on
        elif value == "balanced":
            globals.sharpness = 0.3
            globals.color_correction = True
            globals.enhance_face = False
            globals.laplacian_levels = 3  # Balanced pyramid blending
            globals.fast_detection = True  # Fast detection still on
        else:  # quality
            globals.sharpness = 0.5
            globals.color_correction = True
            globals.enhance_face = True  # Enable GFPGAN in quality mode
            globals.laplacian_levels = 4  # High quality pyramid blending
            globals.fast_detection = False  # Full resolution detection

        if self._color_var:
            self._color_var.set(globals.color_correction)
        if hasattr(self, '_enhance_var') and self._enhance_var:
            self._enhance_var.set(globals.enhance_face)
            # Update warning label
            if globals.enhance_face:
                self._enhance_warning.configure(text="(Active - FPS will drop)", text_color="#f59e0b")
            else:
                self._enhance_warning.configure(text="(Slower - better quality)", text_color="gray")
        self._update_pipeline_label()
        logger.info(f"Quality mode changed to: {value}")

    def _on_fidelity_change(self, value: float) -> None:
        """Handle fidelity slider change - maps to sharpness."""
        globals.sharpness = value

    def _on_blend_change(self, value: str) -> None:
        """Handle blend method change - updates enhanced swapper settings."""
        # Update enhanced swapper blend method
        try:
            from src.processors.enhanced_swapper import get_enhanced_swapper
            swapper = get_enhanced_swapper()
            if swapper._blender:
                swapper._blender.blend_method = value
                logger.info(f"Blend method changed to: {value}")
        except Exception as e:
            logger.debug(f"Could not update blend method: {e}")

    def _on_color_change(self) -> None:
        """Handle color correction toggle."""
        globals.color_correction = self._color_var.get()

    def _on_enhance_change(self) -> None:
        """Handle GFPGAN enhancement toggle."""
        globals.enhance_face = self._enhance_var.get()
        if globals.enhance_face:
            self._enhance_warning.configure(text="(Active - FPS will drop)", text_color="#f59e0b")
            logger.info("GFPGAN enhancement enabled")
        else:
            self._enhance_warning.configure(text="(Slower - better quality)", text_color="gray")
            logger.info("GFPGAN enhancement disabled")

    def _load_voice_sample(self) -> None:
        """Load a voice sample file for voice cloning."""
        from tkinter import filedialog
        from pathlib import Path

        file_path = filedialog.askopenfilename(
            title="Select Voice Sample (10+ seconds recommended)",
            filetypes=[
                ("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("WAV files", "*.wav"),
                ("MP3 files", "*.mp3"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        try:
            from src.voice.rvc_converter import get_rvc_converter

            rvc = get_rvc_converter()
            if not rvc.is_initialized:
                rvc.initialize()

            path = Path(file_path)
            if rvc.load_voice_sample(path):
                # Update UI
                self._voice_sample_label.configure(
                    text=f"Voice: {path.stem[:20]}",
                    text_color="#22c55e"
                )
                self._voice_status.configure(
                    text="Voice sample loaded!",
                    text_color="#22c55e"
                )
                logger.info(f"Loaded voice sample: {path.name}")
            else:
                self._voice_sample_label.configure(
                    text="Failed to load",
                    text_color="#ef4444"
                )
                self._voice_status.configure(
                    text="Voice load failed",
                    text_color="#ef4444"
                )

        except Exception as e:
            self._voice_sample_label.configure(
                text="Error loading voice",
                text_color="#ef4444"
            )
            logger.error(f"Failed to load voice sample: {e}")

    def _toggle_voice(self) -> None:
        """Toggle voice conversion on/off."""
        if self._voice_var.get():
            self._start_voice()
        else:
            self._stop_voice()

    def _start_voice(self) -> None:
        """Start voice conversion pipeline."""
        try:
            from src.voice.audio_stream import AudioStreamer
            from src.voice.rvc_converter import get_rvc_converter

            # Initialize RVC converter
            rvc = get_rvc_converter()
            if not rvc.initialize():
                self._voice_status.configure(
                    text="No voice model found",
                    text_color="#f59e0b"
                )
                logger.warning("Voice conversion init failed - no models")
                return

            # Create audio streamer
            self._voice_streamer = AudioStreamer()
            self._voice_streamer.set_processor(rvc.convert)

            if self._voice_streamer.start():
                self._voice_enabled = True
                self._voice_status.configure(
                    text="Voice active",
                    text_color="#22c55e"
                )
                logger.info("Voice conversion started")
            else:
                self._voice_var.set(False)
                self._voice_status.configure(
                    text="Audio stream failed",
                    text_color="#ef4444"
                )

        except ImportError as e:
            self._voice_var.set(False)
            self._voice_status.configure(
                text="Install sounddevice",
                text_color="#ef4444"
            )
            logger.error(f"Voice module import error: {e}")
        except Exception as e:
            self._voice_var.set(False)
            self._voice_status.configure(
                text=f"Error: {str(e)[:20]}",
                text_color="#ef4444"
            )
            logger.error(f"Voice conversion error: {e}")

    def _stop_voice(self) -> None:
        """Stop voice conversion pipeline."""
        self._voice_enabled = False
        if self._voice_streamer:
            try:
                self._voice_streamer.stop()
            except:
                pass
            self._voice_streamer = None

        self._voice_status.configure(
            text="Voice conversion ready",
            text_color="gray"
        )
        logger.info("Voice conversion stopped")

    def _on_pitch_change(self, value: float) -> None:
        """Handle pitch shift slider change."""
        semitones = int(value)
        self._pitch_label.configure(text=f"{semitones:+d} semitones")

        try:
            from src.voice.rvc_converter import get_rvc_converter
            rvc = get_rvc_converter()
            rvc.set_pitch_shift(semitones)
        except Exception as e:
            logger.debug(f"Pitch change failed: {e}")

    def _toggle_camera(self) -> None:
        """Toggle camera on/off."""
        if self._processing:
            self._stop_processing()
        else:
            self._start_processing()

    def _on_camera_change(self, value: str) -> None:
        """Handle camera selection change."""
        try:
            index = int(value.split()[-1])
            self.settings.camera_index = index

            # Restart if running
            if self._processing:
                self._stop_processing()
                self.after(500, self._start_processing)
        except (ValueError, IndexError):
            pass

    def _start_processing(self) -> None:
        """Start video processing with threaded pipeline."""
        if self._processing:
            return

        if not self._initialized:
            self._update_status("Not ready - wait for initialization", error=True)
            return

        # Initialize webcam
        self.webcam = WebcamCapture(
            camera_index=self.settings.camera_index,
            width=self.settings.frame_width,
            height=self.settings.frame_height,
            fps=self.settings.target_fps
        )

        if not self.webcam.start():
            self._update_status("Failed to start camera", error=True)
            return

        self._processing = True
        self.app_state.is_running = True

        self._start_button.configure(text="Stop Camera", fg_color="red")
        self._update_status("Camera running (threaded pipeline)")

        # Reset FPS tracking
        self._frame_count = 0
        self._last_fps_time = time.time()

        # Create and start threaded pipeline
        self._pipeline = ThreadedPipeline(
            webcam=self.webcam,
            display_callback=self._on_frame_ready,
            process_width=640,
            target_fps=30
        )

        # Set virtual camera if enabled
        if self._vcam_enabled and self._virtual_cam is not None:
            self._pipeline.set_virtual_camera(self._virtual_cam, True)

        self._pipeline.start()

    def _stop_processing(self) -> None:
        """Stop video processing."""
        self._processing = False
        self.app_state.is_running = False

        # Stop threaded pipeline
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline = None

        if self.webcam:
            self.webcam.stop()
            self.webcam = None

        self._start_button.configure(text="Start Camera", fg_color="green")
        self._update_status("Camera stopped")

    def _process_loop(self) -> None:
        """Main processing loop - uses DLC singletons."""
        last_display_time = 0
        display_interval = 1.0 / 30  # Cap display at 30 FPS to reduce lag

        # Processing resolution (smaller = faster)
        process_width = 640  # Process at 640p for speed

        while self._processing:
            # Get LATEST frame (skip old ones to reduce latency)
            frame = self.webcam.read_latest()
            if frame is None:
                frame = self.webcam.read(timeout=0.05)
            if frame is None:
                continue

            # Track processing time
            process_start = time.time()
            original_size = (frame.shape[1], frame.shape[0])

            # Process frame using singleton - checks globals.source_face
            if self.app_state.is_swapping and globals.source_face is not None:
                # Downscale for faster processing
                h, w = frame.shape[:2]
                if w > process_width:
                    scale = process_width / w
                    small_frame = cv2.resize(frame, (process_width, int(h * scale)))
                    result_small = process_frame(small_frame)
                    # Upscale result back
                    result = cv2.resize(result_small, original_size)
                else:
                    result = process_frame(frame)
            else:
                result = frame

            self._last_process_time = (time.time() - process_start) * 1000  # ms

            # Update FPS counter
            self._frame_count += 1
            current_time = time.time()
            elapsed = current_time - self._last_fps_time
            if elapsed >= 1.0:
                self._current_fps = self._frame_count / elapsed
                self._frame_count = 0
                self._last_fps_time = current_time

            # Send to virtual camera if enabled
            if self._vcam_enabled and self._virtual_cam is not None:
                try:
                    # Virtual cam needs RGB
                    vcam_frame = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                    self._virtual_cam.send(vcam_frame)
                    self._virtual_cam.sleep_until_next_frame()
                except Exception:
                    pass  # Ignore vcam errors

            # Throttle display updates to reduce UI lag
            if current_time - last_display_time >= display_interval:
                self._display_frame(result)
                last_display_time = current_time

    def _display_frame(self, frame: np.ndarray) -> None:
        """Display frame in preview."""
        def update():
            try:
                # Convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Get preview size
                preview_w = self._preview_label.winfo_width()
                preview_h = self._preview_label.winfo_height()

                if preview_w < 100 or preview_h < 100:
                    preview_w, preview_h = 640, 480

                # Resize maintaining aspect ratio
                h, w = frame_rgb.shape[:2]
                scale = min(preview_w / w, preview_h / h)
                new_w, new_h = int(w * scale), int(h * scale)
                frame_resized = cv2.resize(frame_rgb, (new_w, new_h))

                # Convert to PIL and display
                pil_image = Image.fromarray(frame_resized)
                photo = ctk.CTkImage(pil_image, size=(new_w, new_h))

                self._preview_label.configure(image=photo, text="")
                self._preview_label._image = photo

                # Update stats using internal tracking
                self._fps_label.configure(text=f"FPS: {self._current_fps:.1f}")
                self._timing_label.configure(
                    text=f"Process: {self._last_process_time:.0f}ms"
                )

            except Exception as e:
                logger.error(f"Display update failed: {e}")

        self.after(0, update)

    def _on_frame_ready(self, frame: np.ndarray, fps: float, process_time: float) -> None:
        """Callback for threaded pipeline - displays frame with stats."""
        # Update internal tracking from pipeline
        self._current_fps = fps
        self._last_process_time = process_time

        # Display the frame
        self._display_frame(frame)

    def _on_close(self) -> None:
        """Handle window close."""
        self._stop_processing()

        # Stop voice conversion
        self._stop_voice()

        # Stop virtual camera
        if self._virtual_cam is not None:
            try:
                self._virtual_cam.close()
            except:
                pass
            self._virtual_cam = None

        # Clear globals
        globals.source_face = None

        self.destroy()


def run_app() -> None:
    """Run the application."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    app = MainWindow()
    app.mainloop()
