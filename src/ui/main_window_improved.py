"""
Improved main application window with modern UI.

Features:
- Resizable panel layout
- Dark theme with modern styling
- Keyboard shortcuts
- Recording capability
- Better organization and user experience
"""
import customtkinter as ctk
from customtkinter import CTkFont
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import threading
import logging

from .preview_panel import PreviewPanel
from .controls_panel import ControlsPanel
from .source_panel import SourcePanel

from ..core.state import AppState
from ..core.execution import check_gpu_available
from ..core.pipeline_dlc import DLCPipeline, DLCConfig, DLCStats
from ..capture.webcam import WebcamCapture, list_cameras
from ..utils.image import read_image
from config.settings import get_settings
from src import globals

logger = logging.getLogger(__name__)

# Set appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class ImprovedMainWindow(ctk.CTk):
    """Improved main application window with modern UI."""

    def __init__(self):
        super().__init__()

        self.title("CGG Face Swap - Professional Edition")
        self.geometry("1600x900")
        self.minsize(1200, 700)

        # State
        self.settings = get_settings()
        self.app_state = AppState()

        # Pipeline (Deep-Live-Cam style with CUDA)
        self.pipeline: Optional[DLCPipeline] = None

        # Webcam
        self.webcam: Optional[WebcamCapture] = None

        # Processing
        self._processing = False
        self._process_thread: Optional[threading.Thread] = None

        # Virtual camera support (OBS integration)
        self._virtual_cam = None
        self._vcam_enabled = False

        # UI panels
        self._preview_panel: Optional[PreviewPanel] = None
        self._controls_panel: Optional[ControlsPanel] = None
        self._source_panel: Optional[SourcePanel] = None
        self._status_bar: Optional[ctk.CTkFrame] = None

        # Build UI
        self._create_ui()
        self._setup_keyboard_shortcuts()

        # Initialize pipeline
        self._initialize_pipeline()

        # Handle window close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _create_ui(self):
        """Create the user interface."""
        # Configure grid layout
        self.grid_columnconfigure(0, weight=0, minsize=250)  # Left panel
        self.grid_columnconfigure(1, weight=1, minsize=800)  # Center (preview)
        self.grid_columnconfigure(2, weight=0, minsize=300)  # Right panel
        self.grid_rowconfigure(0, weight=0)  # Top bar
        self.grid_rowconfigure(1, weight=1)  # Main content
        self.grid_rowconfigure(2, weight=0)  # Status bar

        # Top menu bar
        self._create_menu_bar()

        # Left panel - Source faces
        self._source_panel = SourcePanel(
            self,
            width=250,
            fg_color=("gray90", "gray15")
        )
        self._source_panel.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=10)

        # Set callbacks
        self._source_panel.set_face_loaded_callback(self._on_face_loaded)
        self._source_panel.set_face_selected_callback(self._on_face_selected)

        # Center panel - Preview
        self._preview_panel = PreviewPanel(
            self,
            fg_color=("gray95", "gray18")
        )
        self._preview_panel.grid(row=1, column=1, sticky="nsew", padx=5, pady=10)

        # Right panel - Controls
        self._controls_panel = ControlsPanel(
            self,
            width=300,
            fg_color=("gray90", "gray15")
        )
        self._controls_panel.grid(row=1, column=2, sticky="nsew", padx=(5, 10), pady=10)

        # Set control callbacks
        self._controls_panel.set_quality_change_callback(self._on_quality_change)
        self._controls_panel.set_blend_change_callback(self._on_blend_change)
        self._controls_panel.set_color_change_callback(self._on_color_change)
        self._controls_panel.set_detection_threshold_callback(self._on_threshold_change)
        self._controls_panel.set_fidelity_change_callback(self._on_fidelity_change)
        self._controls_panel.set_feather_change_callback(self._on_feather_change)
        self._controls_panel.set_parsing_change_callback(self._on_parsing_change)

        # Bottom status bar
        self._create_status_bar()

    def _create_menu_bar(self):
        """Create top menu bar."""
        menu_bar = ctk.CTkFrame(self, height=50, fg_color=("gray85", "gray20"))
        menu_bar.grid(row=0, column=0, columnspan=3, sticky="ew", padx=10, pady=10)
        menu_bar.grid_propagate(False)

        # Title
        ctk.CTkLabel(
            menu_bar,
            text="CGG Face Swap Pro",
            font=CTkFont(size=20, weight="bold")
        ).pack(side="left", padx=15)

        # Control buttons (right side)
        controls_frame = ctk.CTkFrame(menu_bar, fg_color="transparent")
        controls_frame.pack(side="right", padx=15)

        # Camera selector
        camera_frame = ctk.CTkFrame(controls_frame, fg_color="transparent")
        camera_frame.pack(side="left", padx=5)

        ctk.CTkLabel(
            camera_frame,
            text="Camera:",
            font=CTkFont(size=12)
        ).pack(side="left", padx=5)

        cameras = list_cameras()
        camera_values = [f"Camera {i}" for i in cameras] if cameras else ["No cameras"]

        self._camera_var = ctk.StringVar(value=camera_values[0] if camera_values else "")
        self._camera_menu = ctk.CTkOptionMenu(
            camera_frame,
            values=camera_values,
            variable=self._camera_var,
            command=self._on_camera_change,
            width=120
        )
        self._camera_menu.pack(side="left", padx=5)

        # Face swap toggle
        self._swap_var = ctk.BooleanVar(value=False)
        self._swap_switch = ctk.CTkSwitch(
            controls_frame,
            text="Enable Swap",
            variable=self._swap_var,
            command=self._on_swap_toggle,
            font=CTkFont(size=12)
        )
        self._swap_switch.pack(side="left", padx=10)

        # Virtual Camera toggle (OBS integration)
        self._vcam_var = ctk.BooleanVar(value=False)
        self._vcam_switch = ctk.CTkSwitch(
            controls_frame,
            text="Virtual Cam",
            variable=self._vcam_var,
            command=self._toggle_virtual_camera,
            font=CTkFont(size=12)
        )
        self._vcam_switch.pack(side="left", padx=10)

        # Virtual cam status
        self._vcam_status = ctk.CTkLabel(
            controls_frame,
            text="",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._vcam_status.pack(side="left", padx=2)

        # Start/Stop button
        self._start_button = ctk.CTkButton(
            controls_frame,
            text="Start Camera",
            command=self._toggle_camera,
            width=120,
            height=36,
            font=CTkFont(size=13, weight="bold"),
            fg_color="green",
            hover_color="darkgreen"
        )
        self._start_button.pack(side="left", padx=5)

    def _create_status_bar(self):
        """Create bottom status bar."""
        self._status_bar = ctk.CTkFrame(
            self,
            height=35,
            fg_color=("gray85", "gray20")
        )
        self._status_bar.grid(row=2, column=0, columnspan=3, sticky="ew", padx=10, pady=10)
        self._status_bar.grid_propagate(False)

        # Status text (left)
        self._status_label = ctk.CTkLabel(
            self._status_bar,
            text="Initializing...",
            font=CTkFont(size=11)
        )
        self._status_label.pack(side="left", padx=15)

        # Pipeline info (center)
        self._pipeline_label = ctk.CTkLabel(
            self._status_bar,
            text="Pipeline: --",
            font=CTkFont(size=10),
            text_color="gray"
        )
        self._pipeline_label.pack(side="left", padx=15)

        # GPU info (right)
        gpu_available, gpu_name = check_gpu_available()
        gpu_text = f"GPU: {gpu_name}" if gpu_available else "GPU: Not Available"
        gpu_color = "green" if gpu_available else "orange"

        self._gpu_label = ctk.CTkLabel(
            self._status_bar,
            text=gpu_text,
            font=CTkFont(size=11),
            text_color=gpu_color
        )
        self._gpu_label.pack(side="right", padx=15)

        # Keyboard shortcuts hint
        ctk.CTkLabel(
            self._status_bar,
            text="Shortcuts: Space=Start/Stop | S=Toggle Swap | Q=Quit",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(side="right", padx=15)

    def _setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts."""
        self.bind("<space>", lambda e: self._toggle_camera())
        self.bind("s", lambda e: self._toggle_swap_shortcut())
        self.bind("q", lambda e: self._on_close())
        self.bind("r", lambda e: self._preview_panel._toggle_recording())

        # Quality mode shortcuts
        self.bind("1", lambda e: self._controls_panel.set_quality_mode("fast"))
        self.bind("2", lambda e: self._controls_panel.set_quality_mode("balanced"))
        self.bind("3", lambda e: self._controls_panel.set_quality_mode("quality"))

    def _initialize_pipeline(self):
        """Initialize the face swap pipeline using Deep-Live-Cam approach with CUDA."""
        def init():
            try:
                self._update_status("Initializing DLC pipeline (CUDA)...")

                # Get models directory
                models_dir = Path(self.settings.models_dir)

                # Create DLC config (matches "balanced" mode - the UI default)
                config = DLCConfig(
                    sharpness=0.3,
                    opacity=1.0,
                    mouth_mask=False,
                    color_correction=True,
                    detect_every_n_frames=3,  # Match "balanced" mode default
                    use_swap_cache=True,      # Enable caching for good FPS
                )

                # Initialize DLC pipeline (uses insightface directly like Deep-Live-Cam)
                self.pipeline = DLCPipeline(models_dir, config)

                # Use DirectML for RTX 5070 Blackwell (CUDA not supported by onnxruntime)
                providers = [
                    'DmlExecutionProvider',
                    'CUDAExecutionProvider',
                    'CPUExecutionProvider'
                ]

                if not self.pipeline.initialize(providers=providers):
                    self._update_status("Pipeline init failed - run download_models.py", error=True)
                    return

                # Get actual provider from pipeline stats
                actual_provider = self.pipeline.stats.actual_provider
                is_cpu = "CPU" in actual_provider

                # Update status with actual provider
                if is_cpu:
                    self._update_status(f"Ready - {actual_provider} ⚠️", error=True)
                    # Show warning message box
                    self.after(500, lambda: self._show_cpu_warning())
                else:
                    self._update_status(f"Ready - {actual_provider}")

                self._update_pipeline_info()
                logger.info(f"DLC Pipeline initialized successfully with {actual_provider}")

            except Exception as e:
                logger.error(f"Initialization failed: {e}", exc_info=True)
                self._update_status(f"Error: {e}", error=True)

        # Run in thread
        threading.Thread(target=init, daemon=True).start()

    def _update_status(self, text: str, error: bool = False):
        """Update status label."""
        def update():
            if self._status_label:
                self._status_label.configure(
                    text=text,
                    text_color="red" if error else "white"
                )
        self.after(0, update)

    def _update_pipeline_info(self):
        """Update pipeline information."""
        def update():
            if not self._pipeline_label or self.pipeline is None:
                return

            # DLC Pipeline info
            info_text = "Deep-Live-Cam Pipeline | insightface.model_zoo"
            self._pipeline_label.configure(text=info_text)

        self.after(0, update)

    def _show_cpu_warning(self):
        """Show warning when running on CPU instead of GPU."""
        from tkinter import messagebox
        messagebox.showwarning(
            "⚠️ GPU Not Working - Running on CPU",
            "DirectML GPU acceleration failed!\n"
            "Performance: ~3 FPS instead of ~11 FPS\n\n"
            "HOW TO FIX:\n\n"
            "1. UPDATE GPU DRIVERS (most common fix!)\n"
            "   • NVIDIA: geforce.com/drivers\n"
            "   • AMD: amd.com/en/support\n"
            "   • Intel: intel.com/download\n\n"
            "2. Install Windows Updates\n"
            "   • Settings > Windows Update > Check for updates\n"
            "   • DirectX 12 comes with Windows 10/11 updates\n\n"
            "3. Check GPU compatibility\n"
            "   • Must support DirectX 12 (2015+ GPUs)\n\n"
            "Check launcher.log in AppData\\Roaming\\SeepByNaxte\n"
            "for detailed error information.\n\n"
            "App will continue running slowly on CPU."
        )

    # Event handlers
    def _on_face_loaded(self, image: np.ndarray, filepath: str) -> Optional[dict]:
        """Handle face loaded from source panel."""
        if self.pipeline is None or not self.pipeline.is_initialized:
            self._update_status("Pipeline not ready", error=True)
            return None

        try:
            self._update_status("Processing source face...")

            # Set source face in pipeline (DLC style)
            if not self.pipeline.set_source_face(image):
                self._update_status("No face detected in image", error=True)
                return None

            # Calculate quality score (mock for now)
            quality_score = 0.85

            # Create face data (DLC pipeline stores whole face object)
            face_data = {
                'image': image,
                'filepath': filepath,
                'face': self.pipeline._source_face,
                'quality_score': quality_score
            }

            self._update_status("Source face loaded!")
            return face_data

        except Exception as e:
            logger.error(f"Failed to load face: {e}", exc_info=True)
            self._update_status(f"Error: {e}", error=True)
            return None

    def _on_face_selected(self, face_data: Optional[dict]):
        """Handle face selection."""
        if face_data is None:
            # Clear source face
            if self.pipeline:
                self.pipeline._source_face = None
            self._update_status("Source face cleared")
        else:
            # Set source face (DLC pipeline uses whole face object)
            if self.pipeline:
                self.pipeline._source_face = face_data.get('face')
            self._update_status("Source face selected")

    def _on_quality_change(self, value: str):
        """Handle quality mode change - adjust DLC settings."""
        if self.pipeline:
            # Map quality modes to DLC config settings
            if value == "fast":
                self.pipeline.config.sharpness = 0.0
                self.pipeline.config.color_correction = False
                self.pipeline.config.detect_every_n_frames = 5
                self.pipeline.config.use_swap_cache = True  # Max FPS
            elif value == "balanced":
                self.pipeline.config.sharpness = 0.3
                self.pipeline.config.color_correction = True
                self.pipeline.config.detect_every_n_frames = 3
                self.pipeline.config.use_swap_cache = True  # Good balance
            else:  # quality
                self.pipeline.config.sharpness = 0.5
                self.pipeline.config.color_correction = True
                self.pipeline.config.detect_every_n_frames = 1      # Every frame for best tracking
                self.pipeline.config.use_swap_cache = False         # DISABLE caching (warp distorts quality)
                self.pipeline.config.mouth_change_threshold = 0.30  # Require 30% mouth change
                self.pipeline.config.preserve_inner_mouth = True    # Keep real teeth

            self._update_pipeline_info()
            logger.info(f"Quality mode: {value}")

    def _on_blend_change(self, value: str):
        """Handle blend method change - DLC uses opacity."""
        # DLC doesn't have blend methods, opacity is controlled separately
        pass

    def _on_color_change(self, value: bool):
        """Handle color correction change."""
        if self.pipeline:
            self.pipeline.config.color_correction = value

    def _on_threshold_change(self, value: float):
        """Handle detection threshold change."""
        if self.pipeline:
            self.pipeline.config.det_thresh = value

    def _on_fidelity_change(self, value: float):
        """Handle fidelity change - maps to sharpness."""
        if self.pipeline:
            self.pipeline.config.sharpness = value

    def _on_feather_change(self, value: int):
        """Handle feather change - maps to mouth mask blur."""
        if self.pipeline:
            self.pipeline.config.mouth_mask_blur = value

    def _on_parsing_change(self, value: bool):
        """Handle face parsing change - maps to mouth mask."""
        if self.pipeline:
            self.pipeline.config.mouth_mask = value

    def _on_camera_change(self, value: str):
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

    def _on_swap_toggle(self):
        """Handle swap toggle."""
        self.app_state.is_swapping = self._swap_var.get()
        # Also update global state for pipeline
        globals.swap_enabled = self.app_state.is_swapping

    def _toggle_swap_shortcut(self):
        """Toggle swap via keyboard shortcut."""
        self._swap_var.set(not self._swap_var.get())
        self._on_swap_toggle()

    def _toggle_virtual_camera(self) -> None:
        """Toggle virtual camera output for OBS/video calls."""
        if self._vcam_var.get():
            # Try to start virtual camera
            try:
                import pyvirtualcam
                # Standard webcam resolution
                width, height = 1280, 720
                # Try OBS backend first (most common)
                try:
                    self._virtual_cam = pyvirtualcam.Camera(
                        width=width, height=height, fps=30, backend='obs'
                    )
                except Exception:
                    # Fallback to auto-detect backend
                    self._virtual_cam = pyvirtualcam.Camera(
                        width=width, height=height, fps=30
                    )
                self._vcam_enabled = True
                self._vcam_status.configure(
                    text=f"→ {self._virtual_cam.device}",
                    text_color="#22c55e"
                )
                logger.info(f"Virtual camera started: {self._virtual_cam.device}")
            except Exception as e:
                self._vcam_var.set(False)
                self._vcam_enabled = False
                error_msg = str(e)
                if "OBS" in error_msg or "backend" in error_msg.lower():
                    self._vcam_status.configure(
                        text="Install OBS Virtual Cam!",
                        text_color="#ef4444"
                    )
                else:
                    self._vcam_status.configure(
                        text=f"Error: {error_msg[:25]}",
                        text_color="#ef4444"
                    )
                logger.error(f"Failed to start virtual camera: {e}")
        else:
            # Stop virtual camera
            self._vcam_enabled = False
            if self._virtual_cam is not None:
                try:
                    self._virtual_cam.close()
                except Exception:
                    pass
                self._virtual_cam = None
            self._vcam_status.configure(text="", text_color="gray")
            logger.info("Virtual camera stopped")

    def _toggle_camera(self):
        """Toggle camera on/off."""
        if self._processing:
            self._stop_processing()
        else:
            self._start_processing()

    def _start_processing(self):
        """Start video processing."""
        if self._processing:
            return

        if self.pipeline is None or not self.pipeline.is_initialized:
            self._update_status("Pipeline not ready", error=True)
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

        self._start_button.configure(
            text="Stop Camera",
            fg_color="red",
            hover_color="darkred"
        )
        self._update_status("Camera running")

        # Start processing thread
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()

    def _stop_processing(self):
        """Stop video processing."""
        self._processing = False
        self.app_state.is_running = False

        if self.webcam:
            self.webcam.stop()
            self.webcam = None

        self._start_button.configure(
            text="Start Camera",
            fg_color="green",
            hover_color="darkgreen"
        )
        self._update_status("Camera stopped")

    def _process_loop(self):
        """Main processing loop."""
        import time
        last_display_time = 0
        display_interval = 1.0 / 30  # 30 FPS display

        # Max processing resolution - scale down large frames for speed
        # 720p (1280x720) is the sweet spot for speed vs quality
        MAX_PROCESS_WIDTH = 1280
        MAX_PROCESS_HEIGHT = 720

        while self._processing:
            # Get latest frame
            frame = self.webcam.read_latest()
            if frame is None:
                frame = self.webcam.read(timeout=0.05)
            if frame is None:
                continue

            original_frame = frame.copy()
            swapped_frame = None
            faces = []
            stats = None

            # Scale down high-resolution frames for faster processing
            # (e.g., 2560x1440 -> 1280x720)
            h, w = frame.shape[:2]
            scale_factor = 1.0
            if w > MAX_PROCESS_WIDTH or h > MAX_PROCESS_HEIGHT:
                scale_factor = min(MAX_PROCESS_WIDTH / w, MAX_PROCESS_HEIGHT / h)
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # Process frame using DLC pipeline
            if self.app_state.is_swapping and self.pipeline.has_source_face:
                swapped_frame, stats = self.pipeline.process_frame(frame)
                # DLC pipeline doesn't expose detected faces list
                faces = []

                # Scale back up to original resolution for display
                if scale_factor < 1.0 and swapped_frame is not None:
                    swapped_frame = cv2.resize(swapped_frame, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                swapped_frame = original_frame  # Use original resolution for non-swapped display
                stats = None

            # Send to virtual camera if enabled
            if self._vcam_enabled and self._virtual_cam is not None and swapped_frame is not None:
                try:
                    # pyvirtualcam expects RGB, OpenCV uses BGR
                    vcam_frame = cv2.cvtColor(swapped_frame, cv2.COLOR_BGR2RGB)
                    # Resize to virtual cam resolution if needed
                    if vcam_frame.shape[1] != 1280 or vcam_frame.shape[0] != 720:
                        vcam_frame = cv2.resize(vcam_frame, (1280, 720))
                    self._virtual_cam.send(vcam_frame)
                    self._virtual_cam.sleep_until_next_frame()
                except Exception:
                    pass  # Silently handle vcam errors to not interrupt display

            # Throttle display updates
            current_time = time.time()
            if current_time - last_display_time >= display_interval:
                self._display_frame(original_frame, swapped_frame, faces, stats)
                last_display_time = current_time

    def _display_frame(
        self,
        original: np.ndarray,
        swapped: Optional[np.ndarray],
        faces: list,
        stats
    ):
        """Display frame in preview."""
        def update():
            try:
                self._preview_panel.update_frame(
                    original,
                    swapped,
                    faces,
                    stats
                )
            except Exception as e:
                logger.error(f"Display update failed: {e}")

        self.after(0, update)

    def _on_close(self):
        """Handle window close."""
        self._stop_processing()

        # Cleanup virtual camera
        if self._virtual_cam is not None:
            try:
                self._virtual_cam.close()
            except Exception:
                pass
            self._virtual_cam = None

        if self._preview_panel:
            self._preview_panel.cleanup()

        if self.pipeline:
            self.pipeline.cleanup()

        self.destroy()


def run_improved_app():
    """Run the improved application."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    app = ImprovedMainWindow()
    app.mainloop()


if __name__ == "__main__":
    run_improved_app()
