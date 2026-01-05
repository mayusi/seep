"""
Controls panel for face swap settings.

Features:
- Quality mode selector
- Blend method dropdown
- Color correction toggle
- Face detection threshold slider
- Enhancement strength slider
- Deep-Live-Cam post-processing controls
- All configurable processing parameters
"""
import customtkinter as ctk
from customtkinter import CTkFont
from typing import Optional, Callable
import logging

logger = logging.getLogger(__name__)


class ControlsPanel(ctk.CTkScrollableFrame):
    """Control panel for all face swap settings."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        # Callbacks
        self._on_quality_change: Optional[Callable] = None
        self._on_blend_change: Optional[Callable] = None
        self._on_color_change: Optional[Callable] = None
        self._on_detection_threshold_change: Optional[Callable] = None
        self._on_fidelity_change: Optional[Callable] = None
        self._on_feather_change: Optional[Callable] = None
        self._on_parsing_change: Optional[Callable] = None
        # DLC post-processing callbacks
        self._on_sharpness_change: Optional[Callable] = None
        self._on_opacity_change: Optional[Callable] = None
        self._on_mouth_mask_change: Optional[Callable] = None
        self._on_interpolation_change: Optional[Callable] = None
        # Enhancement type callbacks
        self._on_lightweight_enhance_change: Optional[Callable] = None
        self._on_skin_smoothing_change: Optional[Callable] = None

        # Variables
        self._quality_var = ctk.StringVar(value="balanced")
        self._blend_var = ctk.StringVar(value="laplacian")
        self._color_var = ctk.BooleanVar(value=True)
        self._parsing_var = ctk.BooleanVar(value=True)
        # DLC post-processing variables
        self._mouth_mask_var = ctk.BooleanVar(value=False)
        # Enhancement variables
        self._lightweight_enhance_var = ctk.BooleanVar(value=True)  # Default ON for speed

        self._create_ui()

    def _create_ui(self):
        """Create the controls UI."""
        # Title
        ctk.CTkLabel(
            self,
            text="Processing Controls",
            font=CTkFont(size=16, weight="bold")
        ).pack(pady=10)

        # Quality Mode Section
        self._create_quality_section()

        # Detection Settings
        self._create_detection_section()

        # Enhancement Settings
        self._create_enhancement_section()

        # Blending Settings
        self._create_blending_section()

        # Deep-Live-Cam Post-Processing
        self._create_dlc_section()

        # Advanced Options
        self._create_advanced_section()

    def _create_quality_section(self):
        """Create quality mode selector."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Quality Mode",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        # Description
        desc_text = (
            "Fast: 30+ FPS, basic quality\n"
            "Balanced: 20+ FPS, good quality\n"
            "Quality: 10+ FPS, best quality"
        )
        ctk.CTkLabel(
            section,
            text=desc_text,
            font=CTkFont(size=10),
            text_color="gray"
        ).pack(pady=5)

        # Segmented button for quality
        quality_selector = ctk.CTkSegmentedButton(
            section,
            values=["fast", "balanced", "quality"],
            variable=self._quality_var,
            command=self._handle_quality_change
        )
        quality_selector.pack(pady=10, padx=10, fill="x")

        # Quality indicators
        indicators_frame = ctk.CTkFrame(section, fg_color="transparent")
        indicators_frame.pack(pady=5)

        self._quality_indicators = {}
        indicator_labels = [
            ("Speed", "speed"),
            ("Quality", "quality"),
            ("Memory", "memory")
        ]

        for i, (label, key) in enumerate(indicator_labels):
            frame = ctk.CTkFrame(indicators_frame, fg_color="transparent")
            frame.grid(row=0, column=i, padx=10)

            ctk.CTkLabel(
                frame,
                text=label,
                font=CTkFont(size=9),
                text_color="gray"
            ).pack()

            indicator = ctk.CTkLabel(
                frame,
                text="●●●",
                font=CTkFont(size=12)
            )
            indicator.pack()
            self._quality_indicators[key] = indicator

        self._update_quality_indicators("balanced")

    def _create_detection_section(self):
        """Create detection settings."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Face Detection",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        # Detection threshold slider
        threshold_frame = ctk.CTkFrame(section, fg_color="transparent")
        threshold_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            threshold_frame,
            text="Detection Threshold",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(threshold_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._threshold_slider = ctk.CTkSlider(
            slider_container,
            from_=0.1,
            to=0.9,
            number_of_steps=16,
            command=self._handle_threshold_change
        )
        self._threshold_slider.set(0.4)
        self._threshold_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._threshold_value_label = ctk.CTkLabel(
            slider_container,
            text="0.40",
            width=40,
            font=CTkFont(size=11)
        )
        self._threshold_value_label.pack(side="right")

        ctk.CTkLabel(
            threshold_frame,
            text="Lower = more faces detected (may be less accurate)",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

    def _create_enhancement_section(self):
        """Create enhancement settings."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Face Enhancement",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        # Lightweight enhancement toggle (5-8ms vs GFPGAN 100ms)
        lightweight_frame = ctk.CTkFrame(section, fg_color="transparent")
        lightweight_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkCheckBox(
            lightweight_frame,
            text="Lightweight Enhance (5-8ms)",
            variable=self._lightweight_enhance_var,
            command=self._handle_lightweight_enhance_change,
            font=CTkFont(size=11)
        ).pack(anchor="w", pady=5)

        ctk.CTkLabel(
            lightweight_frame,
            text="Fast enhancement, good for real-time (vs GFPGAN ~100ms)",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Skin smoothing slider
        skin_frame = ctk.CTkFrame(section, fg_color="transparent")
        skin_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            skin_frame,
            text="Skin Smoothing",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(skin_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._skin_smoothing_slider = ctk.CTkSlider(
            slider_container,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._handle_skin_smoothing_change
        )
        self._skin_smoothing_slider.set(0.0)  # Default OFF for speed
        self._skin_smoothing_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._skin_smoothing_value_label = ctk.CTkLabel(
            slider_container,
            text="0.00",
            width=40,
            font=CTkFont(size=11)
        )
        self._skin_smoothing_value_label.pack(side="right")

        ctk.CTkLabel(
            skin_frame,
            text="0 = Natural skin, 1 = Smooth (adds ~2ms)",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Fidelity slider
        fidelity_frame = ctk.CTkFrame(section, fg_color="transparent")
        fidelity_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            fidelity_frame,
            text="Enhancement Fidelity",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(fidelity_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._fidelity_slider = ctk.CTkSlider(
            slider_container,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._handle_fidelity_change
        )
        self._fidelity_slider.set(0.5)
        self._fidelity_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._fidelity_value_label = ctk.CTkLabel(
            slider_container,
            text="0.50",
            width=40,
            font=CTkFont(size=11)
        )
        self._fidelity_value_label.pack(side="right")

        ctk.CTkLabel(
            fidelity_frame,
            text="0 = More natural, 1 = More enhanced",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

    def _create_blending_section(self):
        """Create blending settings."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Blending & Color",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        # Blend method dropdown
        blend_frame = ctk.CTkFrame(section, fg_color="transparent")
        blend_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(
            blend_frame,
            text="Blend Method",
            font=CTkFont(size=11)
        ).pack(anchor="w", pady=2)

        self._blend_menu = ctk.CTkOptionMenu(
            blend_frame,
            values=["alpha", "laplacian", "poisson", "mixed"],
            variable=self._blend_var,
            command=self._handle_blend_change
        )
        self._blend_menu.pack(fill="x", pady=2)

        # Blend descriptions
        blend_descriptions = {
            "alpha": "Fastest, basic transparency blend",
            "laplacian": "Balanced quality and speed",
            "poisson": "Best quality, slower",
            "mixed": "Hybrid approach, good quality"
        }

        self._blend_desc_label = ctk.CTkLabel(
            blend_frame,
            text=blend_descriptions["laplacian"],
            font=CTkFont(size=9),
            text_color="gray"
        )
        self._blend_desc_label.pack(anchor="w", pady=2)

        # Color correction toggle
        color_frame = ctk.CTkFrame(section, fg_color="transparent")
        color_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkCheckBox(
            color_frame,
            text="Color Correction",
            variable=self._color_var,
            command=self._handle_color_change,
            font=CTkFont(size=11)
        ).pack(anchor="w", pady=5)

        ctk.CTkLabel(
            color_frame,
            text="Match swapped face color to target",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Feather amount slider
        feather_frame = ctk.CTkFrame(section, fg_color="transparent")
        feather_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            feather_frame,
            text="Edge Feathering",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(feather_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._feather_slider = ctk.CTkSlider(
            slider_container,
            from_=1,
            to=25,
            number_of_steps=12,
            command=self._handle_feather_change
        )
        self._feather_slider.set(11)
        self._feather_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._feather_value_label = ctk.CTkLabel(
            slider_container,
            text="11",
            width=40,
            font=CTkFont(size=11)
        )
        self._feather_value_label.pack(side="right")

        ctk.CTkLabel(
            feather_frame,
            text="Higher = smoother edges, lower = sharper",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

    def _create_dlc_section(self):
        """Create Deep-Live-Cam post-processing controls."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Post-Processing (DLC)",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        ctk.CTkLabel(
            section,
            text="Deep-Live-Cam quality enhancements",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(pady=(0, 5))

        # Sharpness slider
        sharpness_frame = ctk.CTkFrame(section, fg_color="transparent")
        sharpness_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(
            sharpness_frame,
            text="Sharpness",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(sharpness_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._sharpness_slider = ctk.CTkSlider(
            slider_container,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._handle_sharpness_change
        )
        self._sharpness_slider.set(0.3)
        self._sharpness_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._sharpness_value_label = ctk.CTkLabel(
            slider_container,
            text="0.30",
            width=40,
            font=CTkFont(size=11)
        )
        self._sharpness_value_label.pack(side="right")

        ctk.CTkLabel(
            sharpness_frame,
            text="0 = Off, higher = sharper face details",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Opacity slider
        opacity_frame = ctk.CTkFrame(section, fg_color="transparent")
        opacity_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(
            opacity_frame,
            text="Swap Opacity",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(opacity_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._opacity_slider = ctk.CTkSlider(
            slider_container,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._handle_opacity_change
        )
        self._opacity_slider.set(1.0)
        self._opacity_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._opacity_value_label = ctk.CTkLabel(
            slider_container,
            text="1.00",
            width=40,
            font=CTkFont(size=11)
        )
        self._opacity_value_label.pack(side="right")

        ctk.CTkLabel(
            opacity_frame,
            text="1 = Full swap, lower blends with original",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Mouth mask checkbox
        mouth_frame = ctk.CTkFrame(section, fg_color="transparent")
        mouth_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkCheckBox(
            mouth_frame,
            text="Preserve Mouth",
            variable=self._mouth_mask_var,
            command=self._handle_mouth_mask_change,
            font=CTkFont(size=11)
        ).pack(anchor="w", pady=5)

        ctk.CTkLabel(
            mouth_frame,
            text="Keep original mouth for natural speech",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

        # Interpolation slider
        interp_frame = ctk.CTkFrame(section, fg_color="transparent")
        interp_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(
            interp_frame,
            text="Temporal Smoothing",
            font=CTkFont(size=11)
        ).pack(anchor="w")

        slider_container = ctk.CTkFrame(interp_frame, fg_color="transparent")
        slider_container.pack(fill="x", pady=5)

        self._interpolation_slider = ctk.CTkSlider(
            slider_container,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._handle_interpolation_change
        )
        self._interpolation_slider.set(1.0)
        self._interpolation_slider.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._interpolation_value_label = ctk.CTkLabel(
            slider_container,
            text="1.00",
            width=40,
            font=CTkFont(size=11)
        )
        self._interpolation_value_label.pack(side="right")

        ctk.CTkLabel(
            interp_frame,
            text="1 = No smoothing, lower reduces flicker",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

    def _create_advanced_section(self):
        """Create advanced options."""
        section = ctk.CTkFrame(self, fg_color=("gray90", "gray17"))
        section.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(
            section,
            text="Advanced Options",
            font=CTkFont(size=14, weight="bold")
        ).pack(pady=(10, 5))

        # Face parsing toggle
        parsing_frame = ctk.CTkFrame(section, fg_color="transparent")
        parsing_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkCheckBox(
            parsing_frame,
            text="Face Parsing",
            variable=self._parsing_var,
            command=self._handle_parsing_change,
            font=CTkFont(size=11)
        ).pack(anchor="w", pady=5)

        ctk.CTkLabel(
            parsing_frame,
            text="Use semantic segmentation for better masks",
            font=CTkFont(size=9),
            text_color="gray"
        ).pack(anchor="w")

    # Event handlers
    def _handle_quality_change(self, value: str):
        """Handle quality mode change."""
        self._update_quality_indicators(value)
        if self._on_quality_change:
            self._on_quality_change(value)

    def _handle_blend_change(self, value: str):
        """Handle blend method change."""
        descriptions = {
            "alpha": "Fastest, basic transparency blend",
            "laplacian": "Balanced quality and speed",
            "poisson": "Best quality, slower",
            "mixed": "Hybrid approach, good quality"
        }
        self._blend_desc_label.configure(text=descriptions.get(value, ""))

        if self._on_blend_change:
            self._on_blend_change(value)

    def _handle_color_change(self):
        """Handle color correction toggle."""
        if self._on_color_change:
            self._on_color_change(self._color_var.get())

    def _handle_threshold_change(self, value: float):
        """Handle detection threshold change."""
        self._threshold_value_label.configure(text=f"{value:.2f}")
        if self._on_detection_threshold_change:
            self._on_detection_threshold_change(value)

    def _handle_fidelity_change(self, value: float):
        """Handle fidelity slider change."""
        self._fidelity_value_label.configure(text=f"{value:.2f}")
        if self._on_fidelity_change:
            self._on_fidelity_change(value)

    def _handle_feather_change(self, value: float):
        """Handle feather slider change."""
        int_value = int(value)
        # Ensure odd number for kernel size
        if int_value % 2 == 0:
            int_value += 1
        self._feather_value_label.configure(text=str(int_value))
        if self._on_feather_change:
            self._on_feather_change(int_value)

    def _handle_parsing_change(self):
        """Handle face parsing toggle."""
        if self._on_parsing_change:
            self._on_parsing_change(self._parsing_var.get())

    def _handle_sharpness_change(self, value: float):
        """Handle sharpness slider change."""
        self._sharpness_value_label.configure(text=f"{value:.2f}")
        if self._on_sharpness_change:
            self._on_sharpness_change(value)

    def _handle_opacity_change(self, value: float):
        """Handle opacity slider change."""
        self._opacity_value_label.configure(text=f"{value:.2f}")
        if self._on_opacity_change:
            self._on_opacity_change(value)

    def _handle_mouth_mask_change(self):
        """Handle mouth mask toggle."""
        if self._on_mouth_mask_change:
            self._on_mouth_mask_change(self._mouth_mask_var.get())

    def _handle_interpolation_change(self, value: float):
        """Handle interpolation slider change."""
        self._interpolation_value_label.configure(text=f"{value:.2f}")
        if self._on_interpolation_change:
            self._on_interpolation_change(value)

    def _handle_lightweight_enhance_change(self):
        """Handle lightweight enhancement toggle."""
        if self._on_lightweight_enhance_change:
            self._on_lightweight_enhance_change(self._lightweight_enhance_var.get())

    def _handle_skin_smoothing_change(self, value: float):
        """Handle skin smoothing slider change."""
        self._skin_smoothing_value_label.configure(text=f"{value:.2f}")
        if self._on_skin_smoothing_change:
            self._on_skin_smoothing_change(value)

    def _update_quality_indicators(self, mode: str):
        """Update quality mode indicators."""
        indicators = {
            "fast": {
                "speed": ("●●●", "green"),
                "quality": ("●○○", "orange"),
                "memory": ("●○○", "green")
            },
            "balanced": {
                "speed": ("●●○", "orange"),
                "quality": ("●●○", "orange"),
                "memory": ("●●○", "orange")
            },
            "quality": {
                "speed": ("●○○", "red"),
                "quality": ("●●●", "green"),
                "memory": ("●●●", "red")
            }
        }

        mode_indicators = indicators.get(mode, indicators["balanced"])
        for key, (text, color) in mode_indicators.items():
            if key in self._quality_indicators:
                self._quality_indicators[key].configure(
                    text=text,
                    text_color=color
                )

    # Callback setters
    def set_quality_change_callback(self, callback: Callable):
        """Set callback for quality mode changes."""
        self._on_quality_change = callback

    def set_blend_change_callback(self, callback: Callable):
        """Set callback for blend method changes."""
        self._on_blend_change = callback

    def set_color_change_callback(self, callback: Callable):
        """Set callback for color correction changes."""
        self._on_color_change = callback

    def set_detection_threshold_callback(self, callback: Callable):
        """Set callback for detection threshold changes."""
        self._on_detection_threshold_change = callback

    def set_fidelity_change_callback(self, callback: Callable):
        """Set callback for fidelity changes."""
        self._on_fidelity_change = callback

    def set_feather_change_callback(self, callback: Callable):
        """Set callback for feather changes."""
        self._on_feather_change = callback

    def set_parsing_change_callback(self, callback: Callable):
        """Set callback for face parsing changes."""
        self._on_parsing_change = callback

    def set_sharpness_change_callback(self, callback: Callable):
        """Set callback for sharpness changes."""
        self._on_sharpness_change = callback

    def set_opacity_change_callback(self, callback: Callable):
        """Set callback for opacity changes."""
        self._on_opacity_change = callback

    def set_mouth_mask_change_callback(self, callback: Callable):
        """Set callback for mouth mask changes."""
        self._on_mouth_mask_change = callback

    def set_interpolation_change_callback(self, callback: Callable):
        """Set callback for interpolation changes."""
        self._on_interpolation_change = callback

    def set_lightweight_enhance_change_callback(self, callback: Callable):
        """Set callback for lightweight enhancement changes."""
        self._on_lightweight_enhance_change = callback

    def set_skin_smoothing_change_callback(self, callback: Callable):
        """Set callback for skin smoothing changes."""
        self._on_skin_smoothing_change = callback

    # Getters
    def get_quality_mode(self) -> str:
        """Get current quality mode."""
        return self._quality_var.get()

    def get_blend_method(self) -> str:
        """Get current blend method."""
        return self._blend_var.get()

    def get_color_correction(self) -> bool:
        """Get color correction state."""
        return self._color_var.get()

    def get_detection_threshold(self) -> float:
        """Get detection threshold."""
        return self._threshold_slider.get()

    def get_fidelity(self) -> float:
        """Get enhancement fidelity."""
        return self._fidelity_slider.get()

    def get_feather_amount(self) -> int:
        """Get feather amount."""
        value = int(self._feather_slider.get())
        return value if value % 2 == 1 else value + 1

    def get_face_parsing(self) -> bool:
        """Get face parsing state."""
        return self._parsing_var.get()

    def get_sharpness(self) -> float:
        """Get sharpness value."""
        return self._sharpness_slider.get()

    def get_opacity(self) -> float:
        """Get opacity value."""
        return self._opacity_slider.get()

    def get_mouth_mask(self) -> bool:
        """Get mouth mask state."""
        return self._mouth_mask_var.get()

    def get_interpolation(self) -> float:
        """Get interpolation weight."""
        return self._interpolation_slider.get()

    def get_lightweight_enhance(self) -> bool:
        """Get lightweight enhancement state."""
        return self._lightweight_enhance_var.get()

    def get_skin_smoothing(self) -> float:
        """Get skin smoothing value."""
        return self._skin_smoothing_slider.get()

    # Setters
    def set_quality_mode(self, mode: str):
        """Set quality mode and trigger callback."""
        self._quality_var.set(mode)
        self._update_quality_indicators(mode)
        self._handle_quality_change(mode)  # Trigger callback so pipeline settings update

    def set_blend_method(self, method: str):
        """Set blend method."""
        self._blend_var.set(method)

    def set_color_correction(self, enabled: bool):
        """Set color correction."""
        self._color_var.set(enabled)

    def set_detection_threshold(self, value: float):
        """Set detection threshold."""
        self._threshold_slider.set(value)
        self._threshold_value_label.configure(text=f"{value:.2f}")

    def set_fidelity(self, value: float):
        """Set enhancement fidelity."""
        self._fidelity_slider.set(value)
        self._fidelity_value_label.configure(text=f"{value:.2f}")

    def set_feather_amount(self, value: int):
        """Set feather amount."""
        self._feather_slider.set(value)
        self._feather_value_label.configure(text=str(value))

    def set_face_parsing(self, enabled: bool):
        """Set face parsing."""
        self._parsing_var.set(enabled)

    def set_sharpness(self, value: float):
        """Set sharpness value."""
        self._sharpness_slider.set(value)
        self._sharpness_value_label.configure(text=f"{value:.2f}")

    def set_opacity(self, value: float):
        """Set opacity value."""
        self._opacity_slider.set(value)
        self._opacity_value_label.configure(text=f"{value:.2f}")

    def set_mouth_mask(self, enabled: bool):
        """Set mouth mask state."""
        self._mouth_mask_var.set(enabled)

    def set_interpolation(self, value: float):
        """Set interpolation weight."""
        self._interpolation_slider.set(value)
        self._interpolation_value_label.configure(text=f"{value:.2f}")

    def set_lightweight_enhance(self, enabled: bool):
        """Set lightweight enhancement state."""
        self._lightweight_enhance_var.set(enabled)

    def set_skin_smoothing(self, value: float):
        """Set skin smoothing value."""
        self._skin_smoothing_slider.set(value)
        self._skin_smoothing_value_label.configure(text=f"{value:.2f}")
