"""
Seep By Naxte - Face Swap Application Launcher

This is the main entry point for the packaged .exe
Handles:
- First-run model downloads with GUI progress
- Splash screen while loading
- Error handling and user-friendly messages
"""
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import logging

# Setup logging - write to file for debugging frozen exe (no console)
def setup_logging():
    """Setup logging to both console and file."""
    log_format = '%(asctime)s - %(levelname)s - %(message)s'

    # For frozen exe, log to AppData so we can debug issues
    if getattr(sys, 'frozen', False):
        if sys.platform == 'win32':
            log_dir = Path(os.environ.get('APPDATA', os.path.expanduser('~'))) / 'SeepByNaxte'
        else:
            log_dir = Path.home() / '.config' / 'SeepByNaxte'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / 'launcher.log'
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler(log_file, mode='w'),  # Overwrite each launch
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=logging.INFO, format=log_format)

setup_logging()
logger = logging.getLogger(__name__)

# App configuration
APP_NAME = "Seep By Naxte"
APP_VERSION = "1.0.0"
AUTHOR = "Naxte"

# Determine if we're running as frozen exe or script
def is_frozen():
    return getattr(sys, 'frozen', False)

def get_app_data_dir():
    """Get the AppData directory for storing models and config."""
    if sys.platform == 'win32':
        base = os.environ.get('APPDATA', os.path.expanduser('~'))
    else:
        base = os.path.expanduser('~/.config')

    app_dir = Path(base) / 'SeepByNaxte'
    app_dir.mkdir(parents=True, exist_ok=True)
    return app_dir

def get_models_dir():
    """Get the models directory."""
    # If running from source, use local models folder
    if not is_frozen():
        return Path(__file__).parent / 'models'

    # For packaged exe, always use AppData for online download mode
    # This ensures models persist across app updates
    return get_app_data_dir() / 'models'

def get_bundled_models_dir():
    """Get the bundled models directory (for detection models with incompatible online versions)."""
    if is_frozen():
        return Path(sys._MEIPASS) / 'bundled_models'
    else:
        return Path(__file__).parent / 'models'

# Models to download online - only the ones with compatible public versions
# Detection models are bundled with the exe (online versions have incompatible architecture)
ESSENTIAL_MODELS = [
    {
        'name': 'inswapper_128.onnx',
        'url': 'https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx',
        'size_mb': 529,
        'subdir': ''
    },
    {
        'name': 'w600k_r50.onnx',
        'url': 'https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx',
        'size_mb': 174,
        'subdir': ''
    },
    # Detection models are BUNDLED, not downloaded (online versions have different architecture)
]


class SplashScreen:
    """Splash screen with download progress."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title(APP_NAME)
        self.root.overrideredirect(True)  # No window decorations

        # Center on screen
        width, height = 500, 300
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = (screen_w - width) // 2
        y = (screen_h - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")

        # Dark theme
        self.root.configure(bg='#1a1a2e')

        # Main frame
        frame = tk.Frame(self.root, bg='#1a1a2e')
        frame.pack(expand=True, fill='both', padx=20, pady=20)

        # Title
        title = tk.Label(
            frame,
            text=APP_NAME,
            font=('Segoe UI', 32, 'bold'),
            fg='#e94560',
            bg='#1a1a2e'
        )
        title.pack(pady=(20, 5))

        # Subtitle
        subtitle = tk.Label(
            frame,
            text="Real-Time Face Swap",
            font=('Segoe UI', 14),
            fg='#888888',
            bg='#1a1a2e'
        )
        subtitle.pack(pady=(0, 20))

        # Status label
        self.status_label = tk.Label(
            frame,
            text="Initializing...",
            font=('Segoe UI', 11),
            fg='#ffffff',
            bg='#1a1a2e'
        )
        self.status_label.pack(pady=10)

        # Progress bar
        style = ttk.Style()
        style.theme_use('clam')
        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor='#16213e',
            background='#e94560',
            darkcolor='#e94560',
            lightcolor='#e94560',
            bordercolor='#16213e'
        )

        self.progress = ttk.Progressbar(
            frame,
            style="Custom.Horizontal.TProgressbar",
            length=400,
            mode='determinate'
        )
        self.progress.pack(pady=10)

        # Download info
        self.download_label = tk.Label(
            frame,
            text="",
            font=('Segoe UI', 9),
            fg='#666666',
            bg='#1a1a2e'
        )
        self.download_label.pack(pady=5)

        # Version
        version = tk.Label(
            frame,
            text=f"v{APP_VERSION} by {AUTHOR}",
            font=('Segoe UI', 9),
            fg='#444444',
            bg='#1a1a2e'
        )
        version.pack(side='bottom', pady=10)

        self.root.update()

    def update_status(self, text):
        """Update status text."""
        self.status_label.config(text=text)
        self.root.update()

    def update_progress(self, value, max_value=100):
        """Update progress bar."""
        self.progress['maximum'] = max_value
        self.progress['value'] = value
        self.root.update()

    def update_download_info(self, text):
        """Update download info text."""
        self.download_label.config(text=text)
        self.root.update()

    def close(self):
        """Close splash screen."""
        self.root.destroy()


def check_models_exist(models_dir: Path) -> list:
    """Check which models are missing or corrupted."""
    missing = []
    for model in ESSENTIAL_MODELS:
        if model['subdir']:
            path = models_dir / model['subdir'] / model['name']
        else:
            path = models_dir / model['name']

        # Check exists AND has reasonable size (at least 50% of expected)
        expected_bytes = model['size_mb'] * 1024 * 1024
        min_size = expected_bytes * 0.5

        if not path.exists():
            missing.append(model)
        elif path.stat().st_size < min_size:
            # File exists but too small - corrupted, delete and re-download
            logger.warning(f"Model {model['name']} is corrupted (too small), will re-download")
            try:
                path.unlink()
            except Exception as e:
                logger.error(f"Failed to delete corrupted model: {e}")
            missing.append(model)

    return missing


def download_models(models_dir: Path, missing_models: list, splash: SplashScreen):
    """Download missing models with progress updates."""
    import requests

    models_dir.mkdir(parents=True, exist_ok=True)

    total_size = sum(m['size_mb'] for m in missing_models)
    downloaded_size = 0

    for i, model in enumerate(missing_models):
        # Create subdir if needed
        if model['subdir']:
            target_dir = models_dir / model['subdir']
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / model['name']
        else:
            target_path = models_dir / model['name']

        # Use temp file to avoid corrupt partial downloads
        temp_path = target_path.with_suffix('.tmp')

        splash.update_status(f"Downloading {model['name']}...")
        splash.update_download_info(f"Model {i+1}/{len(missing_models)} - {model['size_mb']} MB")

        try:
            # Add timeout: 30s connect, 300s read (5 min for large files)
            response = requests.get(model['url'], stream=True, timeout=(30, 300))
            response.raise_for_status()

            file_size = int(response.headers.get('content-length', 0))
            chunk_size = 8192
            downloaded = 0

            # Download to temp file first
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    downloaded += len(chunk)

                    # Update progress
                    overall_progress = ((downloaded_size + (downloaded / 1024 / 1024)) / total_size * 100)
                    splash.update_progress(overall_progress)

            # Validate downloaded file size
            actual_size = temp_path.stat().st_size
            expected_min = model['size_mb'] * 1024 * 1024 * 0.9  # At least 90% of expected
            if actual_size < expected_min:
                raise Exception(f"Download incomplete: got {actual_size // 1024 // 1024}MB, expected ~{model['size_mb']}MB")

            # Success - rename temp to final
            if target_path.exists():
                target_path.unlink()
            temp_path.rename(target_path)

            downloaded_size += model['size_mb']
            logger.info(f"Downloaded {model['name']} ({actual_size // 1024 // 1024}MB)")

        except Exception as e:
            # Cleanup temp file on failure
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except:
                    pass
            logger.error(f"Failed to download {model['name']}: {e}")
            messagebox.showerror(
                "Download Error",
                f"Failed to download {model['name']}.\n\n"
                f"Error: {str(e)}\n\n"
                "Please check your internet connection and try again."
            )
            return False

    splash.update_progress(100)
    return True


def main():
    """Main launcher entry point."""
    try:
        # Log startup info for debugging
        logger.info(f"=== {APP_NAME} v{APP_VERSION} Starting ===")
        logger.info(f"Frozen: {is_frozen()}")
        if is_frozen():
            logger.info(f"_MEIPASS: {sys._MEIPASS}")
        logger.info(f"Executable: {sys.executable}")
        logger.info(f"Working dir: {os.getcwd()}")

        # Create splash screen
        splash = SplashScreen()
        splash.update_status("Checking models...")

        # Get models directory (AppData for online download)
        models_dir = get_models_dir()
        logger.info(f"Models directory: {models_dir}")

        # For frozen exe, copy bundled detection models to AppData
        # (online versions have incompatible architecture)
        if is_frozen():
            bundled_dir = get_bundled_models_dir()
            detection_src = bundled_dir / 'detection'
            detection_dst = models_dir / 'detection'

            if detection_src.exists():
                detection_dst.mkdir(parents=True, exist_ok=True)
                import shutil
                for model_file in detection_src.glob('*.onnx'):
                    dst_file = detection_dst / model_file.name
                    if not dst_file.exists():
                        logger.info(f"Copying bundled model: {model_file.name}")
                        shutil.copy2(model_file, dst_file)

        # Check for missing models and download if needed
        missing = check_models_exist(models_dir)

        if missing:
            total_mb = sum(m['size_mb'] for m in missing)
            splash.update_status(f"Need to download {len(missing)} models ({total_mb} MB)")
            splash.update_download_info("This only happens once...")
            splash.root.update()

            # Small delay so user sees the message (proper wait)
            import time
            time.sleep(1)

            # Download models
            success = download_models(models_dir, missing, splash)
            if not success:
                splash.close()
                return
        else:
            splash.update_status("Models found - ready!")
            logger.info("All models already downloaded")

        splash.update_status("Loading application...")
        splash.update_progress(100)

        # Set models path in environment for the app to find
        os.environ['SEEP_MODELS_DIR'] = str(models_dir)

        # Log GPU/DirectML availability for diagnostics
        try:
            import onnxruntime as ort
            available_providers = ort.get_available_providers()
            logger.info(f"ONNX Runtime providers available: {available_providers}")
            if 'DmlExecutionProvider' in available_providers:
                logger.info("✓ DirectML (GPU) is available")
            else:
                logger.warning("✗ DirectML NOT available - will use CPU (slow!)")
                logger.warning("Fix: Update GPU drivers or install DirectX 12")
        except Exception as e:
            logger.warning(f"Could not check ONNX providers: {e}")

        # Close splash
        splash.close()

        # Import and run the main app
        # For frozen exe, use sys._MEIPASS to find bundled files
        if is_frozen():
            base_path = Path(sys._MEIPASS)
        else:
            base_path = Path(__file__).parent

        src_path = base_path / 'src'
        if src_path.exists() and str(base_path) not in sys.path:
            sys.path.insert(0, str(base_path))

        logger.info(f"Base path: {base_path}")
        logger.info(f"Src path exists: {src_path.exists()}")

        from src.ui.main_window_improved import run_improved_app
        run_improved_app()

    except Exception as e:
        logger.exception("Fatal error in launcher")
        messagebox.showerror(
            "Error",
            f"Failed to start {APP_NAME}.\n\n"
            f"Error: {str(e)}\n\n"
            "Please report this issue."
        )
        sys.exit(1)


if __name__ == '__main__':
    main()
