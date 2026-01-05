# -*- mode: python ; coding: utf-8 -*-
"""
Seep By Naxte - PyInstaller Spec File

Build with:
    pyinstaller build.spec --clean

Output:
    dist/Seep By Naxte.exe
"""

import sys
from pathlib import Path

block_cipher = None

# Get the project root
PROJECT_ROOT = Path(SPECPATH)

# Collect all source files
src_files = []
for pattern in ['src/**/*.py', 'config/**/*.py']:
    src_files.extend(PROJECT_ROOT.glob(pattern))

a = Analysis(
    ['launcher.py'],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=[
        # Include source code
        ('src', 'src'),
        ('config', 'config'),
        # Bundle detection models (online versions have incompatible architecture)
        ('models/detection', 'bundled_models/detection'),
        # Include assets (contains app icon)
        ('assets', 'assets') if (PROJECT_ROOT / 'assets').exists() else (None, None),
    ],
    hiddenimports=[
        # ONNX Runtime
        'onnxruntime',
        'onnxruntime.capi',
        'onnxruntime.capi._pybind_state',
        'onnxruntime.capi.onnxruntime_pybind11_state',

        # NumPy
        'numpy',
        'numpy.core._methods',
        'numpy.lib.format',

        # OpenCV
        'cv2',

        # MediaPipe
        'mediapipe',
        'mediapipe.python',
        'mediapipe.python.solutions',

        # CustomTkinter
        'customtkinter',
        'tkinter',
        'tkinter.ttk',
        'tkinterdnd2',

        # PIL
        'PIL',
        'PIL.Image',

        # Scikit-image
        'skimage',
        'skimage.transform',
        'skimage.io',

        # Requests for model download
        'requests',
        'urllib3',
        'certifi',
        'charset_normalizer',
        'idna',

        # Virtual camera
        'pyvirtualcam',

        # Other
        'psutil',
        'tqdm',
        'typing_extensions',
        'dataclasses',
        'logging',
        'threading',
        'queue',
        'pathlib',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude training dependencies to reduce size
        'torch',
        'torchvision',
        'tensorflow',
        'keras',
        'matplotlib',
        'jupyter',
        'notebook',
        'IPython',
        'pytest',
        'sphinx',

        # Exclude unused backends
        'PyQt5',
        'PyQt6',
        'PySide2',
        'PySide6',
        'wx',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Filter out None entries from datas
a.datas = [(d, s, t) for d, s, t in a.datas if d is not None]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# Use onedir mode (folder) - more reliable for large model files
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Seep By Naxte',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # No console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='assets/app.ico',
)

# Collect everything into a folder
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Seep By Naxte',
)
