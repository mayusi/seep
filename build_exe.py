"""
Seep By Naxte - Build Script

Automates the process of building the standalone .exe

Usage:
    python build_exe.py

Output:
    dist/Seep By Naxte.exe
"""
import os
import sys
import shutil
import subprocess
from pathlib import Path


def main():
    project_root = Path(__file__).parent
    dist_dir = project_root / 'dist'
    build_dir = project_root / 'build'

    print("=" * 60)
    print("  Seep By Naxte - Build Script")
    print("=" * 60)
    print()

    # Step 1: Check for PyInstaller
    print("[1/5] Checking PyInstaller...")
    try:
        import PyInstaller
        print(f"      PyInstaller version: {PyInstaller.__version__}")
    except ImportError:
        print("      PyInstaller not found. Installing...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pyinstaller'])

    # Step 2: Clean previous builds
    print("[2/5] Cleaning previous builds...")
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
        print("      Removed dist/")
    if build_dir.exists():
        shutil.rmtree(build_dir)
        print("      Removed build/")

    # Step 3: Install build dependencies
    print("[3/5] Installing build dependencies...")
    requirements_file = project_root / 'requirements-build.txt'
    if requirements_file.exists():
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r',
            str(requirements_file), '--quiet'
        ])
        print("      Dependencies installed.")
    else:
        print("      WARNING: requirements-build.txt not found!")

    # Step 4: Build the exe
    print("[4/5] Building executable...")
    print("      This may take a few minutes...")
    print()

    spec_file = project_root / 'build.spec'
    result = subprocess.run([
        sys.executable, '-m', 'PyInstaller',
        str(spec_file),
        '--clean',
        '--noconfirm',
    ], cwd=str(project_root))

    if result.returncode != 0:
        print()
        print("ERROR: Build failed!")
        print("Check the output above for errors.")
        sys.exit(1)

    # Step 5: Verify output
    print()
    print("[5/5] Verifying build...")
    app_folder = dist_dir / 'Seep By Naxte'
    exe_path = app_folder / 'Seep By Naxte.exe'
    if exe_path.exists():
        # Calculate total folder size
        total_size = sum(f.stat().st_size for f in app_folder.rglob('*') if f.is_file())
        size_mb = total_size / (1024 * 1024)
        print(f"      SUCCESS! Built: {app_folder}")
        print(f"      Total size: {size_mb:.1f} MB")
        print()
        print("=" * 60)
        print("  Build complete!")
        print(f"  Output folder: {app_folder}")
        print(f"  Run: {exe_path}")
        print()
        print("  To distribute: zip the entire 'Seep By Naxte' folder")
        print("=" * 60)
    else:
        print("      ERROR: Exe not found!")
        sys.exit(1)


if __name__ == '__main__':
    main()
