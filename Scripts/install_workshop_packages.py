"""Run this script inside Thonny (F5) to install all BCI Workshop 2026 packages
into Thonny's active Python interpreter and verify every import.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

PACKAGES = [
    "setuptools>=68,<81",
    "pyserial",
    "numpy",
    "scipy",
    "PyQt6",
    "sounddevice",
    "matplotlib",
    "pylsl",
    "mne",
    "brainflow",
]

VERIFY_MODULES = [
    "tkinter",
    "serial",
    "numpy",
    "scipy",
    "PyQt6",
    "sounddevice",
    "matplotlib",
    "pylsl",
    "mne",
    "brainflow",
]


def main() -> int:
    v = sys.version_info
    print(f"Active Python: {sys.executable}")
    print(f"Version: {v.major}.{v.minor}.{v.micro}")

    if v.major != 3 or not (10 <= v.minor < 13):
        print(
            "\nWARNING: pylsl and brainflow require Python 3.10–3.12.\n"
            "In Thonny, switch interpreter via: Tools -> Options -> Interpreter\n"
            "and select C:\\BCI_Workshop_2026\\.venv\\Scripts\\python.exe (Windows)\n"
            "or ~/BCI_Workshop_2026/.venv/bin/python (Mac)."
        )
        return 1

    print("\nInstalling workshop packages (this may take 2–4 minutes)...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *PACKAGES]
    subprocess.check_call(cmd)

    print("\nVerifying imports:")
    failed = []
    for mod in VERIFY_MODULES:
        try:
            importlib.import_module(mod)
            print(f"  [OK] {mod}")
        except Exception as exc:
            print(f"  [FAIL] {mod}: {exc}")
            failed.append(mod)

    if failed:
        print(f"\nSome modules failed to import: {', '.join(failed)}")
        return 1

    print("\nAll BCI Workshop 2026 packages are ready in Thonny!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
