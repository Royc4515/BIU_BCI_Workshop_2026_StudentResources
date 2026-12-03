"""Launcher for MindPilot - BCI control hub (GUI by default, --headless for terminal).

Run from Thonny (F5) or: python mind_pilot.py --help
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mind_pilot.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
