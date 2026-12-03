"""Launcher for Focus Tug-of-War (neurofeedback game that rewards sustained focus).

Examples:
    python focus_tug_of_war.py                       # auto: FocusLevel -> NeurofeedbackFeatures -> keyboard
    python focus_tug_of_war.py --source keyboard     # no hardware: hold SPACE to focus
    python focus_tug_of_war.py --source focus --format z --view pov --mode training
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from focus_tug_of_war.focus_source import SOURCE_KINDS

    p = argparse.ArgumentParser(description="Focus Tug-of-War: pull the rope with sustained attention.")
    p.add_argument("--source", choices=SOURCE_KINDS, default="auto",
                   help="Where focus comes from (default: auto).")
    p.add_argument("--format", choices=("p", "z"), default="p",
                   help="FocusLevel channel 0 format: 'p' = already 0-1, 'z' = z-score vs REST (sigmoid-mapped).")
    p.add_argument("--mode", choices=("game", "training"), default="game")
    p.add_argument("--view", choices=("side", "pov"), default="side")
    p.add_argument("--difficulty", type=int, choices=(1, 2, 3, 4), default=2,
                   help="1=Easy 2=Medium 3=Hard 4=Personal (opponent pulls at your goal level).")
    p.add_argument("--goal-level", type=float, default=None, help="Override the saved goal level (0-1).")
    p.add_argument("--goal-hold", type=float, default=None, help="Override the saved goal hold duration (s).")
    p.add_argument("--session", type=float, default=120.0, help="Training session length (s).")
    p.add_argument("--round", type=float, default=90.0, help="Max game round length (s).")
    p.add_argument("--no-task", action="store_true", help="Disable the centre counting task (not recommended).")
    p.add_argument("--no-markers", action="store_true", help="Do not publish the FocusGameMarkers LSL stream.")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--size", default="1280x720", help="Window size WxH (default 1280x720).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    from focus_tug_of_war.app import FocusTugApp
    from focus_tug_of_war.config import AppConfig, GameMode, ViewMode

    w, h = (int(v) for v in args.size.lower().split("x"))
    cfg = AppConfig(mode=GameMode(args.mode), view=ViewMode(args.view), difficulty_index=args.difficulty - 1,
                    width=w, height=h, fullscreen=args.fullscreen, send_markers=not args.no_markers)
    cfg.goal.session_s = args.session
    cfg.goal.game_round_s = args.round
    cfg.rsvp.enabled = not args.no_task
    app = FocusTugApp(cfg, source_kind=args.source, value_format=args.format)
    if args.goal_level is not None:
        app.progress.level = max(0.0, min(1.0, args.goal_level))
    if args.goal_hold is not None:
        app.progress.hold_s = max(5.0, args.goal_hold)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
