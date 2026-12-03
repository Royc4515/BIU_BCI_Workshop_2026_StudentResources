"""One round of play: physics + opponent + RSVP + goal tracking + logging.

Pure Python (no pygame) so the rules can be unit-tested.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import AppConfig, GameMode, GoalConfig
from .focus_source import FocusSample
from .opponent import ComputerOpponent, ConstantOpponent
from .physics import RopePhysics
from .rsvp import RSVPTask

DATA_DIR = Path.home() / "FocusTugOfWar"


@dataclass
class GoalTracker:
    """Tracks the end goal: focus >= level, continuously, for hold_s seconds."""

    level: float
    hold_s: float
    streak_s: float = 0.0
    best_streak_s: float = 0.0
    above_s: float = 0.0
    valid_s: float = 0.0
    lost_s: float = 0.0
    reached_at_s: float | None = None

    def update(self, dt: float, t: float, focus: float | None, signal_ok: bool) -> None:
        if not signal_ok or focus is None:
            # Signal lost neither breaks nor extends the streak: we cannot tell.
            self.lost_s += dt
            return
        self.valid_s += dt
        if focus >= self.level:
            self.above_s += dt
            self.streak_s += dt
            self.best_streak_s = max(self.best_streak_s, self.streak_s)
            if self.reached_at_s is None and self.streak_s >= self.hold_s:
                self.reached_at_s = t
        else:
            self.streak_s = 0.0

    @property
    def reached(self) -> bool:
        return self.reached_at_s is not None

    @property
    def above_fraction(self) -> float:
        return self.above_s / self.valid_s if self.valid_s > 0 else 0.0


@dataclass
class RoundResult:
    mode: str
    view: str
    opponent: str
    started_at: str
    duration_s: float
    winner: int  # +1 player, -1 computer, 0 none / training
    final_position: float
    goal_level: float
    goal_hold_s: float
    goal_reached: bool
    goal_reached_at_s: float | None
    best_streak_s: float
    above_fraction: float
    lost_fraction: float
    mean_focus: float
    rsvp_actual: int | None = None
    rsvp_reported: int | None = None
    task_verified: bool | None = None
    log_path: str | None = None


class RoundSession:
    """Owns everything that happens between "GO" and the end of a round."""

    def __init__(self, cfg: AppConfig, opponent_label: str, opponent: ComputerOpponent | ConstantOpponent,
                 goal: GoalConfig, seed: int | None = None) -> None:
        self.cfg = cfg
        self.mode = cfg.mode
        self.opponent = opponent
        self.opponent_label = opponent_label
        self.duration_s = goal.session_s if cfg.mode == GameMode.TRAINING else goal.game_round_s
        self.physics = RopePhysics(cfg.physics, clamp_edges=(cfg.mode == GameMode.TRAINING))
        self.goal = GoalTracker(level=goal.level, hold_s=goal.hold_s)
        self.rsvp = RSVPTask(cfg.rsvp, self.duration_s, seed=seed) if cfg.rsvp.enabled else None
        self.t = 0.0
        self.focus: float | None = None
        self.opp_level = opponent.level(0.0)
        self.signal_ok = False
        self.started_at = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.rows: list[tuple[float, float, int, float, float, float]] = []
        self._focus_sum = 0.0
        self.finished = False

    def update(self, dt: float, sample: FocusSample | None, now: float) -> None:
        if self.finished:
            return
        dt = max(0.0, min(dt, 0.1))
        self.t += dt
        stale = sample is None or (now - sample.t) > self.cfg.physics.stale_timeout_s
        self.signal_ok = (not stale) and sample is not None and (not sample.artifact) and sample.value is not None
        self.focus = None if sample is None else sample.value
        self.opp_level = self.opponent.level(self.t)

        self.physics.step(dt, self.focus, self.opp_level, self.signal_ok)
        self.goal.update(dt, self.t, self.focus, self.signal_ok)
        if self.signal_ok and self.focus is not None:
            self._focus_sum += self.focus * dt
        self.rows.append((
            round(self.t, 3),
            -1.0 if self.focus is None else round(self.focus, 4),
            0 if self.signal_ok else 1,
            round(self.opp_level, 4),
            round(self.physics.state.position, 4),
            round(self.goal.streak_s, 2),
        ))
        if self.t >= self.duration_s or self.physics.winner != 0:
            self.finished = True

    @property
    def time_left(self) -> float:
        return max(0.0, self.duration_s - self.t)

    def result(self, reported: int | None = None) -> RoundResult:
        actual, verified = (None, None)
        if self.rsvp is not None and reported is not None:
            actual, verified = self.rsvp.score_report(reported, self.t)
        elif self.rsvp is not None:
            actual = self.rsvp.targets_shown(self.t)
        total = self.goal.valid_s + self.goal.lost_s
        mean_focus = self._focus_sum / self.goal.valid_s if self.goal.valid_s > 0 else 0.0
        return RoundResult(
            mode=self.mode.value,
            view=self.cfg.view.value,
            opponent=self.opponent_label,
            started_at=self.started_at,
            duration_s=round(self.t, 2),
            winner=self.physics.winner,
            final_position=round(self.physics.state.position, 3),
            goal_level=self.goal.level,
            goal_hold_s=self.goal.hold_s,
            goal_reached=self.goal.reached,
            goal_reached_at_s=None if self.goal.reached_at_s is None else round(self.goal.reached_at_s, 2),
            best_streak_s=round(self.goal.best_streak_s, 2),
            above_fraction=round(self.goal.above_fraction, 3),
            lost_fraction=round(self.goal.lost_s / total, 3) if total > 0 else 0.0,
            mean_focus=round(mean_focus, 3),
            rsvp_actual=actual,
            rsvp_reported=reported,
            task_verified=verified,
        )

    def save_log(self, data_dir: Path | None = None) -> Path:
        """Write the per-frame trace to CSV for offline analysis."""
        out = (data_dir or DATA_DIR) / "logs"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.started_at}_{self.mode.value}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "focus", "signal_lost", "opponent", "rope_position", "streak_s"])
            w.writerows(self.rows)
        return path


# ------------------------------------------------------------------ progress


@dataclass
class Progress:
    """Persistent training state: current goal and history of rounds."""

    level: float
    hold_s: float
    fail_streak: int = 0
    history: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, goal: GoalConfig, data_dir: Path | None = None) -> "Progress":
        path = (data_dir or DATA_DIR) / "progress.json"
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return cls(level=float(d["level"]), hold_s=float(d["hold_s"]),
                       fail_streak=int(d.get("fail_streak", 0)), history=list(d.get("history", [])))
        except (OSError, ValueError, KeyError):
            return cls(level=goal.level, hold_s=goal.hold_s)

    def save(self, data_dir: Path | None = None) -> None:
        data_dir = data_dir or DATA_DIR
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "progress.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def record(self, res: RoundResult, goal: GoalConfig) -> str:
        """Append a result and, for training rounds, adapt the hold duration.

        Returns a short message describing what changed.
        """
        self.history.append(asdict(res))
        if res.mode != GameMode.TRAINING.value or not goal.adapt:
            return ""
        if res.task_verified is False:
            return "Count was off - focus not verified, goal unchanged."
        if res.lost_fraction > 0.3:
            return "Too much signal loss - goal unchanged. Check electrodes."
        if res.goal_reached:
            self.fail_streak = 0
            if self.hold_s < goal.hold_max_s:
                self.hold_s = min(goal.hold_max_s, self.hold_s + goal.hold_step_s)
                return f"Goal reached! Next goal: hold {self.hold_s:.0f}s."
            return "Goal reached at maximum duration. Consider raising the level."
        self.fail_streak += 1
        if self.fail_streak >= 2 and self.hold_s > 10.0:
            self.hold_s = max(10.0, self.hold_s - goal.hold_step_s)
            self.fail_streak = 0
            return f"Easing the goal: hold {self.hold_s:.0f}s."
        return "Not yet - same goal next time."
