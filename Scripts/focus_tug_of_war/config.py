"""Static configuration for Focus Tug-of-War.

All tunable numbers live here so the game logic stays free of magic constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GameMode(str, Enum):
    """Top-level play modes."""

    GAME = "game"  # vs. the computer, first to drag the ribbon over their line wins
    TRAINING = "training"  # hold focus above a target level for a target duration


class ViewMode(str, Enum):
    """Rendering perspective."""

    SIDE = "side"  # classic side view, left vs. right
    POV = "pov"  # first-person: you hold the rope, the opponent is in front of you


@dataclass(frozen=True)
class Difficulty:
    """Computer opponent profile. `base` is the focus level (0-1) it pulls with."""

    name: str
    base: float
    wave_amp: float  # slow "effort waves" amplitude
    surge_amp: float  # occasional short surges


DIFFICULTIES: tuple[Difficulty, ...] = (
    Difficulty("Easy", base=0.40, wave_amp=0.03, surge_amp=0.05),
    Difficulty("Medium", base=0.50, wave_amp=0.04, surge_amp=0.08),
    Difficulty("Hard", base=0.60, wave_amp=0.05, surge_amp=0.10),
    # "Personal" uses the player's current training target as the base level.
    Difficulty("Personal", base=-1.0, wave_amp=0.04, surge_amp=0.08),
)


@dataclass
class PhysicsConfig:
    """Rope dynamics. Position is in [-1, 1]; +1 means the player wins."""

    gain: float = 0.33  # position units per second per unit of (focus - opponent)
    inertia_hz: float = 3.0  # how fast velocity follows its target (higher = snappier)
    # Artifact policy (from the model design: freeze on artifact, small penalty if frequent)
    artifact_window_s: float = 10.0
    artifact_penalty_threshold: float = 0.30  # fraction of window flagged as artifact
    artifact_penalty_speed: float = 0.02  # drift toward the opponent while penalised
    stale_timeout_s: float = 1.5  # no sample for this long => treated as signal lost


@dataclass
class RSVPConfig:
    """Centre-of-screen silent-counting task (the 'focus' task during play)."""

    enabled: bool = True
    target_digit: int = 7
    soa_s: float = 0.9  # stimulus onset asynchrony
    on_s: float = 0.55  # digit visible time, the rest is blank
    target_prob: float = 0.15
    max_report_error: int = 1  # |reported - actual| above this marks the round as "task not verified"


@dataclass
class GoalConfig:
    """The end goal: sustain focus >= level for hold_s seconds (continuous)."""

    level: float = 0.55
    hold_s: float = 20.0
    session_s: float = 120.0  # training session length
    game_round_s: float = 90.0  # max game round length
    # Adaptive progression for training (applied after each training session)
    adapt: bool = True
    level_step: float = 0.03
    hold_step_s: float = 5.0
    level_min: float = 0.35
    level_max: float = 0.85
    hold_max_s: float = 90.0


@dataclass
class AppConfig:
    """Everything the app needs to start."""

    mode: GameMode = GameMode.GAME
    view: ViewMode = ViewMode.SIDE
    difficulty_index: int = 1
    width: int = 1280
    height: int = 720
    fullscreen: bool = False
    fps: int = 60
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    rsvp: RSVPConfig = field(default_factory=RSVPConfig)
    goal: GoalConfig = field(default_factory=GoalConfig)
    send_markers: bool = True
