"""Computer opponent: a pull level in [0, 1] that varies slowly over time."""

from __future__ import annotations

import math
import random

from .config import Difficulty


class ComputerOpponent:
    """Pulls with `base` plus slow waves and occasional short surges.

    In training mode use `ConstantOpponent` instead: the opponent *is* the target
    level, so pulling the rope toward you means "I'm above my goal".
    """

    def __init__(self, difficulty: Difficulty, base_override: float | None = None, seed: int | None = None) -> None:
        self.difficulty = difficulty
        self.base = base_override if base_override is not None else difficulty.base
        self._rng = random.Random(seed)
        self._phase = self._rng.uniform(0, 2 * math.pi)
        self._surge_t = -1.0
        self._surge_len = 0.0
        self._next_surge = self._rng.uniform(8.0, 15.0)

    def level(self, t: float) -> float:
        d = self.difficulty
        wave = d.wave_amp * math.sin(2 * math.pi * t / 11.0 + self._phase)
        if t >= self._next_surge and self._surge_t < 0:
            self._surge_t = t
            self._surge_len = self._rng.uniform(2.0, 4.0)
        surge = 0.0
        if self._surge_t >= 0:
            u = (t - self._surge_t) / self._surge_len
            if u >= 1.0:
                self._surge_t = -1.0
                self._next_surge = t + self._rng.uniform(10.0, 20.0)
            else:
                surge = d.surge_amp * math.sin(math.pi * u)  # smooth bump
        return min(0.95, max(0.05, self.base + wave + surge))

    @property
    def is_surging(self) -> bool:
        return self._surge_t >= 0


class ConstantOpponent:
    """Training-mode opponent: always pulls exactly at the target level."""

    def __init__(self, level: float) -> None:
        self.base = level
        self.is_surging = False

    def level(self, t: float) -> float:  # noqa: ARG002 - same interface as ComputerOpponent
        return self.base
