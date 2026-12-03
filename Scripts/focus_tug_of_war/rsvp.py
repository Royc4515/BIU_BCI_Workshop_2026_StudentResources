"""RSVP silent-counting task shown at the fixed centre of the screen.

Why a task at all: the model rewards *task engagement*. Without a task, players
frown or clench their jaw to "try harder", and AF7/AF8 pick that up as Beta (EMG).
The task keeps the eyes fixed (no saccades) and has no motor response during the
round. The player reports the count only after the round, which also verifies
that they were really attending.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .config import RSVPConfig


@dataclass(frozen=True)
class Stimulus:
    index: int
    onset_s: float
    digit: int
    is_target: bool


class RSVPTask:
    """Pre-generated digit stream. Query by elapsed round time."""

    def __init__(self, cfg: RSVPConfig, duration_s: float, seed: int | None = None) -> None:
        self.cfg = cfg
        rng = random.Random(seed)
        n = max(1, int(duration_s / cfg.soa_s) + 1)
        others = [d for d in range(10) if d != cfg.target_digit]
        stims: list[Stimulus] = []
        prev_target = True  # never start with a target
        for i in range(n):
            is_t = (not prev_target) and rng.random() < cfg.target_prob
            if is_t:
                digit = cfg.target_digit
            else:
                prev_digit = stims[-1].digit if stims else None
                digit = rng.choice([d for d in others if d != prev_digit])
            stims.append(Stimulus(i, i * cfg.soa_s, digit, is_t))
            prev_target = is_t
        self.stimuli = stims

    def current(self, t: float) -> Stimulus | None:
        """Stimulus visible at time t, or None during the blank gap."""
        if t < 0:
            return None
        i = int(t / self.cfg.soa_s)
        if i >= len(self.stimuli):
            return None
        s = self.stimuli[i]
        return s if (t - s.onset_s) < self.cfg.on_s else None

    def index_at(self, t: float) -> int:
        return int(max(0.0, t) / self.cfg.soa_s)

    def targets_shown(self, t: float) -> int:
        """Number of targets whose onset happened before time t."""
        return sum(1 for s in self.stimuli if s.is_target and s.onset_s < t)

    def score_report(self, reported: int, t_end: float) -> tuple[int, bool]:
        """Return (actual_count, verified) for a reported count at round end."""
        actual = self.targets_shown(t_end)
        return actual, abs(reported - actual) <= self.cfg.max_report_error
