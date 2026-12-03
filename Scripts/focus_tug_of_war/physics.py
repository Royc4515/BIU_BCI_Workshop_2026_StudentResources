"""Pure rope dynamics (no pygame), so it can be unit-tested.

The rope integrates the difference between the player's focus and the opponent's
pull. That integration is itself a low-pass filter, so the model upstream only
needs a light EMA (tau 2-3 s) and the game still feels smooth.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .config import PhysicsConfig


@dataclass
class RopeState:
    position: float = 0.0  # [-1, 1], +1 = player wins
    velocity: float = 0.0
    frozen: bool = False  # True while the signal is lost / artifact
    penalised: bool = False  # True while artifact rate exceeds the threshold


class RopePhysics:
    """Integrates focus vs. opponent into a rope position.

    Args:
        cfg: physics constants.
        clamp_edges: if True (training mode), the rope stops at the edges instead of
            ending the round, so a session always lasts its full duration.
    """

    def __init__(self, cfg: PhysicsConfig, clamp_edges: bool = False) -> None:
        self.cfg = cfg
        self.clamp_edges = clamp_edges
        self.state = RopeState()
        self._artifact_hist: deque[tuple[float, bool]] = deque()
        self._t = 0.0

    def reset(self) -> None:
        self.state = RopeState()
        self._artifact_hist.clear()
        self._t = 0.0

    def artifact_fraction(self) -> float:
        """Fraction of the recent window spent with signal lost (time-weighted)."""
        if not self._artifact_hist:
            return 0.0
        bad = sum(dt for dt, flag in self._artifact_hist if flag)
        total = sum(dt for dt, _ in self._artifact_hist)
        return bad / total if total > 0 else 0.0

    def _push_artifact(self, dt: float, flag: bool) -> None:
        self._artifact_hist.append((dt, flag))
        total = sum(d for d, _ in self._artifact_hist)
        while self._artifact_hist and total - self._artifact_hist[0][0] >= self.cfg.artifact_window_s:
            total -= self._artifact_hist.popleft()[0]

    def step(self, dt: float, focus: float | None, opponent: float, signal_ok: bool) -> RopeState:
        """Advance the simulation by `dt` seconds.

        Args:
            dt: elapsed seconds (clamped to 0.1 to survive window drags / hiccups).
            focus: player focus in [0, 1], or None when unknown.
            opponent: opponent pull in [0, 1].
            signal_ok: False when the source reports an artifact or the stream is stale.
        """
        dt = max(0.0, min(dt, 0.1))
        if dt == 0.0:
            return self.state
        self._t += dt
        lost = (not signal_ok) or focus is None
        self._push_artifact(dt, lost)
        s = self.state
        s.frozen = lost
        s.penalised = self.artifact_fraction() > self.cfg.artifact_penalty_threshold

        if lost:
            # Freeze: no reward for clenching the jaw. Bleed velocity quickly.
            target_v = -self.cfg.artifact_penalty_speed if s.penalised else 0.0
        else:
            f = min(1.0, max(0.0, float(focus)))
            target_v = self.cfg.gain * (f - opponent)
            if s.penalised:
                target_v -= self.cfg.artifact_penalty_speed

        alpha = min(1.0, dt * self.cfg.inertia_hz)
        s.velocity += (target_v - s.velocity) * alpha
        s.position += s.velocity * dt

        if s.position >= 1.0 or s.position <= -1.0:
            s.position = max(-1.0, min(1.0, s.position))
            if self.clamp_edges:
                s.velocity = 0.0
        return s

    @property
    def winner(self) -> int:
        """+1 player won, -1 opponent won, 0 undecided (only meaningful when not clamped)."""
        if self.clamp_edges:
            return 0
        if self.state.position >= 1.0:
            return 1
        if self.state.position <= -1.0:
            return -1
        return 0
