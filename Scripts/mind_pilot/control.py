"""Feature -> control value (0-1) with calibration, smoothing and hysteresis.

The same pipeline is used for every decoder::

    feature ──normalise(calibration)──► 0..1 ──EMA smoothing──► value
                                                     └─hysteresis─► <NAME>_ON / <NAME>_OFF events
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


class CalibrationError(RuntimeError):
    """Raised when rest and active recordings are indistinguishable."""


@dataclass
class Calibration:
    low: float  # feature value meaning "0" (rest)
    high: float  # feature value meaning "1" (active)
    separability: float = 0.0  # Cohen's d between rest and active - quality score
    decoder: str = ""

    def normalize(self, feature: float) -> float:
        span = self.high - self.low
        if span == 0:
            return 0.0
        return float(np.clip((feature - self.low) / span, 0.0, 1.0))

    @property
    def quality(self) -> str:
        d = abs(self.separability)
        if d >= 2.0:
            return "excellent"
        if d >= 1.0:
            return "good"
        if d >= 0.5:
            return "weak"
        return "poor"

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def cohens_d(rest: np.ndarray, active: np.ndarray) -> float:
    pooled = np.sqrt((np.var(rest) + np.var(active)) / 2.0)
    return float((np.mean(active) - np.mean(rest)) / pooled) if pooled > 0 else 0.0


class CalibrationRecorder:
    """Collects decoder features during a 'rest' and an 'active' phase."""

    PHASES = ("rest", "active")

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {p: [] for p in self.PHASES}
        self.phase: str | None = None

    def begin(self, phase: str) -> None:
        if phase not in self.PHASES:
            raise ValueError(f"phase must be one of {self.PHASES}")
        self.samples[phase] = []
        self.phase = phase

    def end(self) -> None:
        self.phase = None

    def add(self, feature: float | None) -> None:
        if self.phase is not None and feature is not None and np.isfinite(feature):
            self.samples[self.phase].append(float(feature))

    def build(self, decoder) -> Calibration:  # decoder: decoders.Decoder
        rest = np.asarray(self.samples["rest"])
        active = np.asarray(self.samples["active"])
        if rest.size < 3 or active.size < 3:
            raise CalibrationError("Not enough data - record both phases for a few seconds each.")
        low, high = decoder.calibration_range(rest, active)
        d = cohens_d(rest, active)
        if abs(high - low) < 1e-9 or abs(d) < 0.2:
            raise CalibrationError(
                f"Rest and active look the same (Cohen's d = {d:.2f}). Check electrode contact / "
                "the selected channels, and exaggerate the action.")
        return Calibration(low=low, high=high, separability=d, decoder=getattr(decoder, "key", ""))


@dataclass
class MapperConfig:
    smoothing_s: float = 0.3  # EMA time-constant; 0 = no smoothing
    invert: bool = False
    on_threshold: float = 0.65
    off_threshold: float = 0.45
    auto_range_s: float = 30.0  # window for percentile auto-range when uncalibrated


@dataclass
class ControlState:
    value: float = 0.0  # smoothed 0..1
    feature: float | None = None  # last raw decoder feature
    active: bool = False
    events: list[str] = field(default_factory=list)


class ControlMapper:
    """Normalise + smooth + threshold a decoder feature into a control signal."""

    def __init__(self, cfg: MapperConfig | None = None, active_name: str = "ACTIVE",
                 default_range: tuple[float, float] | None = None) -> None:
        self.cfg = cfg or MapperConfig()
        self.active_name = active_name
        self.default_range = default_range  # used before calibration (e.g. 60-100 BPM)
        self.calibration: Calibration | None = None
        self.state = ControlState()
        self._history: deque[tuple[float, float]] = deque()
        self._last_t: float | None = None

    def reset(self) -> None:
        self.state = ControlState()
        self._history.clear()
        self._last_t = None

    # -- normalisation -------------------------------------------------------
    def _auto_range(self, feature: float, t: float) -> float:
        """Uncalibrated fallback over the last ``auto_range_s`` seconds.

        low  = 10th percentile (the user is at rest most of the time)
        high = max(99th percentile, median + 6 robust SDs)
        The noise floor term stops pure noise from being stretched to 0..1
        (which would make the threshold flicker before the user did anything).
        """
        self._history.append((t, feature))
        while self._history and t - self._history[0][0] > self.cfg.auto_range_s:
            self._history.popleft()
        if t - self._history[0][0] < 2.0:  # need ~2 s of baseline first
            return 0.0
        vals = np.fromiter((v for _, v in self._history), float)
        med = float(np.median(vals))
        noise = 1.4826 * float(np.median(np.abs(vals - med)))
        lo = float(np.percentile(vals, 10))
        hi = max(float(np.percentile(vals, 99)), med + 6.0 * noise)
        return float(np.clip((feature - lo) / (hi - lo), 0, 1)) if hi > lo else 0.0

    def normalize(self, feature: float, t: float) -> float:
        if self.calibration is not None:
            x = self.calibration.normalize(feature)
        elif self.default_range is not None:
            lo, hi = self.default_range
            x = float(np.clip((feature - lo) / (hi - lo), 0, 1))
        else:
            x = self._auto_range(feature, t)
        return 1.0 - x if self.cfg.invert else x

    # -- main update ---------------------------------------------------------
    def update(self, feature: float | None, t: float) -> ControlState:
        """Feed one feature sample observed at time ``t`` (seconds)."""
        st = self.state
        st.events = []
        if feature is None or not np.isfinite(feature):
            return st
        x = self.normalize(feature, t)
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if self.cfg.smoothing_s > 0 and dt > 0:
            alpha = 1.0 - np.exp(-dt / self.cfg.smoothing_s)
            st.value = float(st.value + alpha * (x - st.value))
        else:
            st.value = x
        st.feature = float(feature)
        if not st.active and st.value >= self.cfg.on_threshold:
            st.active = True
            st.events.append(f"{self.active_name}_ON")
        elif st.active and st.value <= self.cfg.off_threshold:
            st.active = False
            st.events.append(f"{self.active_name}_OFF")
        return st
