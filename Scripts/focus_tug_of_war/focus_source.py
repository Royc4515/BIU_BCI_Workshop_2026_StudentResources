"""Where the focus value comes from.

The game does NOT compute focus itself. It consumes a value produced elsewhere:

1. ``FocusLevel`` LSL stream  - the contract for the concentration model (see README).
2. ``NeurofeedbackFeatures``  - the existing Neurofeedback Studio (uses ``neurofeedback_norm``).
3. Keyboard simulator          - hold SPACE to "focus" (development without hardware).
4. Synthetic                   - scripted signal for demos and screenshots.

Every source returns ``FocusSample`` objects with the same meaning, so the game
does not care which one is plugged in.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any

FOCUS_STREAM_NAME = "FocusLevel"
NEURO_STREAM_NAME = "NeurofeedbackFeatures"


@dataclass
class FocusSample:
    value: float | None  # focus in [0, 1]; None = unknown
    artifact: bool = False  # True = sample is contaminated, do not reward
    quality: float = 1.0  # 0-1 signal quality, informational
    t: float = 0.0  # time.monotonic() when received


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class FocusSource:
    """Base class. `poll()` is called once per frame and must never block."""

    name: str = "base"
    kind: str = "base"

    def poll(self) -> FocusSample | None:
        """Latest sample received so far (or None if nothing has arrived yet)."""
        raise NotImplementedError

    def close(self) -> None:
        """Release resources."""

    # Keyboard simulator hooks; no-ops for real sources.
    def set_effort(self, pressed: bool) -> None:  # noqa: ARG002
        return None

    def toggle_artifact(self) -> None:
        return None


# --------------------------------------------------------------------------- LSL


def _channel_labels(info: Any, n: int) -> list[str]:
    labels: list[str] = []
    try:
        ch = info.desc().child("channels").child("channel")
        while not ch.empty():
            labels.append((ch.child_value("label") or "").strip().lower())
            ch = ch.next_sibling("channel")
    except Exception:
        pass
    return labels if len(labels) == n else [""] * n


def _find(labels: list[str], *keys: str) -> int | None:
    for i, lbl in enumerate(labels):
        if any(k in lbl for k in keys):
            return i
    return None


class LSLFocusSource(FocusSource):
    """Reads a numeric LSL stream and maps channels to focus / artifact / quality.

    Args:
        info: pylsl StreamInfo.
        value_format: "p" if the focus channel is already 0-1 (e.g. P(focus)),
            "z" if it is a z-score relative to REST (mapped through a sigmoid).
        focus_idx / artifact_idx / quality_idx: explicit channel indices; when None
            they are found from channel labels, falling back to 0 / 1 / 2.
    """

    kind = "lsl"

    def __init__(
        self,
        info: Any,
        value_format: str = "p",
        focus_idx: int | None = None,
        artifact_idx: int | None = None,
        quality_idx: int | None = None,
    ) -> None:
        from pylsl import StreamInlet

        self.inlet = StreamInlet(info, max_buflen=5, recover=True)
        full = self.inlet.info(timeout=2.0)
        try:
            self.inlet.open_stream(timeout=2.0)  # start buffering now, not on the first pull
        except Exception:
            pass
        n = int(full.channel_count())
        labels = _channel_labels(full, n)
        self.name = str(full.name())
        self.value_format = value_format

        def pick(explicit: int | None, keys: tuple[str, ...], default: int | None) -> int | None:
            if explicit is not None:
                return explicit if explicit < n else None
            found = _find(labels, *keys)
            if found is not None:
                return found
            return default if default is not None and default < n else None

        self.focus_idx = pick(focus_idx, ("focus", "neurofeedback_norm", "p_focus", "prob"), 0)
        self.artifact_idx = pick(artifact_idx, ("artifact",), 1)
        self.quality_idx = pick(quality_idx, ("quality",), 2)
        if self.focus_idx is None:
            raise ValueError(f"Stream {self.name!r} has no usable focus channel")
        self._last: FocusSample | None = None

    def poll(self) -> FocusSample | None:
        try:
            chunk, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=256)
        except Exception:
            return self._last
        if ts:
            row = chunk[-1]
            raw = float(row[self.focus_idx])
            if math.isnan(raw):
                value = None
            else:
                value = _sigmoid(raw) if self.value_format == "z" else min(1.0, max(0.0, raw))
            art = bool(self.artifact_idx is not None and float(row[self.artifact_idx]) >= 0.5)
            q = float(row[self.quality_idx]) if self.quality_idx is not None else 1.0
            self._last = FocusSample(value, art, q, time.monotonic())
        return self._last

    def close(self) -> None:
        try:
            self.inlet.close_stream()
        except Exception:
            pass


def _resolve(name: str, timeout: float) -> Any | None:
    try:
        from pylsl import resolve_byprop
    except Exception:
        return None
    found = resolve_byprop("name", name, timeout=timeout)
    return found[0] if found else None


# ----------------------------------------------------------------- simulators


class KeyboardFocusSource(FocusSource):
    """Hold SPACE to raise focus, release to let it decay. Press A to fake an artifact."""

    kind = "keyboard"
    name = "Keyboard (hold SPACE)"

    def __init__(self, rise_tau: float = 1.5, fall_tau: float = 2.5) -> None:
        self._v = 0.35
        self._pressed = False
        self._artifact = False
        self._rise = rise_tau
        self._fall = fall_tau
        self._last_t = time.monotonic()

    def set_effort(self, pressed: bool) -> None:
        self._pressed = pressed

    def toggle_artifact(self) -> None:
        self._artifact = not self._artifact

    def poll(self) -> FocusSample:
        now = time.monotonic()
        dt = min(0.1, now - self._last_t)
        self._last_t = now
        target, tau = (0.85, self._rise) if self._pressed else (0.25, self._fall)
        self._v += (target - self._v) * (1.0 - math.exp(-dt / tau))
        return FocusSample(self._v, self._artifact, 0.2 if self._artifact else 1.0, now)


class SyntheticFocusSource(FocusSource):
    """Scripted focus: drifts up with occasional lapses and rare short artifacts."""

    kind = "synthetic"
    name = "Synthetic demo"

    def __init__(self, seed: int = 7) -> None:
        self._rng = random.Random(seed)
        self._t0 = time.monotonic()
        self._noise = 0.0
        self._last_t = self._t0

    def poll(self) -> FocusSample:
        now = time.monotonic()
        t = now - self._t0
        dt = min(0.1, now - self._last_t)
        self._last_t = now
        self._noise += (-self._noise * 0.5 + self._rng.gauss(0, 0.25)) * dt
        trend = 0.45 + 0.15 * math.sin(2 * math.pi * t / 40.0) + 0.1 * math.sin(2 * math.pi * t / 9.0)
        value = min(1.0, max(0.0, trend + self._noise))
        artifact = (t % 23.0) < 1.2 and t > 5
        return FocusSample(value, artifact, 0.3 if artifact else 0.95, now)


# -------------------------------------------------------------------- factory

SOURCE_KINDS = ("auto", "focus", "neurofeedback", "keyboard", "synthetic")


def open_source(kind: str = "auto", value_format: str = "p", timeout: float = 2.0) -> FocusSource:
    """Open a focus source.

    "auto" tries FocusLevel, then NeurofeedbackFeatures, then falls back to the keyboard.
    """
    kind = kind.lower()
    if kind == "keyboard":
        return KeyboardFocusSource()
    if kind == "synthetic":
        return SyntheticFocusSource()

    if kind in ("auto", "focus"):
        info = _resolve(FOCUS_STREAM_NAME, timeout)
        if info is not None:
            return LSLFocusSource(info, value_format=value_format)
        if kind == "focus":
            raise RuntimeError(f"LSL stream {FOCUS_STREAM_NAME!r} not found. Is the focus model running?")

    if kind in ("auto", "neurofeedback"):
        info = _resolve(NEURO_STREAM_NAME, timeout)
        if info is not None:
            return LSLFocusSource(info, value_format="p")
        if kind == "neurofeedback":
            raise RuntimeError(f"LSL stream {NEURO_STREAM_NAME!r} not found. Start neurofeedback_studio.py first.")

    return KeyboardFocusSource()
