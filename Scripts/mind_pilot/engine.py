"""The BCI loop: source -> channel pick -> decoder -> mapper -> actuators.

GUI and headless mode both just call :meth:`BciPipeline.tick` periodically
(~20-30 times per second); the pipeline itself is UI-agnostic and testable.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .actuators import Actuator
from .control import Calibration, CalibrationRecorder, ControlMapper, ControlState, MapperConfig
from .decoders import Decoder
from .sources import LslMarkerListener, SignalSource


@dataclass
class TickResult:
    raw: np.ndarray  # (n, k) selected channels this tick
    display: np.ndarray | None  # processed 1-D signal for plotting
    state: ControlState
    events: list[str] = field(default_factory=list)  # decoder + threshold + marker events
    errors: list[str] = field(default_factory=list)


class SessionLogger:
    """One CSV row per feature update + one per event - attach it to your lab report."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        self._w.writerow(["time_s", "feature", "control_value", "active", "events", "phase"])

    def log(self, t: float, state: ControlState, events: list[str], phase: str | None) -> None:
        self._w.writerow([f"{t:.3f}", "" if state.feature is None else f"{state.feature:.6g}",
                          f"{state.value:.4f}", int(state.active), "|".join(events), phase or ""])

    def close(self) -> None:
        self._fh.close()


class BciPipeline:
    SETTLE_S = 1.0
    def __init__(self, source: SignalSource, channels: list[int], decoder: Decoder,
                 mapper_cfg: MapperConfig | None = None, actuators: list[Actuator] | None = None,
                 marker_listener: LslMarkerListener | None = None, logger: SessionLogger | None = None) -> None:
        if not channels:
            raise ValueError("Select at least one channel")
        bad = [c for c in channels if not 0 <= c < source.n_channels]
        if bad:
            raise ValueError(f"Channel(s) {bad} out of range for a {source.n_channels}-channel stream")
        self.source = source
        self.channels = list(channels)
        self.decoder = decoder
        self.mapper = ControlMapper(mapper_cfg, active_name=decoder.active_name,
                                    default_range=decoder.default_range)
        self.actuators: list[Actuator] = list(actuators or [])
        self.markers = marker_listener
        self.logger = logger
        self.calibrator = CalibrationRecorder()
        self.running = False
        self._t0 = 0.0
        self._settle_until: float | None = None  # post-calibration hold (signal time)
        self._samples = 0  # samples consumed -> "signal time" for smoothing/calibration
        self.event_counts: dict[str, int] = {}

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self.decoder.setup(self.source.fs, len(self.channels))
        self.mapper.reset()
        self.source.start()
        self._t0 = time.monotonic()
        self._samples = 0
        self.running = True

    def stop(self) -> None:
        self.running = False
        self.source.stop()
        for act in self.actuators:
            act.close()
        if self.markers is not None:
            self.markers.stop()
        if self.logger is not None:
            self.logger.close()
            self.logger = None

    def add_actuator(self, act: Actuator) -> None:
        act.connect()
        self.actuators.append(act)

    def remove_actuator(self, act: Actuator) -> None:
        if act in self.actuators:
            self.actuators.remove(act)
        act.close()

    @property
    def elapsed(self) -> float:
        """Wall-clock seconds since start (used for actuator timing)."""
        return time.monotonic() - self._t0

    @property
    def signal_time(self) -> float:
        """Seconds of signal processed. Smoothing runs on this clock so it is identical
        live, after a stall/burst, and when replaying data faster than real time."""
        return self._samples / self.source.fs

    # -- calibration ---------------------------------------------------------
    def begin_calibration_phase(self, phase: str) -> None:
        self.calibrator.begin(phase)

    def end_calibration_phase(self) -> None:
        self.calibrator.end()

    def finish_calibration(self) -> Calibration:
        cal = self.calibrator.build(self.decoder)
        self.mapper.reset()  # drop smoothing/auto-range state from the calibration phases
        self.mapper.calibration = cal
        self.event_counts.clear()
        # The decoder's window/filters still contain the last 'active' second: hold outputs
        # briefly so a toggle servo doesn't flip just because calibration ended.
        self._settle_until = self.signal_time + self.SETTLE_S
        return cal

    def set_calibration(self, cal: Calibration | None) -> None:
        self.mapper.calibration = cal

    # -- the loop ------------------------------------------------------------
    def tick(self) -> TickResult:
        data, _ = self.source.read()
        sel = data[:, self.channels] if data.shape[0] else np.empty((0, len(self.channels)))
        out = self.decoder.process(sel)
        self._samples += sel.shape[0]
        t_sig = self.signal_time
        now = self.elapsed
        self.calibrator.add(out.feature)
        settling = self._settle_until is not None and t_sig < self._settle_until
        if self._settle_until is not None and not settling:
            self._settle_until = None
            self.mapper.reset()  # start clean once the decoder window holds only fresh data
        state = self.mapper.update(out.feature, t_sig)
        events = list(out.events) + list(state.events)
        if self.markers is not None:
            events += self.markers.poll()
        frozen = settling or self.calibrator.phase is not None
        if settling:
            events = []
        errors: list[str] = []
        # Actuators are frozen while calibrating/settling, so the servo doesn't flap around.
        for act in list(self.actuators) if not frozen else []:
            try:
                act.update(state, events, now)
            except Exception as exc:  # a yanked USB cable must not kill the BCI loop
                errors.append(f"{act.describe()}: {exc} - disconnected")
                self.remove_actuator(act)
        for e in events:
            self.event_counts[e] = self.event_counts.get(e, 0) + 1
        if self.logger is not None and (out.feature is not None or events):
            self.logger.log(t_sig, state, events, self.calibrator.phase)
        return TickResult(raw=sel, display=out.display, state=state, events=events, errors=errors)
