"""Signal sources: anything that produces ``(n_samples, n_channels)`` chunks.

* :class:`LslSource` - any LSL stream on the network:
    - OpenBCI GUI -> Networking -> LSL -> ``TimeSeriesRaw`` (Ganglion, 4 ch, 200 Hz, uV)
    - ``serial_to_lsl.py`` bridge for Arduino + AD8232 / Olimex (ADC counts, 250 Hz)
    - Neurofeedback / Biofeedback Studio ``*Control`` outlets (1 ch, 0-1)
* :class:`SimulatedSource` - realistic synthetic signals so you can develop and
  demo the whole pipeline (including the Arduino actuators) with no headset.
* :class:`LslMarkerListener` - optional: forwards Studio artifact events
  (e.g. ``ARTIFACT_BLINK``) into MindPilot as discrete events.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

# Streams MindPilot itself publishes - never offer them as inputs (feedback loop!).
OWN_STREAM_NAMES = {"MindPilotControl", "MindPilotEvents"}

# Ganglion wiring in the course manual: purple -> +2, red -> +4  => 0-based [1, 3].
GANGLION_DEFAULT_CHANNELS = [1, 3]


def now_s() -> float:
    """LSL clock when available (so timestamps align with LabRecorder), else monotonic."""
    try:
        from pylsl import local_clock

        return float(local_clock())
    except Exception:  # pragma: no cover - pylsl missing
        return time.monotonic()


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class SignalSource(ABC):
    """Common interface every input device implements."""

    name: str = "source"
    fs: float = 0.0
    n_channels: int = 0
    labels: list[str]
    unit: str = ""
    default_channels: list[int]

    def start(self) -> None:  # noqa: B027 - optional hook
        """Open the device / stream."""

    def stop(self) -> None:  # noqa: B027 - optional hook
        """Release the device / stream."""

    @abstractmethod
    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Return all new samples since the last call: ``(data[n, ch], timestamps[n])``."""


# --------------------------------------------------------------------------- #
# LSL
# --------------------------------------------------------------------------- #
@dataclass
class StreamMeta:
    name: str
    stype: str
    n_channels: int
    fs: float
    labels: list[str]
    source_id: str
    info: Any = field(repr=False, default=None)

    @property
    def display(self) -> str:
        rate = f"{self.fs:g} Hz" if self.fs > 0 else "irregular"
        return f"{self.name}  [{self.stype}, {self.n_channels} ch, {rate}]"

    @property
    def looks_like_ganglion(self) -> bool:
        txt = f"{self.name} {self.stype}".lower()
        return self.n_channels == 4 and any(k in txt for k in ("obci", "openbci", "ganglion", "eeg"))


def _labels_from_info(info: Any) -> list[str]:
    labels: list[str] = []
    try:
        ch = info.desc().child("channels").child("channel")
        while not ch.empty() and len(labels) < info.channel_count():
            labels.append(ch.child_value("label") or f"ch{len(labels) + 1}")
            ch = ch.next_sibling()
    except Exception:
        pass
    n = int(info.channel_count())
    if len(labels) != n:
        labels = [f"ch{i + 1}" for i in range(n)]
    return labels


def discover_streams(timeout_s: float = 1.0) -> list[StreamMeta]:
    """List numeric LSL streams currently on the network (markers excluded)."""
    from pylsl import resolve_streams

    found: list[StreamMeta] = []
    for info in resolve_streams(wait_time=timeout_s):
        name = str(info.name())
        stype = str(info.type())
        if name in OWN_STREAM_NAMES or stype.lower() in {"markers", "marker", "events"}:
            continue
        found.append(StreamMeta(name, stype, int(info.channel_count()), float(info.nominal_srate()),
                                _labels_from_info(info), str(info.source_id()), info))
    # EEG-looking streams first, then control streams, then the rest.
    found.sort(key=lambda m: (not m.looks_like_ganglion, "control" not in m.stype.lower(), m.name))
    return found


class LslSource(SignalSource):
    """Non-blocking reader for one LSL stream."""

    def __init__(self, meta: StreamMeta) -> None:
        self.meta = meta
        self.name = meta.name
        self.n_channels = meta.n_channels
        self.labels = list(meta.labels)
        self.fs = meta.fs if meta.fs > 0 else 25.0  # irregular control streams: assume ~25 Hz
        self.unit = "uV" if meta.looks_like_ganglion else ""
        if meta.looks_like_ganglion:
            self.default_channels = list(GANGLION_DEFAULT_CHANNELS)
        else:
            self.default_channels = [0]
        self._inlet: Any = None

    def start(self) -> None:
        from pylsl import StreamInlet

        self._inlet = StreamInlet(self.meta.info, max_buflen=10, recover=True)
        self._inlet.open_stream(timeout=5.0)

    def stop(self) -> None:
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception:
                pass
        self._inlet = None

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self._inlet is None:
            return np.empty((0, self.n_channels)), np.empty(0)
        samples, stamps = self._inlet.pull_chunk(timeout=0.0, max_samples=8192)
        if not stamps:
            return np.empty((0, self.n_channels)), np.empty(0)
        return np.asarray(samples, dtype=float), np.asarray(stamps, dtype=float)


class LslMarkerListener:
    """Forward Neurofeedback/Biofeedback Studio event markers as MindPilot events."""

    KIND_MAP = {"ARTIFACT_BLINK": "BLINK", "ARTIFACT_EMG": "CLENCH_ON", "ERP_MATCH": "ERP"}

    def __init__(self, stream_names: tuple[str, ...] = ("NeurofeedbackEvents", "BiofeedbackEvents")) -> None:
        self.stream_names = stream_names
        self._inlets: list[Any] = []

    def start(self, timeout_s: float = 0.5) -> int:
        from pylsl import StreamInlet, resolve_byprop

        for nm in self.stream_names:
            for info in resolve_byprop("name", nm, timeout=timeout_s):
                self._inlets.append(StreamInlet(info, recover=True))
        return len(self._inlets)

    def stop(self) -> None:
        self._inlets.clear()

    def poll(self) -> list[str]:
        events: list[str] = []
        for inlet in self._inlets:
            while True:
                sample, _ = inlet.pull_sample(timeout=0.0)
                if not sample:
                    break
                events.append(self.parse(str(sample[0])))
        return events

    @classmethod
    def parse(cls, payload: str) -> str:
        try:
            kind = str(json.loads(payload).get("kind", payload))
        except (ValueError, AttributeError):
            kind = payload
        return cls.KIND_MAP.get(kind, kind)


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
@dataclass
class SimState:
    """Knobs the GUI / autopilot turn to emulate a person wearing the sensors."""

    relax: float = 0.2  # 0 = eyes open & busy, 1 = eyes closed & relaxed (alpha)
    focus: float = 0.3  # raises beta / lowers theta (engagement index)
    clench: bool = False  # jaw / forearm muscle contraction (EMG burst)
    heart_bpm: float = 70.0


class SimulatedSource(SignalSource):
    """Synthetic signals that mimic the three course hardware set-ups.

    Profiles
    --------
    ``ganglion``  4 ch @ 200 Hz in uV. Channels 2 & 4 are "on the forehead"
                  (blinks, alpha, jaw EMG); channels 1 & 3 are floating pins
                  dominated by 50 Hz - so you learn to pick the right channels.
    ``emg``       1 ch @ 250 Hz, Arduino ADC counts (Olimex SHIELD-EKG-EMG on a forearm).
    ``ecg``       1 ch @ 250 Hz, Arduino ADC counts (AD8232 / Olimex on the chest).
    """

    PROFILES = ("ganglion", "emg", "ecg")

    def __init__(self, profile: str = "ganglion", autopilot: bool = False, seed: int | None = None) -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"Unknown simulator profile '{profile}'. Choose from {self.PROFILES}")
        self.profile = profile
        self.autopilot = autopilot
        self.state = SimState()
        self.rng = np.random.default_rng(seed)
        self.name = f"Simulator ({profile})"
        if profile == "ganglion":
            self.fs, self.n_channels, self.unit = 200.0, 4, "uV"
            self.labels = ["ch1 (floating)", "ch2 (Fp, forehead)", "ch3 (floating)", "ch4 (Fp, forehead)"]
            self.default_channels = list(GANGLION_DEFAULT_CHANNELS)
        else:
            self.fs, self.n_channels, self.unit = 250.0, 1, "ADC"
            self.labels = ["EMG (A0)" if profile == "emg" else "ECG (A0)"]
            self.default_channels = [0]
        self._t0: float | None = None
        self._produced = 0
        self._blink_onsets: list[int] = []
        self._next_beat = 0
        self._active_beats: list[int] = []
        self._auto_done: set[tuple[int, float]] = set()
        self._pink_zi: np.ndarray | None = None
        self._emg_sos = signal.butter(4, [20.0, min(110.0, 0.45 * self.fs)], btype="bandpass",
                                      fs=self.fs, output="sos")
        self._emg_zi = np.zeros((self._emg_sos.shape[0], 2, self.n_channels))
        self._blink_template = self._make_blink_template()
        self._beat_template = self._make_beat_template()

    # ----- user / GUI controls ------------------------------------------------
    def trigger_blink(self, count: int = 1) -> None:
        """Schedule ``count`` blinks starting now (0.35 s apart for a double blink)."""
        base = self._produced + int(0.02 * self.fs)
        for k in range(count):
            self._blink_onsets.append(base + int(k * 0.35 * self.fs))

    # ----- templates ----------------------------------------------------------
    def _make_blink_template(self) -> np.ndarray:
        t = np.arange(int(0.4 * self.fs)) / self.fs
        return np.exp(-0.5 * ((t - 0.15) / 0.05) ** 2) - 0.15 * np.exp(-0.5 * ((t - 0.3) / 0.05) ** 2)

    def _make_beat_template(self) -> np.ndarray:
        t = np.arange(int(0.6 * self.fs)) / self.fs

        def g(mu: float, sd: float, amp: float) -> np.ndarray:
            return amp * np.exp(-0.5 * ((t - mu) / sd) ** 2)

        # P, Q, R, S, T waves (ADC counts above baseline)
        return g(0.1, 0.025, 25) + g(0.18, 0.008, -30) + g(0.2, 0.01, 260) + g(0.22, 0.008, -60) + g(0.4, 0.04, 60)

    # ----- autopilot script (for headless demos & tests) ------------------------
    def _apply_autopilot(self, t: float) -> None:
        phase = t % 30.0
        s = self.state
        s.relax = 0.9 if phase >= 20.0 else 0.15
        s.focus = 0.8 if 10.0 <= phase < 20.0 else 0.3
        s.clench = 12.0 <= phase < 16.0
        s.heart_bpm = 95.0 if 10.0 <= phase < 20.0 else 65.0
        # blink at 3 s, double blink at 6 s of each cycle (each scheduled exactly once)
        cycle = int(t // 30.0)
        for mark, count in ((3.0, 1), (6.0, 2)):
            key = (cycle, mark)
            if phase >= mark and key not in self._auto_done:
                self._auto_done.add(key)
                mark_sample = int((cycle * 30.0 + mark) * self.fs)
                for k in range(count):
                    self._blink_onsets.append(mark_sample + int(k * 0.35 * self.fs))

    # ----- generation ---------------------------------------------------------
    def start(self) -> None:
        self._t0 = time.monotonic()
        self._produced = 0

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self._t0 is None:
            self.start()
        target = int((time.monotonic() - self._t0) * self.fs)
        n = min(target - self._produced, int(self.fs))  # never burst more than 1 s
        if n <= 0:
            return np.empty((0, self.n_channels)), np.empty(0)
        data = self.generate(n)
        end = now_s()
        stamps = end - (np.arange(n)[::-1] / self.fs)
        return data, stamps

    def generate(self, n: int) -> np.ndarray:
        """Produce the next ``n`` samples (deterministic given the seed; used by tests)."""
        if self.autopilot:
            self._apply_autopilot(self._produced / self.fs)
        idx = self._produced + np.arange(n)
        t = idx / self.fs
        if self.profile == "ganglion":
            out = self._gen_ganglion(n, t, idx)
        elif self.profile == "emg":
            out = self._gen_emg(n)
        else:
            out = self._gen_ecg(n, idx)
        self._produced += n
        return out

    def _pink(self, n: int, ch: int) -> np.ndarray:
        """1/f-like background (EEG's characteristic slope)."""
        b, a = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
        if self._pink_zi is None:
            self._pink_zi = np.zeros((max(len(a), len(b)) - 1, ch))
        white = self.rng.standard_normal((n, ch))
        y, self._pink_zi = signal.lfilter(b, a, white, axis=0, zi=self._pink_zi)
        return y

    def _emg_burst(self, n: int, amp: float) -> np.ndarray:
        white = self.rng.standard_normal((n, self.n_channels))
        y, self._emg_zi = signal.sosfilt(self._emg_sos, white, axis=0, zi=self._emg_zi)
        return amp * y

    def _gen_ganglion(self, n: int, t: np.ndarray, idx: np.ndarray) -> np.ndarray:
        s = self.state
        out = 40.0 * self._pink(n, 4)  # ~8-10 uV background
        alpha_amp = 2.0 + 14.0 * s.relax
        alpha = alpha_amp * (0.75 + 0.25 * np.sin(2 * np.pi * 0.3 * t)) * np.sin(2 * np.pi * 10.0 * t)
        theta = (6.0 - 3.0 * s.focus) * np.sin(2 * np.pi * 6.0 * t + 1.0)
        beta = (1.5 + 6.0 * s.focus) * np.sin(2 * np.pi * 20.0 * t + 0.4) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
        mains = np.sin(2 * np.pi * 50.0 * t)
        for c, gain in ((1, 1.0), (3, 0.9)):  # forehead channels
            out[:, c] += gain * (alpha + theta + beta) + 3.0 * mains
        for c in (0, 2):  # floating pins: huge mains pickup + drift
            out[:, c] = 4.0 * out[:, c] + 120.0 * mains + 30.0 * np.sin(2 * np.pi * 0.1 * t + c)
        if s.clench:
            emg = self._emg_burst(n, 45.0)
            out[:, 1] += emg[:, 1]
            out[:, 3] += 0.9 * emg[:, 3]
        # blinks: large positive frontal deflection (~150 uV)
        tl = len(self._blink_template)
        keep: list[int] = []
        for onset in self._blink_onsets:
            lo, hi = max(onset, idx[0]), min(onset + tl, idx[-1] + 1)
            if lo < hi:
                seg = self._blink_template[lo - onset: hi - onset]
                out[lo - idx[0]: hi - idx[0], 1] += 150.0 * seg
                out[lo - idx[0]: hi - idx[0], 3] += 135.0 * seg
            if onset + tl > idx[-1] + 1:
                keep.append(onset)
        self._blink_onsets = keep
        return out

    def _gen_emg(self, n: int) -> np.ndarray:
        out = 512.0 + 2.5 * self.rng.standard_normal((n, 1))
        if self.state.clench:
            out += self._emg_burst(n, 110.0)
        else:
            out += self._emg_burst(n, 4.0)
        return np.clip(np.round(out), 0, 1023)

    def _gen_ecg(self, n: int, idx: np.ndarray) -> np.ndarray:
        t = idx / self.fs
        out = 340.0 + 4.0 * self.rng.standard_normal(n) + 6.0 * np.sin(2 * np.pi * 50.0 * t) \
            + 15.0 * np.sin(2 * np.pi * 0.25 * t)
        tl = len(self._beat_template)
        if self._next_beat == 0:
            self._next_beat = int(idx[0])
        beats = self._active_beats
        while self._next_beat <= idx[-1]:
            beats.append(self._next_beat)
            rr = 60.0 / max(30.0, self.state.heart_bpm) * (1.0 + 0.03 * self.rng.standard_normal())
            self._next_beat += int(rr * self.fs)
        keep = []
        for b in beats:
            lo, hi = max(b, idx[0]), min(b + tl, idx[-1] + 1)
            if lo < hi:
                out[lo - idx[0]: hi - idx[0]] += self._beat_template[lo - b: hi - b]
            if b + tl > idx[-1] + 1:
                keep.append(b)
        self._active_beats = keep
        return np.clip(np.round(out), 0, 1023)[:, None]
