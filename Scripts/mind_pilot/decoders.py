"""Decoders turn raw multi-channel chunks into (a) a continuous *feature* and
(b) discrete *events*. They know nothing about Arduinos or games.

Which decoder fits which hardware (course set-ups)
--------------------------------------------------
=====================  ==========================  ===========================================
Decoder                Hardware                    What the user does
=====================  ==========================  ===========================================
``blink``              Ganglion, forehead (Fp)     Blink / double-blink  -> discrete "clicks"
``jaw_clench``         Ganglion, forehead (Fp)     Clench the jaw        -> EMG on/off switch
``alpha_relax``        Ganglion, forehead (Fp)     Close eyes & relax    -> continuous 0-1
``engagement``         Ganglion, forehead (Fp)     Mental arithmetic     -> continuous 0-1
``emg_envelope``       Arduino + Olimex EMG        Squeeze a fist        -> continuous 0-1
``heart_rate``         Arduino + AD8232 / Olimex   Breathe / exercise    -> BPM, HEARTBEAT
``direct``             Studio *Control* streams    (whatever the Studio computes, 0-1)
=====================  ==========================  ===========================================

Note: the course Ganglion montage is two *forehead* electrodes with ear
reference. Motor-imagery (mu over C3/C4) is NOT reachable from there - use the
prerecorded BNCI 2b data for that, not live control.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .dsp import RingBuffer, build_chain, robust_scale, welch_psd, band_power


@dataclass
class DecoderOutput:
    feature: float | None = None  # continuous value for this chunk (None = not updated)
    events: list[str] = field(default_factory=list)
    display: np.ndarray | None = None  # 1-D processed signal for live plotting


class Decoder(ABC):
    """Base class. Subclasses implement :meth:`_setup` and :meth:`process`."""

    key: ClassVar[str] = "base"
    title: ClassVar[str] = "Decoder"
    description: ClassVar[str] = ""
    feature_label: ClassVar[str] = "feature"
    active_name: ClassVar[str] = "ACTIVE"  # name of the on/off state from the threshold
    rest_prompt: ClassVar[str] = "Sit still, eyes open, relax your face."
    active_prompt: ClassVar[str] = "Do the action now."
    hardware: ClassVar[str] = "any"
    # Fixed (low, high) used before calibration when the feature has physical units.
    # None -> adaptive auto-range instead.
    default_range: ClassVar[tuple[float, float] | None] = None

    def __init__(self) -> None:
        self.fs = 0.0
        self.n_channels = 0
        self.samples_seen = 0

    def setup(self, fs: float, n_channels: int) -> None:
        if fs <= 0:
            raise ValueError("Sample rate must be positive")
        if n_channels <= 0:
            raise ValueError("Select at least one channel")
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.samples_seen = 0
        self._setup()

    def _setup(self) -> None:  # noqa: B027 - optional hook
        pass

    @abstractmethod
    def process(self, chunk: np.ndarray) -> DecoderOutput:
        """Consume a ``(n_samples, n_channels)`` chunk of *selected* channels."""

    def calibration_range(self, rest: np.ndarray, active: np.ndarray) -> tuple[float, float]:
        """Map calibration features to the (low, high) used for 0-1 normalisation."""
        return float(np.median(rest)), float(np.median(active))

    @property
    def time_s(self) -> float:
        return self.samples_seen / self.fs if self.fs else 0.0


# --------------------------------------------------------------------------- #
# Blinks (discrete)
# --------------------------------------------------------------------------- #
class BlinkDecoder(Decoder):
    key = "blink"
    title = "Eye blinks (double-blink = click)"
    description = ("Detects blinks on forehead EEG (0.5-8 Hz, adaptive robust threshold). Emits BLINK and "
                   "DOUBLE_BLINK. Use DOUBLE_BLINK as the 'click' - people blink ~15x/min spontaneously, "
                   "so single blinks give many false positives (the 'Midas touch' problem).")
    feature_label = "Blink-band amplitude"
    active_name = "BLINKING"
    hardware = "Ganglion (forehead)"
    rest_prompt = "Look at the dot and try NOT to blink for a few seconds."
    active_prompt = "Blink firmly about once per second."

    def __init__(self, k_mad: float = 6.0, min_threshold: float = 40.0,
                 double_window_s: float = 0.8, refractory_s: float = 0.15) -> None:
        super().__init__()
        self.k_mad = k_mad
        self.min_threshold = min_threshold
        self.double_window_s = double_window_s
        self.refractory_s = refractory_s
        self.fixed_threshold: float | None = None  # set by calibration

    def _setup(self) -> None:
        self._filt = build_chain(self.fs, 1, 0.5, 8.0, order=2, notch=False)
        self._hist = RingBuffer(int(8 * self.fs), 1)
        self._in_blink = False
        self._start_t = 0.0
        self._last_end_t = -1e9
        self._last_blink_t = -1e9
        self.threshold = self.min_threshold

    def _update_threshold(self) -> None:
        if self.fixed_threshold is not None:
            self.threshold = self.fixed_threshold
            return
        if len(self._hist) >= int(2 * self.fs):
            h = self._hist.latest()[:, 0]
            self.threshold = max(self.min_threshold, float(np.median(h)) + self.k_mad * robust_scale(h))

    def process(self, chunk: np.ndarray) -> DecoderOutput:
        if chunk.shape[0] == 0:
            return DecoderOutput()
        y = self._filt.process(chunk.mean(axis=1, keepdims=True))[:, 0]
        self._hist.extend(y[:, None])
        self._update_threshold()
        thr = self.threshold
        events: list[str] = []
        for v in y:
            t = self.samples_seen / self.fs
            self.samples_seen += 1
            if not self._in_blink:
                if v > thr and t - self._last_end_t > self.refractory_s:
                    self._in_blink, self._start_t = True, t
            elif v < 0.5 * thr:
                self._in_blink = False
                self._last_end_t = t
                if 0.04 <= t - self._start_t <= 0.6:  # blink-shaped, not drift
                    if t - self._last_blink_t <= self.double_window_s:
                        events.append("DOUBLE_BLINK")
                        self._last_blink_t = -1e9  # a triple blink is not two doubles
                    else:
                        events.append("BLINK")
                        self._last_blink_t = t
            elif t - self._start_t > 1.0:  # stuck above threshold = drift/movement
                self._in_blink = False
                self._last_end_t = t
        return DecoderOutput(feature=float(np.max(y)), events=events, display=y)

    def calibration_range(self, rest: np.ndarray, active: np.ndarray) -> tuple[float, float]:
        rest_hi = float(np.percentile(rest, 95))
        blink_peak = float(np.percentile(active, 90))
        if blink_peak > 1.5 * max(rest_hi, 1e-9):
            self.fixed_threshold = max(self.min_threshold * 0.5, rest_hi + 0.4 * (blink_peak - rest_hi))
        return float(np.median(rest)), blink_peak


# --------------------------------------------------------------------------- #
# Band power (EMG-style) decoders
# --------------------------------------------------------------------------- #
class BandPowerDecoder(Decoder):
    """log10 mean power in a band over a short sliding window (fast EMG detector)."""

    band: ClassVar[tuple[float, float]] = (20.0, 45.0)
    window_s: ClassVar[float] = 0.25

    def _setup(self) -> None:
        lo, hi = self.band
        hi = min(hi, 0.45 * self.fs)
        self._filt = build_chain(self.fs, self.n_channels, lo, hi, order=4, notch=True)
        self._win = RingBuffer(max(4, int(self.window_s * self.fs)), self.n_channels)

    def process(self, chunk: np.ndarray) -> DecoderOutput:
        if chunk.shape[0] == 0:
            return DecoderOutput()
        y = self._filt.process(chunk)
        self.samples_seen += chunk.shape[0]
        self._win.extend(y)
        power = float(np.mean(self._win.latest() ** 2))
        return DecoderOutput(feature=float(np.log10(power + 1e-6)), display=y.mean(axis=1))


class JawClenchDecoder(BandPowerDecoder):
    key = "jaw_clench"
    title = "Jaw clench (EMG switch)"
    description = ("Forehead electrodes pick up temporalis/frontalis muscle activity. Power in 20-45 Hz "
                   "jumps 10-100x on a clench - the most reliable on/off switch you can get from the Ganglion.")
    feature_label = "log10 EMG power 20-45 Hz"
    active_name = "CLENCH"
    hardware = "Ganglion (forehead)"
    rest_prompt = "Relax your jaw and forehead completely (lips slightly apart)."
    active_prompt = "Clench your teeth firmly and hold."
    band = (20.0, 45.0)


class EmgEnvelopeDecoder(BandPowerDecoder):
    key = "emg_envelope"
    title = "Muscle EMG envelope (Olimex / forearm)"
    description = ("Rectified EMG power (20-110 Hz) from the Olimex SHIELD-EKG-EMG via serial_to_lsl. "
                   "Proportional control: squeeze harder -> higher value.")
    feature_label = "log10 EMG power"
    active_name = "SQUEEZE"
    hardware = "Arduino + Olimex EMG"
    rest_prompt = "Rest your arm completely on the table."
    active_prompt = "Squeeze your fist as hard as comfortable and hold."
    band = (20.0, 110.0)
    window_s = 0.2


# --------------------------------------------------------------------------- #
# Spectral ratio decoders (slow, continuous)
# --------------------------------------------------------------------------- #
class SpectralRatioDecoder(Decoder):
    """Ratio of summed band powers from a sliding Welch PSD (updated ~8x/s)."""

    num_bands: ClassVar[tuple[tuple[float, float], ...]] = ((8.0, 13.0),)
    den_bands: ClassVar[tuple[tuple[float, float], ...]] = ((4.0, 30.0),)
    window_s: ClassVar[float] = 2.0
    update_hz: ClassVar[float] = 8.0

    def _setup(self) -> None:
        self._filt = build_chain(self.fs, self.n_channels, 1.0, 45.0, order=4, notch=True)
        self._win = RingBuffer(int(self.window_s * self.fs), self.n_channels)
        self._since_update = 0
        self._update_every = max(1, int(self.fs / self.update_hz))

    def process(self, chunk: np.ndarray) -> DecoderOutput:
        if chunk.shape[0] == 0:
            return DecoderOutput()
        y = self._filt.process(chunk)
        self.samples_seen += chunk.shape[0]
        self._win.extend(y)
        self._since_update += chunk.shape[0]
        feature = None
        if len(self._win) >= self._win.capacity // 2 and self._since_update >= self._update_every:
            self._since_update = 0
            freqs, psd = welch_psd(self._win.latest(), self.fs)
            num = sum(band_power(freqs, psd, lo, hi) for lo, hi in self.num_bands)
            den = sum(band_power(freqs, psd, lo, hi) for lo, hi in self.den_bands)
            feature = float(num / den) if den > 0 else None
        return DecoderOutput(feature=feature, display=y.mean(axis=1))


class AlphaRelaxDecoder(SpectralRatioDecoder):
    key = "alpha_relax"
    title = "Relaxation (alpha 8-13 Hz)"
    description = ("Relative alpha power (8-13 / 4-30 Hz). Rises strongly with eyes closed (Berger effect). "
                   "Frontal alpha is weaker than occipital, so calibrate eyes-open vs eyes-closed.")
    feature_label = "alpha relative power"
    active_name = "RELAXED"
    hardware = "Ganglion (forehead)"
    rest_prompt = "Eyes OPEN, look at the screen, count backwards from 100 by 7."
    active_prompt = "Close your eyes and relax (you'll hear/see when to stop)."


class EngagementDecoder(SpectralRatioDecoder):
    key = "engagement"
    title = "Engagement index beta/(alpha+theta)"
    description = ("Pope et al. (1995) engagement index. Noisy from the forehead (EMG leaks into beta) - "
                   "keep the face relaxed. Good for a 'focus meter', bad for fast control.")
    feature_label = "beta / (alpha + theta)"
    active_name = "FOCUSED"
    hardware = "Ganglion (forehead)"
    rest_prompt = "Eyes open, mind wandering - look out of the window, relax."
    active_prompt = "Solve mentally: 17 x 23, then 34 x 19 ... (keep the face still)."
    num_bands = ((13.0, 30.0),)
    den_bands = ((4.0, 8.0), (8.0, 13.0))
    window_s = 3.0


# --------------------------------------------------------------------------- #
# Heart rate (ECG)
# --------------------------------------------------------------------------- #
class HeartRateDecoder(Decoder):
    key = "heart_rate"
    title = "Heart rate (ECG R-peaks)"
    description = ("Pan-Tompkins-style R-peak detector (5-20 Hz band-pass, derivative, squaring, 120 ms "
                   "integration, adaptive threshold). Feature = BPM; emits HEARTBEAT per beat.")
    feature_label = "heart rate (BPM)"
    active_name = "HIGH_HR"
    hardware = "Arduino + AD8232 / Olimex ECG"
    rest_prompt = "Sit still and breathe slowly (in 4 s, out 6 s)."
    active_prompt = "Do 15 quick squats / jumping jacks (or hold your breath)."
    default_range = (60.0, 100.0)  # resting adult BPM range -> 0..1

    def _setup(self) -> None:
        self._filt = build_chain(self.fs, 1, 5.0, 20.0, order=2, notch=False)
        self._prev = 0.0
        self._integ = RingBuffer(max(2, int(0.12 * self.fs)), 1)
        self._peak_level = 0.0
        self._last_beat_t = -1e9
        self._above = False
        self._rr: deque[float] = deque(maxlen=6)
        self.bpm: float | None = None

    def process(self, chunk: np.ndarray) -> DecoderOutput:
        if chunk.shape[0] == 0:
            return DecoderOutput()
        y = self._filt.process(chunk.mean(axis=1, keepdims=True))[:, 0]
        events: list[str] = []
        disp = np.empty_like(y)
        decay = np.exp(-1.0 / (2.0 * self.fs))  # running peak forgets over ~2 s
        for i, v in enumerate(y):
            t = self.samples_seen / self.fs
            self.samples_seen += 1
            d = (v - self._prev) * self.fs
            self._prev = v
            self._integ.extend(np.array([[d * d]]))
            e = float(self._integ.latest().mean())
            disp[i] = e
            self._peak_level = max(e, self._peak_level * decay)
            thr = 0.35 * self._peak_level
            if not self._above and e > thr and t - self._last_beat_t > 0.3 and t > 1.0:
                self._above = True
                if self._last_beat_t > 0:
                    rr = t - self._last_beat_t
                    if 0.3 <= rr <= 2.0:
                        self._rr.append(rr)
                self._last_beat_t = t
                events.append("HEARTBEAT")
            elif self._above and e < 0.5 * thr:
                self._above = False
        if len(self._rr) >= 2:
            self.bpm = 60.0 / float(np.median(self._rr))
        return DecoderOutput(feature=self.bpm, events=events, display=y)


# --------------------------------------------------------------------------- #
# Pass-through of a Studio control stream
# --------------------------------------------------------------------------- #
class DirectValueDecoder(Decoder):
    key = "direct"
    title = "Direct value (Studio control stream)"
    description = ("Uses the incoming value as-is. Point it at NeurofeedbackControl / BiofeedbackControl "
                   "to drive actuators from anything the course Studios compute.")
    feature_label = "input value"
    active_name = "HIGH"
    rest_prompt = "Produce a LOW value in the Studio."
    active_prompt = "Produce a HIGH value in the Studio."
    default_range = (0.0, 1.0)  # Studio control streams are already 0-1

    def process(self, chunk: np.ndarray) -> DecoderOutput:
        if chunk.shape[0] == 0:
            return DecoderOutput()
        self.samples_seen += chunk.shape[0]
        v = chunk.mean(axis=1)
        return DecoderOutput(feature=float(v[-1]), display=v)


DECODERS: dict[str, type[Decoder]] = {
    cls.key: cls
    for cls in (BlinkDecoder, JawClenchDecoder, AlphaRelaxDecoder, EngagementDecoder,
                EmgEnvelopeDecoder, HeartRateDecoder, DirectValueDecoder)
}

# Best default decoder per simulator profile / stream kind.
RECOMMENDED = {"ganglion": "jaw_clench", "emg": "emg_envelope", "ecg": "heart_rate", "control": "direct"}


def create_decoder(key: str) -> Decoder:
    try:
        return DECODERS[key]()
    except KeyError as exc:
        raise ValueError(f"Unknown decoder '{key}'. Options: {', '.join(DECODERS)}") from exc
