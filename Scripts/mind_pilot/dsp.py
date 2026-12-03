"""Causal (real-time safe) DSP building blocks used by every MindPilot decoder.

Everything here is *streaming*: filters keep their internal state between chunks,
so feeding a signal in 10-sample chunks gives the same result as feeding it all
at once. This is what makes the decoders usable live (no look-ahead / filtfilt).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

MAINS_HZ = 50.0  # Israel mains frequency (not the US 60 Hz default)


def _clamp_band(fs: float, low_hz: float, high_hz: float) -> tuple[float, float]:
    """Keep a pass-band strictly inside (0, Nyquist) so butter() never fails."""
    nyq = 0.5 * fs
    high = min(float(high_hz), 0.9 * nyq)
    low = max(float(low_hz), 0.0)
    if low >= high:
        raise ValueError(f"Invalid band {low_hz}-{high_hz} Hz for fs={fs} Hz")
    return low, high


def make_bandpass_sos(fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Butterworth band-pass (or low-pass when ``low_hz <= 0``) in SOS form."""
    low, high = _clamp_band(fs, low_hz, high_hz)
    if low <= 0.0:
        return signal.butter(order, high, btype="lowpass", fs=fs, output="sos")
    return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def make_notch_sos(fs: float, f0: float = MAINS_HZ, q: float = 30.0) -> np.ndarray | None:
    """IIR notch at the mains frequency, or ``None`` if f0 is above Nyquist."""
    if f0 >= 0.5 * fs * 0.98:
        return None
    b, a = signal.iirnotch(f0, q, fs=fs)
    return signal.tf2sos(b, a)


class StreamingFilter:
    """Multi-channel causal SOS filter that remembers its state across chunks."""

    def __init__(self, sos: np.ndarray, n_channels: int) -> None:
        self.sos = np.asarray(sos, dtype=float)
        self.n_channels = int(n_channels)
        self._zi_unit = signal.sosfilt_zi(self.sos)  # (n_sections, 2)
        self._zi: np.ndarray | None = None

    def reset(self) -> None:
        self._zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        """Filter a ``(n_samples, n_channels)`` chunk; returns the same shape."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] == 0:
            return x.copy()
        if self._zi is None:
            # Start in steady state for the first sample -> no big start-up transient.
            self._zi = self._zi_unit[:, :, None] * x[0][None, None, :]
        y, self._zi = signal.sosfilt(self.sos, x, axis=0, zi=self._zi)
        return y


class FilterChain:
    """Several StreamingFilters applied in sequence (e.g. band-pass then notch)."""

    def __init__(self, stages: list[StreamingFilter]) -> None:
        self.stages = stages

    def reset(self) -> None:
        for st in self.stages:
            st.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        for st in self.stages:
            x = st.process(x)
        return x


def build_chain(fs: float, n_channels: int, low_hz: float, high_hz: float,
                order: int = 4, notch: bool = True) -> FilterChain:
    """Convenience: band-pass (+ optional 50 Hz notch) chain."""
    stages = [StreamingFilter(make_bandpass_sos(fs, low_hz, high_hz, order), n_channels)]
    if notch:
        notch_sos = make_notch_sos(fs)
        # Only notch if the mains frequency actually falls inside the pass-band.
        if notch_sos is not None and low_hz < MAINS_HZ < min(high_hz, 0.5 * fs):
            stages.append(StreamingFilter(notch_sos, n_channels))
    return FilterChain(stages)


class RingBuffer:
    """Fixed-capacity FIFO of multi-channel samples (newest at the end)."""

    def __init__(self, capacity: int, n_channels: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.n_channels = int(n_channels)
        self._buf = np.zeros((self.capacity, self.n_channels))
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def clear(self) -> None:
        self._count = 0

    def extend(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        n = x.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self._buf[:] = x[-self.capacity:]
            self._count = self.capacity
            return
        self._buf = np.roll(self._buf, -n, axis=0)
        self._buf[-n:] = x
        self._count = min(self.capacity, self._count + n)

    def latest(self, n: int | None = None) -> np.ndarray:
        """Return the newest ``n`` samples (all stored samples when ``None``)."""
        n = self._count if n is None else min(int(n), self._count)
        return self._buf[self.capacity - n:].copy()


def band_power(psd_freqs: np.ndarray, psd: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Integrate a PSD between two frequencies (trapezoid rule)."""
    mask = (psd_freqs >= low_hz) & (psd_freqs <= high_hz)
    if mask.sum() < 2:
        return float(np.sum(psd[mask]))
    return float(np.trapezoid(psd[mask], psd_freqs[mask])) if hasattr(np, "trapezoid") \
        else float(np.trapz(psd[mask], psd_freqs[mask]))


def welch_psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Average Welch PSD across channels of a ``(n_samples, n_channels)`` window."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    nperseg = int(min(x.shape[0], max(16, round(fs))))  # ~1 s segments -> 1 Hz resolution
    freqs, pxx = signal.welch(x, fs=fs, nperseg=nperseg, axis=0)
    return freqs, pxx.mean(axis=1)


def robust_scale(x: np.ndarray) -> float:
    """Median absolute deviation scaled to match a Gaussian SD (outlier-resistant)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))
