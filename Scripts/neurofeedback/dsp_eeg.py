"""Causal real-time EEG filtering, ring buffers, rolling Welch PSD, and artifact gating."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy import signal as sp_signal

from .models import EEG_BANDS, CausalFilterSpec, NeuroPipelineConfig


def default_realtime_filter_params(filter_type: str, fs: float) -> dict[str, Any]:
    """Return Nyquist-safe default parameters for a causal EEG filter stage."""
    nyq = max(float(fs) * 0.5, 1.0)
    lp_def = round(min(45.0, nyq * 0.45), 2)
    hp_def = round(min(1.0, nyq * 0.1), 2)
    bp_lo = round(min(1.0, nyq * 0.05), 2)
    bp_hi = round(min(45.0, nyq * 0.45), 2)
    if bp_lo >= bp_hi:
        bp_lo = round(nyq * 0.05, 2)
        bp_hi = round(nyq * 0.45, 2)
    if filter_type == "lowpass":
        return {"cutoff_hz": lp_def, "order": 4}
    if filter_type == "highpass":
        return {"cutoff_hz": hp_def, "order": 4}
    if filter_type == "bandpass":
        return {"low_hz": bp_lo, "high_hz": bp_hi, "order": 4}
    if filter_type == "bandstop":
        bs_lo = round(min(48.0, nyq * 0.35), 2)
        bs_hi = round(min(52.0, nyq * 0.45), 2)
        if bs_lo >= bs_hi:
            bs_lo = round(nyq * 0.30, 2)
            bs_hi = round(nyq * 0.45, 2)
        return {"low_hz": bs_lo, "high_hz": bs_hi, "order": 4}
    return {"order": 4}


class CausalSOSFilter:
    """Stateful causal Butterworth IIR filter preserving continuity across chunks."""

    def __init__(
        self,
        fs: float,
        btype: str,
        cutoff: float | tuple[float, float],
        order: int = 4,
    ) -> None:
        self.fs = max(float(fs), 1.0)
        self.btype = btype
        self.order = max(1, int(order))
        self.sos: np.ndarray | None = None
        self.zi: np.ndarray | None = None
        self._seeded = False

        nyq = 0.5 * self.fs
        max_f = 0.48 * self.fs
        if isinstance(cutoff, tuple):
            lo = max(1e-4, min(float(cutoff[0]), max_f * 0.95))
            hi = max(lo + 1e-4, min(float(cutoff[1]), max_f))
            if lo < hi < nyq:
                self.sos = sp_signal.butter(self.order, [lo / nyq, hi / nyq], btype=btype, output="sos")
        else:
            fc = float(cutoff)
            if 0.0 < fc < max_f and fc < nyq:
                self.sos = sp_signal.butter(self.order, fc / nyq, btype=btype, output="sos")

        self._zi_template = sp_signal.sosfilt_zi(self.sos) if self.sos is not None else None

    def reset(self) -> None:
        self.zi = None
        self._seeded = False

    def process(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if len(arr) == 0 or self.sos is None or self._zi_template is None:
            return arr.copy()
        if not self._seeded or self.zi is None:
            self.zi = self._zi_template * float(arr[0])
            self._seeded = True
        y, self.zi = sp_signal.sosfilt(self.sos, arr, zi=self.zi)
        return y


def build_causal_filter_chain(
    specs: list[CausalFilterSpec], fs: float
) -> tuple[list[CausalSOSFilter], dict[str, str]]:
    """Build validated stateful CausalSOSFilter chain from ordered specs."""
    nyq = 0.5 * max(float(fs), 1.0)
    chain: list[CausalSOSFilter] = []
    errors: dict[str, str] = {}
    for spec in specs:
        if not spec.enabled:
            continue
        ftype = spec.filter_type
        order = max(1, min(8, int(spec.params.get("order", 4))))
        if ftype in {"lowpass", "highpass"}:
            fc = float(spec.params.get("cutoff_hz", 10.0))
            if fc <= 0.0:
                errors[spec.id] = "Cutoff frequency must be > 0 Hz."
                continue
            if fc >= nyq:
                errors[spec.id] = f"Cutoff ({fc:.2f} Hz) must be < Nyquist ({nyq:.2f} Hz)."
                continue
            filt = CausalSOSFilter(fs, ftype, fc, order=order)
            if filt.sos is None:
                errors[spec.id] = f"Cutoff ({fc:.2f} Hz) exceeds safe limit ({0.48 * fs:.2f} Hz)."
                continue
            chain.append(filt)
        elif ftype in {"bandpass", "bandstop"}:
            lo = float(spec.params.get("low_hz", 1.0))
            hi = float(spec.params.get("high_hz", 45.0))
            if lo <= 0.0 or hi <= 0.0:
                errors[spec.id] = "Frequencies must be > 0 Hz."
                continue
            if lo >= hi:
                errors[spec.id] = "Low cutoff must be less than high cutoff."
                continue
            if hi >= nyq:
                errors[spec.id] = f"High cutoff ({hi:.2f} Hz) must be < Nyquist ({nyq:.2f} Hz)."
                continue
            filt = CausalSOSFilter(fs, ftype, (lo, hi), order=order)
            if filt.sos is None:
                errors[spec.id] = f"High cutoff ({hi:.2f} Hz) exceeds safe limit ({0.48 * fs:.2f} Hz)."
                continue
            chain.append(filt)
        else:
            errors[spec.id] = f"Unsupported filter type: {ftype}"
    return chain, errors


class CausalEEGPreprocessor:
    """Two-mode causal EEG preprocessor (Preprocessed Pass-Through vs Raw Custom Filters)."""

    def __init__(self, fs: float, cfg: NeuroPipelineConfig) -> None:
        self.fs = max(float(fs), 1.0)
        self.cfg = cfg
        self.filter_errors: dict[str, str] = {}
        self._dc_hp = CausalSOSFilter(self.fs, "highpass", 0.35, order=2)
        self._notch = CausalSOSFilter(self.fs, "bandstop", (48.0, 52.0), order=4)
        self._chain: list[CausalSOSFilter] = []
        self.rebuild_filters(cfg)

    def rebuild_filters(self, cfg: NeuroPipelineConfig) -> None:
        self.cfg = cfg
        if cfg.input_already_preprocessed:
            self._chain = []
            self.filter_errors = {}
        else:
            self._chain, self.filter_errors = build_causal_filter_chain(cfg.eeg_filters, self.fs)

    def reset(self) -> None:
        self._dc_hp.reset()
        self._notch.reset()
        for stage in self._chain:
            stage.reset()

    def process_chunk(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if len(arr) == 0:
            return arr.copy()
        y = arr
        if self.cfg.remove_dc_offset:
            y = self._dc_hp.process(y)
        if not self.cfg.input_already_preprocessed:
            if self.cfg.notch_50hz:
                y = self._notch.process(y)
            for stage in self._chain:
                y = stage.process(y)
        return y


class MultiResRingBuffer:
    """Lightweight sliding-window buffer capped for smooth UI plotting."""

    def __init__(self, window_s: float = 15.0, max_points: int = 3000) -> None:
        self.window_s = max(2.0, float(window_s))
        self.max_points = max(400, int(max_points))
        self._t: deque[float] = deque()
        self._y: deque[float] = deque()

    def set_window(self, window_s: float) -> None:
        self.window_s = max(2.0, float(window_s))

    def clear(self) -> None:
        self._t.clear()
        self._y.clear()

    def append_chunk(self, t_arr: np.ndarray, y_arr: np.ndarray) -> None:
        if len(t_arr) == 0:
            return
        self._t.extend(float(v) for v in t_arr)
        self._y.extend(float(v) for v in y_arr)
        cutoff = float(t_arr[-1]) - self.window_s - 0.5
        while self._t and self._t[0] < cutoff:
            self._t.popleft()
            self._y.popleft()

    def get_curve(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._t:
            empty = np.empty(0, dtype=float)
            return empty, empty
        t = np.asarray(self._t, dtype=float)
        y = np.asarray(self._y, dtype=float)
        n = len(t)
        if n > self.max_points:
            step = max(1, n // self.max_points)
            return t[::step], y[::step]
        return t, y


class RollingSpectralAnalyzer:
    """Maintains sliding 2-channel EEG windows, computes Welch PSD, band powers, & artifacts."""

    def __init__(self, fs: float, psd_window_s: float = 2.0) -> None:
        self.fs = max(float(fs), 1.0)
        self.psd_window_s = max(1.0, float(psd_window_s))
        self._buf1: deque[float] = deque()
        self._buf2: deque[float] = deque()
        self._prev_artifact: bool = False
        self._last_freqs: np.ndarray = np.empty(0, dtype=float)
        self._last_psd1: np.ndarray = np.empty(0, dtype=float)
        self._last_psd2: np.ndarray = np.empty(0, dtype=float)
        self._last_psd_comb: np.ndarray = np.empty(0, dtype=float)

    def set_window(self, psd_window_s: float) -> None:
        self.psd_window_s = max(1.0, float(psd_window_s))

    def clear(self) -> None:
        self._buf1.clear()
        self._buf2.clear()
        self._prev_artifact = False
        empty = np.empty(0, dtype=float)
        self._last_freqs = self._last_psd1 = self._last_psd2 = self._last_psd_comb = empty

    def append_chunk(self, y1: np.ndarray, y2: np.ndarray | None) -> None:
        max_len = max(128, int(round(self.psd_window_s * self.fs)))
        if len(y1) > 0:
            self._buf1.extend(float(v) for v in y1)
            while len(self._buf1) > max_len:
                self._buf1.popleft()
        if y2 is not None and len(y2) > 0:
            self._buf2.extend(float(v) for v in y2)
            while len(self._buf2) > max_len:
                self._buf2.popleft()

    @staticmethod
    def _trapz(y: np.ndarray, x: np.ndarray) -> float:
        if len(x) < 2:
            return 0.0
        if hasattr(np, "trapezoid"):
            return float(np.trapezoid(y, x))
        return float(np.trapz(y, x))

    def _compute_channel_psd(self, buf: deque[float]) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(buf, dtype=float)
        n = len(arr)
        if n < 64:
            empty = np.empty(0, dtype=float)
            return empty, empty
        # Use up to 2.0 s Welch segments so resolution is <= 0.5 Hz when window >= 2 s
        nperseg = min(n, max(64, int(round(min(self.psd_window_s, 2.0) * self.fs))))
        noverlap = min(nperseg - 1, nperseg // 2)
        f, p = sp_signal.welch(arr - np.mean(arr), fs=self.fs, window="hann", nperseg=nperseg, noverlap=noverlap)
        return f, p

    def compute(
        self,
        *,
        has_ch1: bool,
        has_ch2: bool,
        combine_mode: str = "mean",
        artifact_ptp_uv: float = 150.0,
        artifact_emg_ratio: float = 0.45,
    ) -> dict[str, Any]:
        """Compute latest spectral features, channel powers, and artifact status."""
        min_ready = max(64, int(round(min(1.0, self.psd_window_s) * self.fs)))
        f1, p1 = self._compute_channel_psd(self._buf1) if has_ch1 and len(self._buf1) >= min_ready else (np.empty(0), np.empty(0))
        f2, p2 = self._compute_channel_psd(self._buf2) if has_ch2 and len(self._buf2) >= min_ready else (np.empty(0), np.empty(0))

        # Artifact check over recent 0.5 s tail so blink lockouts recover rapidly
        recent_n = max(16, int(round(0.5 * self.fs)))
        ptp1 = float(np.ptp(np.asarray(self._buf1)[-recent_n:])) if (has_ch1 and len(self._buf1) >= 4) else 0.0
        ptp2 = float(np.ptp(np.asarray(self._buf2)[-recent_n:])) if (has_ch2 and len(self._buf2) >= 4) else 0.0
        max_ptp = max(ptp1, ptp2)
        blink_bad = max_ptp > float(artifact_ptp_uv)

        if len(f1) > 0 and len(f2) > 0 and len(f1) == len(f2):
            freqs = f1
            if combine_mode == "ch1":
                psd_c = p1
            elif combine_mode == "ch2":
                psd_c = p2
            else:
                psd_c = 0.5 * (p1 + p2)
        elif len(f1) > 0:
            freqs, psd_c = f1, p1
        elif len(f2) > 0:
            freqs, psd_c = f2, p2
        else:
            return {
                "ready": False,
                "artifact": bool(blink_bad),
                "artifact_kind": "ARTIFACT_BLINK" if blink_bad else "",
                "max_ptp": max_ptp,
                "emg_ratio": 0.0,
                "signal_quality": 0.0 if blink_bad else 1.0,
                "band_abs": {b[0]: 0.0 for b in EEG_BANDS},
                "band_rel": {b[0]: 0.0 for b in EEG_BANDS},
                "alpha_beta_ratio": 0.0,
                "theta_beta_ratio": 0.0,
                "engagement_idx": 0.0,
                "alpha_asymmetry": 0.0,
                "peak_alpha_hz": 10.0,
            }

        self._last_freqs = freqs
        self._last_psd1 = p1
        self._last_psd2 = p2
        self._last_psd_comb = psd_c

        tot_mask = (freqs >= 1.0) & (freqs <= 45.0)
        total_pow = max(1e-9, self._trapz(psd_c[tot_mask], freqs[tot_mask]))

        band_abs: dict[str, float] = {}
        band_rel: dict[str, float] = {}
        for bname, blo, bhi in EEG_BANDS:
            bm = (freqs >= blo) & (freqs <= bhi)
            val = self._trapz(psd_c[bm], freqs[bm])
            band_abs[bname] = val
            band_rel[bname] = float(np.clip(val / total_pow, 0.0, 1.0))

        # High-frequency EMG contamination ratio (> 35 Hz up to Nyquist-safe 65 Hz vs 1-45 Hz EEG)
        emg_hi = min(65.0, float(freqs[-1]))
        if emg_hi > 36.0:
            emg_m = (freqs >= 35.0) & (freqs <= emg_hi)
            emg_pow = self._trapz(psd_c[emg_m], freqs[emg_m])
        else:
            emg_pow = band_abs["gamma"]
        emg_ratio = float(emg_pow / max(1e-9, total_pow))
        emg_bad = emg_ratio > float(artifact_emg_ratio)

        flat_bad = (max_ptp < 0.05) and (len(self._buf1) >= min_ready or len(self._buf2) >= min_ready)
        is_bad = bool(blink_bad or emg_bad or flat_bad)
        kind = ""
        if blink_bad:
            kind = "ARTIFACT_BLINK"
        elif emg_bad:
            kind = "ARTIFACT_EMG"
        elif flat_bad:
            kind = "SIGNAL_FLAT"

        # Smooth signal quality score [0, 1]
        q_ptp = max(0.0, 1.0 - max(0.0, (max_ptp - 0.7 * artifact_ptp_uv) / max(1.0, 0.6 * artifact_ptp_uv)))
        q_emg = max(0.0, 1.0 - max(0.0, (emg_ratio - 0.7 * artifact_emg_ratio) / max(0.05, 0.6 * artifact_emg_ratio)))
        quality = 0.0 if flat_bad else float(np.clip(min(q_ptp, q_emg), 0.0, 1.0))

        alpha_r = band_rel["alpha"]
        beta_r = band_rel["beta"]
        theta_r = band_rel["theta"]

        alpha_beta = float(band_abs["alpha"] / max(1e-6, band_abs["beta"]))
        theta_beta = float(band_abs["theta"] / max(1e-6, band_abs["beta"]))
        engagement = float(beta_r / max(1e-4, alpha_r + theta_r))

        if len(p1) > 0 and len(p2) > 0 and len(f1) == len(f2):
            am = (f1 >= 8.0) & (f1 <= 13.0)
            a1 = max(1e-9, self._trapz(p1[am], f1[am]))
            a2 = max(1e-9, self._trapz(p2[am], f2[am]))
            asymmetry = float(np.log(a2) - np.log(a1))
        else:
            asymmetry = 0.0

        pk_m = (freqs >= 7.0) & (freqs <= 14.0)
        if np.any(pk_m):
            f_sub = freqs[pk_m]
            p_sub = psd_c[pk_m]
            peak_alpha_hz = float(f_sub[int(np.argmax(p_sub))])
        else:
            peak_alpha_hz = 10.0

        return {
            "ready": True,
            "artifact": is_bad,
            "artifact_kind": kind,
            "max_ptp": max_ptp,
            "emg_ratio": emg_ratio,
            "signal_quality": quality,
            "band_abs": band_abs,
            "band_rel": band_rel,
            "alpha_beta_ratio": alpha_beta,
            "theta_beta_ratio": theta_beta,
            "engagement_idx": engagement,
            "alpha_asymmetry": asymmetry,
            "peak_alpha_hz": peak_alpha_hz,
        }

    def get_psd_curves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self._last_freqs.copy(),
            self._last_psd1.copy(),
            self._last_psd2.copy(),
            self._last_psd_comb.copy(),
        )
