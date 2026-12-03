"""Conceptual real-time EEG detectors: Blink, Editable/Bayesian ERP, ERD/ERS, CCA, & Asymmetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import PchipInterpolator

from .dsp_eeg import CausalSOSFilter
from .models import (
    AsymmetryConfig,
    BlinkDetectorConfig,
    ERDERSConfig,
    ERPTemplateConfig,
    SSVEPCCAConfig,
)

# ---------------------------------------------------------------------------
# 1. Configurable Eye-Blink Detector (Real-Time + Offline Demo Pipeline)
# ---------------------------------------------------------------------------


def make_canonical_blink_template(fs: float, duration_ms: float = 360.0) -> np.ndarray:
    """Asymmetric physiological blink pulse (fast lid closure + slight overshoot)."""
    n = max(12, int(round(float(duration_ms) * float(fs) / 1000.0)))
    tau = np.linspace(-1.0, 1.8, n, dtype=float)
    raw = np.exp(-((tau / 0.36) ** 2)) - 0.24 * np.exp(-(((tau - 0.80) / 0.45) ** 2))
    raw -= np.mean(raw)
    norm = float(np.linalg.norm(raw))
    return raw / norm if norm > 1e-12 else raw


@dataclass
class BlinkCandidate:
    """Single detected or rejected blink candidate with exact diagnostic measurements."""

    time_s: float
    sample_idx: int
    amp_uv: float
    duration_ms: float
    slope_uv_per_s: float
    template_corr: float
    accepted: bool
    reason: str = "accepted"


def _measure_deflection(
    seg: np.ndarray,
    peak_idx: int,
    fs: float,
    template: np.ndarray,
) -> tuple[float, float, float, float]:
    """Measure peak amplitude, half-height duration (ms), max edge slope (uV/s), & signed template corr."""
    peak_val = float(seg[peak_idx])
    abs_peak = abs(peak_val)
    if abs_peak < 1e-6:
        return 0.0, 0.0, 0.0, 0.0

    sgn = 1.0 if peak_val >= 0 else -1.0
    signed = seg * sgn
    half = 0.45 * abs_peak

    left = peak_idx
    while left > 0 and signed[left - 1] >= half:
        left -= 1
    right = peak_idx
    n = len(seg)
    while right + 1 < n and signed[right + 1] >= half:
        right += 1
    dur_ms = (right - left + 1) * 1000.0 / fs

    # Slope smoothed across ~20 ms step so single-sample jitter doesn't inflate dV/dt
    step = max(1, int(round(0.020 * fs)))
    w0 = max(0, left - step)
    w1 = min(n, right + step + 1)
    win = signed[w0:w1]
    if len(win) > step:
        slope = float(np.max(np.abs(win[step:] - win[:-step])) * (fs / step))
    else:
        slope = 0.0

    # Align canonical template center (index at ~36% of 360ms bell) onto peak_idx
    t_len = len(template)
    peak_off = int(round(t_len * (1.0 / 2.8)))
    a = peak_idx - peak_off
    b = a + t_len
    if a < 0 or b > n:
        pad_pre = max(0, -a)
        pad_post = max(0, b - n)
        slice_sig = seg[max(0, a) : min(n, b)]
        if len(slice_sig) < 6:
            corr = 0.0
        else:
            patch = np.pad(slice_sig, (pad_pre, pad_post), mode="edge")
            p0 = (patch - np.mean(patch)) * sgn
            pnorm = float(np.linalg.norm(p0))
            corr = float(np.dot(p0 / pnorm, template)) if pnorm > 1e-12 else 0.0
    else:
        patch = seg[a:b]
        p0 = (patch - np.mean(patch)) * sgn
        pnorm = float(np.linalg.norm(p0))
        corr = float(np.dot(p0 / pnorm, template)) if pnorm > 1e-12 else 0.0

    return peak_val, float(dur_ms), float(slope), float(np.clip(corr, -1.0, 1.0))


def _evaluate_candidate(
    amp_val: float,
    dur_ms: float,
    slope: float,
    corr: float,
    cfg: BlinkDetectorConfig,
) -> tuple[bool, str]:
    if cfg.polarity == "positive" and amp_val < cfg.amp_threshold_uv:
        return False, "wrong polarity (neg)"
    if cfg.polarity == "negative" and amp_val > -cfg.amp_threshold_uv:
        return False, "wrong polarity (pos)"
    if abs(amp_val) < cfg.amp_threshold_uv:
        return False, f"|amp| {abs(amp_val):.0f} < {cfg.amp_threshold_uv:.0f} uV"
    if dur_ms < cfg.min_duration_ms:
        return False, f"dur {dur_ms:.0f} < {cfg.min_duration_ms:.0f} ms (spike)"
    if dur_ms > cfg.max_duration_ms:
        return False, f"dur {dur_ms:.0f} > {cfg.max_duration_ms:.0f} ms (drift)"
    if slope < cfg.min_slope_uv_per_s:
        return False, f"slope {slope:.0f} < {cfg.min_slope_uv_per_s:.0f} uV/s"
    if corr < cfg.template_corr_threshold:
        return False, f"corr {corr:.2f} < {cfg.template_corr_threshold:.2f}"
    return True, "accepted"


class ConfigurableBlinkDetector:
    """Real-time causal bandpass + morphology + template-matched eye-blink detector."""

    def __init__(self, fs: float, cfg: BlinkDetectorConfig | None = None) -> None:
        self.fs = max(float(fs), 10.0)
        self.cfg = cfg if cfg is not None else BlinkDetectorConfig()
        self._bp1: CausalSOSFilter | None = None
        self._bp2: CausalSOSFilter | None = None
        self._template = make_canonical_blink_template(self.fs)
        self._buf_t: deque[float] = deque()
        self._buf_y: deque[float] = deque()
        self._last_blink_t: float = -1e9
        self._hold_until_t: float = -1e9
        self._in_deflection: bool = False
        self._cand_peak_abs: float = 0.0
        self._cand_peak_t: float = 0.0

        self.blink_count: int = 0
        self.last_blink_corr: float = 0.0
        self.last_blink_dur_ms: float = 0.0
        self.blink_times: deque[float] = deque()
        self.display_blinks: deque[tuple[float, float]] = deque()
        self._rebuild_filters()

    def _rebuild_filters(self) -> None:
        nyq = 0.48 * self.fs
        lo = max(0.1, min(float(self.cfg.bp_low_hz), nyq * 0.7))
        hi = max(lo + 0.5, min(float(self.cfg.bp_high_hz), nyq))
        self._bp1 = CausalSOSFilter(self.fs, "bandpass", (lo, hi), order=2)
        self._bp2 = CausalSOSFilter(self.fs, "bandpass", (lo, hi), order=2)
        self._template = make_canonical_blink_template(self.fs)

    def update_config(self, cfg: BlinkDetectorConfig) -> None:
        need_rebuild = (
            abs(cfg.bp_low_hz - self.cfg.bp_low_hz) > 1e-6
            or abs(cfg.bp_high_hz - self.cfg.bp_high_hz) > 1e-6
        )
        self.cfg = cfg
        if need_rebuild:
            self._rebuild_filters()

    def reset(self) -> None:
        if self._bp1 is not None:
            self._bp1.reset()
        if self._bp2 is not None:
            self._bp2.reset()
        self._buf_t.clear()
        self._buf_y.clear()
        self._last_blink_t = -1e9
        self._hold_until_t = -1e9
        self._in_deflection = False
        self._cand_peak_abs = 0.0
        self.blink_count = 0
        self.last_blink_corr = 0.0
        self.last_blink_dur_ms = 0.0
        self.blink_times.clear()
        self.display_blinks.clear()

    def rolling_rate_per_min(self, t_now: float, window_s: float = 60.0) -> float:
        cutoff = t_now - window_s
        while self.blink_times and self.blink_times[0] < cutoff:
            self.blink_times.popleft()
        if t_now < 5.0:
            return float(len(self.blink_times) * (60.0 / max(t_now, 1.0)))
        denom = min(t_now, window_s)
        return float(len(self.blink_times) * (60.0 / max(denom, 1.0)))

    def process_chunk(
        self,
        t_rel: np.ndarray,
        c1_raw: np.ndarray | None,
        c2_raw: np.ndarray | None,
    ) -> dict[str, Any]:
        """Process raw EEG chunk, returning confirmed blink events & gate status."""
        if len(t_rel) == 0 or not self.cfg.enabled:
            return {"artifact": False, "new_blinks": [], "max_eog_ptp": 0.0}

        if c1_raw is not None and c2_raw is not None and len(c1_raw) == len(c2_raw):
            f1 = self._bp1.process(c1_raw) if self._bp1 is not None else c1_raw
            f2 = self._bp2.process(c2_raw) if self._bp2 is not None else c2_raw
            eog = 0.5 * (f1 + f2)
        elif c1_raw is not None:
            eog = self._bp1.process(c1_raw) if self._bp1 is not None else c1_raw
        elif c2_raw is not None:
            eog = self._bp2.process(c2_raw) if self._bp2 is not None else c2_raw
        else:
            return {"artifact": False, "new_blinks": [], "max_eog_ptp": 0.0}

        self._buf_t.extend(float(v) for v in t_rel)
        self._buf_y.extend(float(v) for v in eog)
        keep_cut = float(t_rel[-1]) - 1.6
        while self._buf_t and self._buf_t[0] < keep_cut:
            self._buf_t.popleft()
            self._buf_y.popleft()

        arr_t = np.asarray(self._buf_t, dtype=float)
        arr_y = np.asarray(self._buf_y, dtype=float)
        new_blinks: list[BlinkCandidate] = []
        thr = float(self.cfg.amp_threshold_uv)
        instant_exceed = False

        for i in range(max(0, len(arr_y) - len(eog)), len(arr_y)):
            ti = float(arr_t[i])
            yi = float(arr_y[i])
            match_pol = (
                (self.cfg.polarity == "positive" and yi >= thr)
                or (self.cfg.polarity == "negative" and yi <= -thr)
                or (self.cfg.polarity == "both" and abs(yi) >= thr)
            )
            if match_pol:
                instant_exceed = True
                if not self._in_deflection:
                    self._in_deflection = True
                    self._cand_peak_abs = abs(yi)
                    self._cand_peak_t = ti
                elif abs(yi) > self._cand_peak_abs:
                    self._cand_peak_abs = abs(yi)
                    self._cand_peak_t = ti
            elif self._in_deflection:
                # Wait until deflection settles below 45% threshold OR 0.45s after peak
                if abs(yi) < 0.45 * thr or (ti - self._cand_peak_t) > 0.45:
                    self._in_deflection = False
                    if (self._cand_peak_t - self._last_blink_t) * 1000.0 >= self.cfg.refractory_ms:
                        pk_idx = int(np.argmin(np.abs(arr_t - self._cand_peak_t)))
                        amp_v, dur_ms, slope, corr = _measure_deflection(arr_y, pk_idx, self.fs, self._template)
                        ok, reason = _evaluate_candidate(amp_v, dur_ms, slope, corr, self.cfg)
                        cand = BlinkCandidate(
                            time_s=float(arr_t[pk_idx]),
                            sample_idx=pk_idx,
                            amp_uv=amp_v,
                            duration_ms=dur_ms,
                            slope_uv_per_s=slope,
                            template_corr=corr,
                            accepted=ok,
                            reason=reason,
                        )
                        if ok:
                            self._last_blink_t = cand.time_s
                            self._hold_until_t = max(self._hold_until_t, float(t_rel[-1]) + self.cfg.hold_pad_ms / 1000.0)
                            self.blink_count += 1
                            self.last_blink_corr = cand.template_corr
                            self.last_blink_dur_ms = cand.duration_ms
                            self.blink_times.append(cand.time_s)
                            self.display_blinks.append((cand.time_s, float(amp_v)))
                            new_blinks.append(cand)

        t_now = float(t_rel[-1])
        disp_cut = t_now - 30.0
        while self.display_blinks and self.display_blinks[0][0] < disp_cut:
            self.display_blinks.popleft()

        recent_n = max(8, int(round(0.3 * self.fs)))
        max_eog_ptp = float(np.ptp(arr_y[-recent_n:])) if len(arr_y) >= 2 else 0.0
        gate_active = bool(instant_exceed or (t_now <= self._hold_until_t))
        return {"artifact": gate_active, "new_blinks": new_blinks, "max_eog_ptp": max_eog_ptp}


def detect_blinks_offline(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    cfg: BlinkDetectorConfig,
) -> tuple[np.ndarray, np.ndarray, list[BlinkCandidate], list[BlinkCandidate]]:
    """Offline diagnostic blink detector returning stage signals, accepted blinks, & rejected candidates."""
    nyq = 0.48 * fs
    lo = max(0.1, min(float(cfg.bp_low_hz), nyq * 0.7))
    hi = max(lo + 0.5, min(float(cfg.bp_high_hz), nyq))
    sos = sp_signal.butter(2, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="bandpass", output="sos")
    eog_filt = sp_signal.sosfiltfilt(sos, np.asarray(sig, dtype=float))

    tmpl = make_canonical_blink_template(fs)
    t_len = len(tmpl)
    corr_trace = np.zeros_like(eog_filt)
    if len(eog_filt) >= t_len:
        # Sliding Pearson-style correlation with canonical blink bell
        win = np.lib.stride_tricks.sliding_window_view(eog_filt, t_len)
        w0 = win - np.mean(win, axis=1, keepdims=True)
        norms = np.linalg.norm(w0, axis=1) + 1e-12
        r_valid = np.dot(w0, tmpl) / norms
        peak_off = int(round(t_len * (1.0 / 2.8)))
        end_idx = min(len(eog_filt), peak_off + len(r_valid))
        corr_trace[peak_off:end_idx] = r_valid[: end_idx - peak_off]

    # Candidate peaks over smoothed |eog_filt|
    dist_n = max(2, int(round((max(50.0, cfg.refractory_ms) / 1000.0) * fs)))
    thr = float(cfg.amp_threshold_uv)
    pos_pks, _ = sp_signal.find_peaks(eog_filt, height=0.5 * thr, distance=dist_n) if cfg.polarity in {"positive", "both"} else (np.empty(0, dtype=int), {})
    neg_pks, _ = sp_signal.find_peaks(-eog_filt, height=0.5 * thr, distance=dist_n) if cfg.polarity in {"negative", "both"} else (np.empty(0, dtype=int), {})
    all_pks = np.unique(np.concatenate([pos_pks, neg_pks]))
    all_pks.sort()

    accepted: list[BlinkCandidate] = []
    rejected: list[BlinkCandidate] = []
    last_acc_t = -1e9
    for pk in all_pks:
        amp_v, dur_ms, slope, corr = _measure_deflection(eog_filt, int(pk), fs, tmpl)
        ok, reason = _evaluate_candidate(amp_v, dur_ms, slope, corr, cfg)
        if ok and ((float(t[pk]) - last_acc_t) * 1000.0 < cfg.refractory_ms):
            ok = False
            reason = f"refractory < {cfg.refractory_ms:.0f} ms"
        cand = BlinkCandidate(
            time_s=float(t[pk]),
            sample_idx=int(pk),
            amp_uv=amp_v,
            duration_ms=dur_ms,
            slope_uv_per_s=slope,
            template_corr=corr,
            accepted=ok,
            reason=reason,
        )
        if ok:
            last_acc_t = cand.time_s
            accepted.append(cand)
        else:
            rejected.append(cand)

    return eog_filt, corr_trace, accepted, rejected


# ---------------------------------------------------------------------------
# 2. Editable Canonical / Custom Vector + Bayesian Adaptive ERP Detector
# ---------------------------------------------------------------------------

CANONICAL_ERP_PRESETS: dict[str, dict[str, Any]] = {
    "P300": {
        "window_ms": 600.0,
        "times_ms": [0.0, 120.0, 210.0, 270.0, 325.0, 390.0, 480.0, 600.0],
        "values": [0.0, -0.05, 0.15, 0.65, 1.00, 0.55, 0.10, 0.0],
        "desc": "Oddball / target positivity peaking around 300–350 ms.",
    },
    "N100": {
        "window_ms": 300.0,
        "times_ms": [0.0, 45.0, 75.0, 100.0, 135.0, 190.0, 250.0, 300.0],
        "values": [0.0, 0.05, -0.55, -1.00, -0.45, 0.25, 0.05, 0.0],
        "desc": "Early auditory/sensory negative component peaking at ~100 ms.",
    },
    "N170": {
        "window_ms": 400.0,
        "times_ms": [0.0, 70.0, 105.0, 140.0, 170.0, 210.0, 270.0, 400.0],
        "values": [0.0, 0.15, 0.35, -0.35, -1.00, -0.25, 0.15, 0.0],
        "desc": "Visual face-selective occipito-temporal P1–N170 complex (~170 ms).",
    },
    "ERN": {
        "window_ms": 400.0,
        "times_ms": [0.0, 35.0, 75.0, 120.0, 180.0, 240.0, 320.0, 400.0],
        "values": [0.0, -0.35, -1.00, -0.25, 0.25, 0.55, 0.15, 0.0],
        "desc": "Error-Related Negativity (~75 ms post-response) followed by Pe positivity (~240 ms).",
    },
    "N400": {
        "window_ms": 700.0,
        "times_ms": [0.0, 150.0, 260.0, 340.0, 400.0, 480.0, 580.0, 700.0],
        "values": [0.0, 0.05, -0.20, -0.70, -1.00, -0.65, -0.20, 0.0],
        "desc": "Semantic incongruity negativity broad peak around 400 ms.",
    },
    "MMN": {
        "window_ms": 400.0,
        "times_ms": [0.0, 80.0, 125.0, 165.0, 215.0, 280.0, 340.0, 400.0],
        "values": [0.0, -0.05, -0.60, -1.00, -0.55, 0.05, 0.0, 0.0],
        "desc": "Mismatch Negativity to deviant stimuli (~150–180 ms).",
    },
    "QRS": {
        "window_ms": 260.0,
        "times_ms": [0.0, 60.0, 95.0, 115.0, 130.0, 145.0, 175.0, 260.0],
        "values": [0.0, 0.05, -0.18, -0.30, 1.00, -0.35, 0.05, 0.0],
        "desc": "Canonical ECG Q-R-S spike template for custom R-peak shape experimentation.",
    },
}


def parse_custom_template_vector(text: str, default_window_ms: float = 400.0) -> tuple[np.ndarray, np.ndarray]:
    """Parse either 1D voltage list OR 2-column (time_ms, voltage) pairs from user text."""
    raw = text.strip()
    if not raw:
        raise ValueError("Template vector text is empty.")

    lines = [ln.strip() for ln in raw.replace(";", "\n").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    times: list[float] = []
    vals: list[float] = []

    has_pairs = any(("," in ln and len([p for p in ln.split(",") if p.strip()]) == 2) or (":" in ln) for ln in lines)
    if len(lines) >= 3 and has_pairs:
        for ln in lines:
            parts = [p.strip() for p in (ln.split(":") if ":" in ln else ln.split(",")) if p.strip()]
            if len(parts) != 2:
                raise ValueError(f"Expected 'time_ms, voltage' pair on line: {ln!r}")
            times.append(float(parts[0]))
            vals.append(float(parts[1]))
    else:
        tokens = raw.replace(",", " ").replace(";", " ").split()
        vals = [float(tok) for tok in tokens]
        if len(vals) < 4:
            raise ValueError("Provide at least 4 voltage points (or 3+ 'time_ms, voltage' pairs).")
        times = np.linspace(0.0, float(default_window_ms), len(vals)).tolist()

    t_arr = np.asarray(times, dtype=float)
    v_arr = np.asarray(vals, dtype=float)
    if len(t_arr) < 3 or not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(v_arr))):
        raise ValueError("Template contains non-finite numbers or fewer than 3 points.")

    order = np.argsort(t_arr)
    t_arr, v_arr = t_arr[order], v_arr[order]
    # Deduplicate identical timestamps gracefully
    unique_t, idx_u = np.unique(t_arr, return_index=True)
    return unique_t, v_arr[idx_u]


def build_erp_prior_template(fs: float, cfg: ERPTemplateConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build `(t_ms_grid, normalized_template)` from preset + custom edits + scaling."""
    fs = max(float(fs), 10.0)
    win_ms = max(60.0, float(cfg.window_ms))

    if cfg.preset_name == "Custom Vector" and len(cfg.custom_times_ms) >= 3 and len(cfg.custom_times_ms) == len(cfg.custom_values):
        ctrl_t = np.asarray(cfg.custom_times_ms, dtype=float)
        ctrl_v = np.asarray(cfg.custom_values, dtype=float)
        win_ms = max(win_ms, float(ctrl_t[-1] - ctrl_t[0]))
    else:
        p = CANONICAL_ERP_PRESETS.get(cfg.preset_name, CANONICAL_ERP_PRESETS["P300"])
        base_w = float(p["window_ms"])
        ctrl_t = np.asarray(p["times_ms"], dtype=float) * (win_ms / base_w)
        ctrl_v = np.asarray(p["values"], dtype=float)

    n_samp = max(12, int(round(win_ms * fs / 1000.0)))
    grid_ms = np.linspace(0.0, win_ms, n_samp, dtype=float)

    # Apply width_scale around midpoint and latency shift
    mid = 0.5 * (ctrl_t[0] + ctrl_t[-1])
    w_scale = max(0.35, min(2.5, float(cfg.width_scale)))
    warped_t = (grid_ms - float(cfg.latency_shift_ms) - mid) / w_scale + mid

    if 3 <= len(ctrl_t) <= 15:
        interp_fn = PchipInterpolator(ctrl_t, ctrl_v, extrapolate=False)
        tmpl = np.nan_to_num(interp_fn(warped_t), nan=0.0)
    else:
        tmpl = np.interp(warped_t, ctrl_t, ctrl_v, left=0.0, right=0.0)

    tmpl = tmpl * (1.0 if int(cfg.polarity) >= 0 else -1.0)
    tmpl = tmpl - np.mean(tmpl)
    norm = float(np.linalg.norm(tmpl))
    if norm > 1e-12:
        tmpl = tmpl / norm
    return grid_ms, tmpl


def format_control_points_text(cfg: ERPTemplateConfig) -> str:
    """Format current preset or custom `(time_ms, voltage)` pairs for the dialog text editor."""
    if cfg.preset_name == "Custom Vector" and len(cfg.custom_times_ms) >= 3 and len(cfg.custom_times_ms) == len(cfg.custom_values):
        ts, vs = cfg.custom_times_ms, cfg.custom_values
    else:
        p = CANONICAL_ERP_PRESETS.get(cfg.preset_name, CANONICAL_ERP_PRESETS["P300"])
        scale = float(cfg.window_ms) / float(p["window_ms"])
        ts = [round(t * scale, 1) for t in p["times_ms"]]
        vs = list(p["values"])
    return "\n".join(f"{t:.1f}, {v:+.3f}" for t, v in zip(ts, vs))


class AdaptiveERPTemplateDetector:
    """Bayesian prior-blended + online-annealed sliding template matcher for ERPs."""

    def __init__(self, fs: float, cfg: ERPTemplateConfig | None = None) -> None:
        self.fs = max(float(fs), 10.0)
        self.cfg = cfg if cfg is not None else ERPTemplateConfig()
        self._bp = CausalSOSFilter(self.fs, "bandpass", (self.cfg.bp_low_hz, self.cfg.bp_high_hz), order=2)
        self.grid_ms, self.prior_template = build_erp_prior_template(self.fs, self.cfg)
        self.active_template = self.prior_template.copy()
        self._buf_t: deque[float] = deque()
        self._buf_y: deque[float] = deque()
        self._last_match_t: float = -1e9
        self.match_count: int = 0
        self.last_corr: float = 0.0
        self.n_adapt_updates: int = 0
        self.display_matches: deque[tuple[float, float]] = deque()

    def rebuild_template(self, cfg: ERPTemplateConfig, *, preserve_adapted: bool = False) -> None:
        bp_changed = (
            abs(cfg.bp_low_hz - self.cfg.bp_low_hz) > 1e-6
            or abs(cfg.bp_high_hz - self.cfg.bp_high_hz) > 1e-6
        )
        self.cfg = cfg
        self.grid_ms, self.prior_template = build_erp_prior_template(self.fs, self.cfg)
        if not preserve_adapted or len(self.active_template) != len(self.prior_template):
            self.active_template = self.prior_template.copy()
            self.n_adapt_updates = 0
        if bp_changed:
            nyq = 0.48 * self.fs
            lo = max(0.1, min(cfg.bp_low_hz, nyq * 0.5))
            hi = max(lo + 1.0, min(cfg.bp_high_hz, nyq))
            self._bp = CausalSOSFilter(self.fs, "bandpass", (lo, hi), order=2)

    def reset_to_prior(self) -> None:
        self.active_template = self.prior_template.copy()
        self.n_adapt_updates = 0

    def reset_state(self) -> None:
        self._bp.reset()
        self._buf_t.clear()
        self._buf_y.clear()
        self._last_match_t = -1e9
        self.match_count = 0
        self.last_corr = 0.0
        self.display_matches.clear()

    def calibrate_from_signal(self, y_signal: np.ndarray) -> int:
        """Bayesian prior + empirical calibration-mean blend over extracted candidate windows."""
        arr = np.asarray(y_signal, dtype=float)
        m = len(self.prior_template)
        if len(arr) < m + 10:
            return 0

        # Slide every ~40 ms across calibration recording for strong template candidates
        step = max(1, int(round(0.04 * self.fs)))
        cands: list[np.ndarray] = []
        min_r = max(0.35, self.cfg.corr_threshold - 0.15)
        for i in range(0, len(arr) - m + 1, step):
            w = arr[i : i + m]
            if np.ptp(w) < self.cfg.amp_min_uv:
                continue
            w0 = w - np.mean(w)
            wn = float(np.linalg.norm(w0))
            if wn <= 1e-12:
                continue
            wu = w0 / wn
            r = float(np.dot(wu, self.prior_template))
            if r >= min_r:
                cands.append(wu)

        if not cands:
            return 0

        subj_mean = np.mean(np.vstack(cands), axis=0)
        subj_mean -= np.mean(subj_mean)
        sn = float(np.linalg.norm(subj_mean))
        if sn <= 1e-12:
            return 0
        subj_mean /= sn

        pw = float(np.clip(self.cfg.prior_weight, 0.0, 1.0))
        blended = pw * self.prior_template + (1.0 - pw) * subj_mean
        blended -= np.mean(blended)
        bn = float(np.linalg.norm(blended))
        if bn > 1e-12:
            self.active_template = blended / bn
            self.n_adapt_updates += len(cands)
        return len(cands)

    def process_chunk(
        self,
        t_rel: np.ndarray,
        eeg_sig: np.ndarray,
        *,
        artifact_active: bool = False,
    ) -> dict[str, Any]:
        """Score latest EEG chunk against active ERP template and optionally adapt online."""
        if len(t_rel) == 0:
            return {"corr": self.last_corr, "matched": False, "match_events": []}

        y_filt = self._bp.process(eeg_sig)
        self._buf_t.extend(float(v) for v in t_rel)
        self._buf_y.extend(float(v) for v in y_filt)

        m = len(self.active_template)
        max_keep = max(m + int(round(0.5 * self.fs)), int(round(2.0 * self.fs)))
        while len(self._buf_y) > max_keep:
            self._buf_t.popleft()
            self._buf_y.popleft()

        if len(self._buf_y) < m:
            return {"corr": 0.0, "matched": False, "match_events": []}

        arr_y = np.asarray(self._buf_y, dtype=float)
        arr_t = np.asarray(self._buf_t, dtype=float)

        # Evaluate trailing frames covering newest chunk
        eval_n = min(len(arr_y) - m + 1, len(t_rel) + 1)
        tail_windows = np.lib.stride_tricks.sliding_window_view(arr_y[-(m + eval_n - 1) :], m)
        w0 = tail_windows - np.mean(tail_windows, axis=1, keepdims=True)
        norms = np.linalg.norm(w0, axis=1)
        corrs = np.where(norms > 1e-12, np.dot(w0, self.active_template) / np.maximum(norms, 1e-12), 0.0)
        ptps = np.ptp(tail_windows, axis=1)

        best_i = int(np.argmax(corrs))
        best_r = float(corrs[best_i])
        latest_r = float(corrs[-1])
        self.last_corr = best_r if best_r >= self.cfg.corr_threshold else latest_r

        match_events: list[tuple[float, float, float]] = []
        matched = False
        if (
            not artifact_active
            and best_r >= self.cfg.corr_threshold
            and ptps[best_i] >= self.cfg.amp_min_uv
        ):
            ev_t = float(arr_t[len(arr_t) - eval_n + best_i])
            if (ev_t - self._last_match_t) >= self.cfg.refractory_s:
                self._last_match_t = ev_t
                self.match_count += 1
                matched = True
                match_events.append((ev_t, float(arr_y[-1]), best_r))
                self.display_matches.append((ev_t, float(np.max(tail_windows[best_i]))))
                if self.cfg.online_adapt and norms[best_i] > 1e-12:
                    lr = float(np.clip(self.cfg.ema_lr, 0.01, 0.40))
                    cand_u = w0[best_i] / norms[best_i]
                    updated = (1.0 - lr) * self.active_template + lr * cand_u
                    updated -= np.mean(updated)
                    un = float(np.linalg.norm(updated))
                    if un > 1e-12:
                        self.active_template = updated / un
                        self.n_adapt_updates += 1

        disp_cut = float(t_rel[-1]) - 30.0
        while self.display_matches and self.display_matches[0][0] < disp_cut:
            self.display_matches.popleft()

        return {"corr": float(self.last_corr), "matched": matched, "match_events": match_events}


# ---------------------------------------------------------------------------
# 3. ERD / ERS Detector, Calibration-Free SSVEP CCA, & Configurable Asymmetry
# ---------------------------------------------------------------------------


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


class ERDERSDetector:
    """Computes Event-Related Desynchronization / Synchronization % vs resting baseline."""

    def __init__(self, cfg: ERDERSConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else ERDERSConfig()
        self.last_power: float = 0.0
        self.last_erd_pct: float = 0.0
        self.last_desync_strength: float = 0.0

    def set_baseline(self, baseline_power: float) -> None:
        self.cfg.baseline_power = max(1e-6, float(baseline_power))

    def compute_from_psd(self, freqs: np.ndarray, psd: np.ndarray) -> tuple[float, float, float]:
        if len(freqs) < 2 or len(psd) != len(freqs):
            return 0.0, 0.0, 0.0
        lo, hi = self.cfg.resolved_bounds()
        m = (freqs >= lo) & (freqs <= hi)
        band_pow = _trapz(psd[m], freqs[m])
        self.last_power = band_pow
        if self.cfg.baseline_power is None or self.cfg.baseline_power <= 1e-9:
            self.last_erd_pct = 0.0
            self.last_desync_strength = 0.0
        else:
            pct = 100.0 * (band_pow - self.cfg.baseline_power) / self.cfg.baseline_power
            self.last_erd_pct = float(np.clip(pct, -100.0, 400.0))
            self.last_desync_strength = float(np.clip(-pct / 100.0, 0.0, 1.0))
        return band_pow, self.last_erd_pct, self.last_desync_strength


def compute_cca_correlation(win_data: np.ndarray, fs: float, stim_hz: float, n_harmonics: int = 2) -> float:
    """Exact pure-NumPy CCA correlation between multi-channel window (N, C) and sine/cos harmonics."""
    n = win_data.shape[0]
    if n < 16 or stim_hz <= 0.1 or stim_hz >= 0.49 * fs:
        return 0.0

    x = win_data - np.mean(win_data, axis=0, keepdims=True)
    # Drop flat columns to keep QR numerically stable
    col_stds = np.std(x, axis=0)
    keep = col_stds > 1e-9
    if not np.any(keep):
        return 0.0
    x = x[:, keep]

    t = np.arange(n, dtype=float) / float(fs)
    cols: list[np.ndarray] = []
    for k in range(1, max(1, int(n_harmonics)) + 1):
        fk = k * float(stim_hz)
        if fk >= 0.49 * fs:
            break
        w = 2.0 * np.pi * fk * t
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    if not cols:
        return 0.0
    y = np.column_stack(cols)
    y = y - np.mean(y, axis=0, keepdims=True)

    qx, _ = np.linalg.qr(x, mode="reduced")
    qy, _ = np.linalg.qr(y, mode="reduced")
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0)) if len(s) > 0 else 0.0


class SSVEPCCADetector:
    """Calibration-free multi-frequency Canonical Correlation Analysis SSVEP detector."""

    def __init__(self, fs: float, cfg: SSVEPCCAConfig | None = None) -> None:
        self.fs = max(float(fs), 10.0)
        self.cfg = cfg if cfg is not None else SSVEPCCAConfig()

    def evaluate(self, win_2ch: np.ndarray) -> dict[str, Any]:
        freqs = self.cfg.stim_freqs_hz or [10.0, 12.0, 15.0]
        scores: dict[float, float] = {
            float(f): compute_cca_correlation(win_2ch, self.fs, float(f), n_harmonics=self.cfg.n_harmonics)
            for f in freqs
        }
        target_f = float(self.cfg.target_freq_hz)
        if target_f not in scores:
            scores[target_f] = compute_cca_correlation(win_2ch, self.fs, target_f, n_harmonics=self.cfg.n_harmonics)

        target_r = scores[target_f]
        others = [v for k, v in scores.items() if abs(k - target_f) > 1e-4]
        best_other = max(others) if others else 0.0
        winner_hz = max(scores.items(), key=lambda kv: kv[1])[0]
        return {
            "cca_target": float(target_r),
            "cca_max": float(max(scores.values())),
            "cca_diff": float(target_r - best_other),
            "winner_hz": float(winner_hz),
            "scores": scores,
        }


def compute_band_asymmetry(
    freqs: np.ndarray,
    psd1: np.ndarray,
    psd2: np.ndarray,
    cfg: AsymmetryConfig,
) -> float:
    """Compute configurable Left vs Right spectral power asymmetry (`ln(P2/P1)` or norm diff)."""
    if len(freqs) < 2 or len(psd1) != len(freqs) or len(psd2) != len(freqs):
        return 0.0
    lo, hi = cfg.resolved_bounds()
    m = (freqs >= lo) & (freqs <= hi)
    p1 = max(1e-9, _trapz(psd1[m], freqs[m]))
    p2 = max(1e-9, _trapz(psd2[m], freqs[m]))
    if cfg.formula == "norm_diff":
        return float((p2 - p1) / (p2 + p1))
    return float(np.log(p2) - np.log(p1))
