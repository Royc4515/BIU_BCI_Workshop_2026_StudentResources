"""Thread-safe real-time 2-channel EEG processing, conceptual detectors, ML, & LSL engine."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .detectors_conceptual import (
    AdaptiveERPTemplateDetector,
    ConfigurableBlinkDetector,
    ERDERSDetector,
    SSVEPCCADetector,
    compute_band_asymmetry,
)
from .detectors_ml import LiveClassifierManager
from .dsp_eeg import (
    CausalEEGPreprocessor,
    MultiResRingBuffer,
    RollingSpectralAnalyzer,
)
from .lsl_io import LSLInputSource, NeurofeedbackLSLOutlets, SyntheticEEGSource
from .models import (
    NEURO_CONTROL_FEATURES,
    AsymmetryConfig,
    BlinkDetectorConfig,
    ERDERSConfig,
    ERPTemplateConfig,
    NeuroArtifactEvent,
    NeuroPipelineConfig,
    NeuroSnapshot,
    SSVEPCCAConfig,
)


class NeurofeedbackEngine:
    """Thread-safe real-time EEG spectral, conceptual detector, ML, & LSL broadcast engine."""

    def __init__(self, cfg: NeuroPipelineConfig | None = None) -> None:
        self.cfg: NeuroPipelineConfig = cfg if cfg is not None else NeuroPipelineConfig()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._source: LSLInputSource | SyntheticEEGSource | None = None
        self._outlets: NeurofeedbackLSLOutlets | None = None
        self._fs: float = 200.0
        self._running: bool = False
        self.last_error: str | None = None

        self.ch1_idx: int = 0
        self.ch2_idx: int = 1
        self.record_signal_buffers: bool = True
        self.record_feature_buffers: bool = True
        self.broadcast_lsl: bool = True
        self.total_samples_processed: int = 0
        self._raw_publish_labels: list[str] | None = None

        self._ch1_pre = CausalEEGPreprocessor(self._fs, self.cfg)
        self._ch2_pre = CausalEEGPreprocessor(self._fs, self.cfg)
        self._spec = RollingSpectralAnalyzer(self._fs, self.cfg.psd_window_s)

        # Conceptual detectors & live classifier
        self._blink_det = ConfigurableBlinkDetector(self._fs, self.cfg.blink)
        self._erp_det = AdaptiveERPTemplateDetector(self._fs, self.cfg.erp)
        self._erd_det = ERDERSDetector(self.cfg.erd)
        self._cca_det = SSVEPCCADetector(self._fs, self.cfg.ssvep)
        self._ml_mgr = LiveClassifierManager(self._fs, self.cfg.ml_model_type)

        # Contiguous 2-ch rolling window buffer for CCA & ML classifiers
        self._win_c1: deque[float] = deque()
        self._win_c2: deque[float] = deque()

        # Display buffers
        self._ch1_disp = MultiResRingBuffer(self.cfg.display_window_s, max_points=3000)
        self._ch2_disp = MultiResRingBuffer(self.cfg.display_window_s, max_points=3000)
        self._alpha_hist = MultiResRingBuffer(self.cfg.history_window_s, max_points=1200)
        self._beta_hist = MultiResRingBuffer(self.cfg.history_window_s, max_points=1200)
        self._theta_hist = MultiResRingBuffer(self.cfg.history_window_s, max_points=1200)
        self._ctrl_hist = MultiResRingBuffer(self.cfg.history_window_s, max_points=1200)

        self._calibrating: bool = False
        self._cal_start_t: float | None = None
        self._cal_progress_pct: int = 0
        self._cal_summary: str = ""
        self.calibration_version: int = 0
        self._cal_feat_samples: dict[str, list[float]] = {}
        self._cal_feat_samples_all: dict[str, list[float]] = {}
        self._cal_erd_powers: list[float] = []
        self._cal_eeg_chunks: list[np.ndarray] = []

        self._t_latest: float = 0.0
        self._last_snapshot = NeuroSnapshot()
        self._last_event: NeuroArtifactEvent | None = None
        self._control_ema: float | None = None
        self._prev_artifact_active: bool = False
        self._last_feature_map: dict[str, float] = {}

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def fs(self) -> float:
        with self._lock:
            return self._fs

    def start(
        self,
        source: LSLInputSource | SyntheticEEGSource,
        fs: float,
        ch1_idx: int,
        ch2_idx: int,
        broadcast_lsl: bool = True,
        start_thread: bool = True,
    ) -> None:
        self.stop()
        with self._lock:
            self._source = source
            self._fs = float(fs) if fs > 0 else 200.0
            self.ch1_idx = int(ch1_idx)
            self.ch2_idx = int(ch2_idx)
            self.broadcast_lsl = bool(broadcast_lsl)
            self.last_error = None
            self.total_samples_processed = 0

            self._ch1_pre = CausalEEGPreprocessor(self._fs, self.cfg)
            self._ch2_pre = CausalEEGPreprocessor(self._fs, self.cfg)
            self._spec = RollingSpectralAnalyzer(self._fs, self.cfg.psd_window_s)
            self._blink_det = ConfigurableBlinkDetector(self._fs, self.cfg.blink)
            self._erp_det = AdaptiveERPTemplateDetector(self._fs, self.cfg.erp)
            self._erd_det = ERDERSDetector(self.cfg.erd)
            self._cca_det = SSVEPCCADetector(self._fs, self.cfg.ssvep)
            self._ml_mgr.fs = self._fs

            self._clear_display_buffers_locked()
            self._win_c1.clear()
            self._win_c2.clear()
            self._t_latest = 0.0
            self._last_snapshot = NeuroSnapshot()
            self._last_event = None
            self._control_ema = None
            self._prev_artifact_active = False
            self._cal_feat_samples.clear()
            self._cal_feat_samples_all.clear()
            self._cal_erd_powers.clear()
            self._cal_eeg_chunks.clear()
            self._last_feature_map.clear()
            self._calibrating = False
            self._cal_progress_pct = 0

            self._raw_publish_labels = (
                list(source.channel_labels) if isinstance(source, SyntheticEEGSource) else None
            )
            if self.broadcast_lsl:
                self._outlets = NeurofeedbackLSLOutlets(
                    feature_rate_hz=25.0,
                    sample_rate_hz=self._fs,
                    raw_channel_labels=self._raw_publish_labels,
                )
            else:
                self._outlets = None

            self._stop_event.clear()
            self._running = True
            if start_thread:
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="NeurofeedbackDSPWorker",
                    daemon=True,
                )
                self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            worker = self._worker_thread
            self._worker_thread = None

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)

        with self._lock:
            self._running = False
            self._calibrating = False
            if self._source is not None:
                try:
                    self._source.close()
                finally:
                    self._source = None
            if self._outlets is not None:
                try:
                    self._outlets.close()
                finally:
                    self._outlets = None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step_once()
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
                    self._running = False
                break
            self._stop_event.wait(0.01)

    def _clear_display_buffers_locked(self) -> None:
        self._ch1_disp.clear()
        self._ch2_disp.clear()
        self._alpha_hist.clear()
        self._beta_hist.clear()
        self._theta_hist.clear()
        self._ctrl_hist.clear()

    def set_display_recording(self, signals: bool, features: bool) -> None:
        with self._lock:
            new_sig = bool(signals)
            new_feat = bool(features)
            if new_sig and not self.record_signal_buffers:
                self._ch1_disp.clear()
                self._ch2_disp.clear()
            if new_feat and not self.record_feature_buffers:
                self._alpha_hist.clear()
                self._beta_hist.clear()
                self._theta_hist.clear()
                self._ctrl_hist.clear()
            self.record_signal_buffers = new_sig
            self.record_feature_buffers = new_feat

    def set_broadcast_lsl(self, enabled: bool) -> None:
        with self._lock:
            self.broadcast_lsl = bool(enabled)
            if self._running:
                if self.broadcast_lsl and self._outlets is None:
                    self._outlets = NeurofeedbackLSLOutlets(
                        feature_rate_hz=25.0,
                        sample_rate_hz=self._fs,
                        raw_channel_labels=self._raw_publish_labels,
                    )
                elif not self.broadcast_lsl and self._outlets is not None:
                    self._outlets.close()
                    self._outlets = None

    def set_channels(self, ch1_idx: int, ch2_idx: int) -> None:
        with self._lock:
            self.ch1_idx = int(ch1_idx)
            self.ch2_idx = int(ch2_idx)
            self._ch1_pre.reset()
            self._ch2_pre.reset()
            self._spec.clear()
            self._blink_det.reset()
            self._erp_det.reset_state()
            self._win_c1.clear()
            self._win_c2.clear()
            self._clear_display_buffers_locked()

    def update_config(self, cfg: NeuroPipelineConfig, *, rebuild_filters: bool = False) -> None:
        with self._lock:
            self.cfg = cfg
            self._ch1_disp.set_window(cfg.display_window_s)
            self._ch2_disp.set_window(cfg.display_window_s)
            self._alpha_hist.set_window(cfg.history_window_s)
            self._beta_hist.set_window(cfg.history_window_s)
            self._theta_hist.set_window(cfg.history_window_s)
            self._ctrl_hist.set_window(cfg.history_window_s)
            self._spec.set_window(cfg.psd_window_s)
            self._blink_det.update_config(cfg.blink)
            self._erd_det.cfg = cfg.erd
            self._cca_det.cfg = cfg.ssvep
            self._ml_mgr.set_model_type(cfg.ml_model_type)
            if rebuild_filters:
                self._ch1_pre.rebuild_filters(cfg)
                self._ch2_pre.rebuild_filters(cfg)
            else:
                self._ch1_pre.cfg = cfg
                self._ch2_pre.cfg = cfg
            if self._last_feature_map:
                ctrl_val = self._compute_control_norm_locked(self._last_feature_map, artifact_active=False)
                self._last_snapshot.neurofeedback_norm = ctrl_val

    def update_blink_config(self, blink_cfg: BlinkDetectorConfig) -> None:
        with self._lock:
            self.cfg.blink = blink_cfg
            self.cfg.artifact_ptp_uv = float(blink_cfg.amp_threshold_uv)
            self.cfg.artifact_emg_ratio = float(blink_cfg.emg_ratio_threshold)
            self.cfg.hold_control_on_artifact = blink_cfg.action == "freeze"
            self._blink_det.update_config(blink_cfg)

    def update_erp_config(self, erp_cfg: ERPTemplateConfig, *, preserve_adapted: bool = False) -> None:
        with self._lock:
            self.cfg.erp = erp_cfg
            self._erp_det.rebuild_template(erp_cfg, preserve_adapted=preserve_adapted)

    def reset_erp_to_prior(self) -> None:
        with self._lock:
            self._erp_det.reset_to_prior()

    def get_erp_templates(self) -> tuple[np.ndarray, np.ndarray, int]:
        with self._lock:
            return (
                self._erp_det.grid_ms.copy(),
                self._erp_det.active_template.copy(),
                int(self._erp_det.n_adapt_updates),
            )

    def update_erd_config(self, erd_cfg: ERDERSConfig) -> None:
        with self._lock:
            self.cfg.erd = erd_cfg
            self._erd_det.cfg = erd_cfg

    def capture_erd_baseline(self) -> float:
        with self._lock:
            pw = max(1e-6, float(self._erd_det.last_power))
            self._erd_det.set_baseline(pw)
            self.cfg.erd.baseline_power = pw
            return pw

    def update_asymmetry_config(self, asym_cfg: AsymmetryConfig) -> None:
        with self._lock:
            self.cfg.asymmetry = asym_cfg

    def update_ssvep_config(self, ssvep_cfg: SSVEPCCAConfig) -> None:
        with self._lock:
            self.cfg.ssvep = ssvep_cfg
            self._cca_det.cfg = ssvep_cfg

    def set_ml_model_type(self, model_type: str) -> None:
        with self._lock:
            self.cfg.ml_model_type = str(model_type)
            self._ml_mgr.set_model_type(model_type)

    def _current_ml_window(self) -> np.ndarray:
        n_want = max(64, int(round(self.cfg.ml_window_s * self._fs)))
        if len(self._win_c1) >= n_want and len(self._win_c2) >= n_want:
            a1 = np.asarray(self._win_c1, dtype=float)[-n_want:]
            a2 = np.asarray(self._win_c2, dtype=float)[-n_want:]
        elif len(self._win_c1) >= 32:
            a1 = np.asarray(self._win_c1, dtype=float)
            a2 = np.asarray(self._win_c2, dtype=float) if len(self._win_c2) == len(a1) else a1.copy()
        else:
            a1 = np.zeros(n_want, dtype=float)
            a2 = np.zeros(n_want, dtype=float)
        return np.vstack([a1, a2])

    def add_ml_trial(self, label: int) -> tuple[int, int]:
        with self._lock:
            win = self._current_ml_window()
            return self._ml_mgr.add_trial(win, label)

    def train_ml_classifier(self) -> dict[str, Any]:
        with self._lock:
            return self._ml_mgr.train()

    def clear_ml_trials(self) -> None:
        with self._lock:
            self._ml_mgr.clear_trials()

    def record_ml_eval(self, true_label: int) -> dict[str, Any]:
        with self._lock:
            return self._ml_mgr.record_eval_trial(true_label)

    def reset_ml_eval(self) -> None:
        with self._lock:
            self._ml_mgr.reset_eval()

    def save_ml_weights(self, path: Path) -> Path:
        with self._lock:
            return self._ml_mgr.save_weights(path)

    def load_ml_weights(self, path: Path) -> dict[str, Any]:
        with self._lock:
            st = self._ml_mgr.load_weights(path)
            self.cfg.ml_model_type = self._ml_mgr.model_type
            return st

    def get_ml_status(self) -> dict[str, Any]:
        with self._lock:
            return self._ml_mgr.get_status()

    def get_filter_errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._ch1_pre.filter_errors)

    def start_calibration(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._calibrating = True
            self._cal_start_t = None
            self._cal_progress_pct = 0
            self._cal_feat_samples.clear()
            self._cal_feat_samples_all.clear()
            self._cal_erd_powers.clear()
            self._cal_eeg_chunks.clear()

    def _finish_calibration_locked(self) -> None:
        self._calibrating = False
        self._cal_progress_pct = 100
        ctrl_stats: dict[str, list[float]] = {}
        n_clean = 0
        for key, _ in NEURO_CONTROL_FEATURES:
            vals = self._cal_feat_samples.get(key) or self._cal_feat_samples_all.get(key) or []
            if len(vals) >= 2:
                arr = np.asarray(vals, dtype=float)
                ctrl_stats[key] = [
                    float(np.mean(arr)),
                    float(np.std(arr, ddof=1)),
                    float(np.min(arr)),
                    float(np.max(arr)),
                ]
                n_clean = max(n_clean, len(vals))
            elif len(vals) == 1:
                v = float(vals[0])
                ctrl_stats[key] = [v, 0.0, v, v]
                n_clean = max(n_clean, 1)

        if self._cal_erd_powers:
            self._erd_det.set_baseline(float(np.mean(self._cal_erd_powers)))
            self.cfg.erd.baseline_power = self.cfg.erd.baseline_power or self._erd_det.cfg.baseline_power

        n_erp_cands = 0
        if self._cal_eeg_chunks:
            cal_y = np.concatenate(self._cal_eeg_chunks)
            n_erp_cands = self._erp_det.calibrate_from_signal(cal_y)

        self.cfg.control.cal_feature_stats = ctrl_stats
        cmin, cmax = self.cfg.control.recompute_cal_bounds()
        n_pure = len(next(iter(self._cal_feat_samples.values()), []))
        self._cal_summary = (
            f"Calibrated over {n_pure if n_pure else n_clean} windows "
            f"[{cmin:.3f} .. {cmax:.3f}] | ERP priors={n_erp_cands}"
        )
        self.calibration_version += 1

    def _compute_control_norm_locked(self, feat_map: dict[str, float], *, artifact_active: bool) -> float:
        action = self.cfg.blink.action
        if artifact_active:
            if action == "zero":
                return 0.0
            if action == "freeze" and self._control_ema is not None:
                return float(np.clip(self._control_ema, 0.0, 1.0))

        ctrl = self.cfg.control
        if ctrl.mode == "weighted":
            raw_val = 0.0
            for k, w in ctrl.weights.items():
                wf = float(w)
                if abs(wf) > 1e-12:
                    raw_val += wf * float(feat_map.get(k, 0.0))
        else:
            raw_val = float(feat_map.get(ctrl.primary_feature, 0.0))

        if ctrl.norm_mode == "calibration":
            lo, hi = float(ctrl.cal_min), float(ctrl.cal_max)
        else:
            lo, hi = float(ctrl.manual_min), float(ctrl.manual_max)

        span = hi - lo
        u = 0.5 if abs(span) < 1e-12 else float(np.clip((raw_val - lo) / span, 0.0, 1.0))
        if ctrl.invert:
            u = 1.0 - u

        alpha = float(np.clip(ctrl.smoothing, 0.0, 0.95))
        if self._control_ema is None or alpha <= 1e-6:
            self._control_ema = u
        else:
            self._control_ema = alpha * self._control_ema + (1.0 - alpha) * u
        return float(np.clip(self._control_ema, 0.0, 1.0))

    def step_once(self) -> bool:
        with self._lock:
            if not self._running or self._source is None:
                return False
            t_rel, lsl_t, data = self._source.pull()
            if len(t_rel) == 0:
                return False

            if isinstance(self._source, LSLInputSource) and self._source.nominal_srate <= 0:
                eff = self._source.effective_srate
                if abs(eff - self._fs) > 10.0 and eff >= 40.0:
                    self._fs = eff
                    self._ch1_pre.fs = eff
                    self._ch2_pre.fs = eff
                    self._ch1_pre.rebuild_filters(self.cfg)
                    self._ch2_pre.rebuild_filters(self.cfg)
                    self._spec.fs = eff
                    self._blink_det = ConfigurableBlinkDetector(eff, self.cfg.blink)
                    self._erp_det = AdaptiveERPTemplateDetector(eff, self.cfg.erp)
                    self._cca_det.fs = eff
                    self._ml_mgr.fs = eff

            n_samples = len(t_rel)
            self.total_samples_processed += n_samples
            self._t_latest = float(t_rel[-1])
            n_cols = data.shape[1]

            has_c1 = 0 <= self.ch1_idx < n_cols
            has_c2 = 0 <= self.ch2_idx < n_cols

            if has_c1:
                c1_arr = self._ch1_pre.process_chunk(data[:, self.ch1_idx])
                c1_val = float(c1_arr[-1])
            else:
                c1_arr = np.zeros(n_samples, dtype=float)
                c1_val = 0.0

            if has_c2:
                c2_arr = self._ch2_pre.process_chunk(data[:, self.ch2_idx])
                c2_val = float(c2_arr[-1])
            else:
                c2_arr = np.zeros(n_samples, dtype=float)
                c2_val = 0.0

            if self.record_signal_buffers:
                if has_c1:
                    self._ch1_disp.append_chunk(t_rel, c1_arr)
                if has_c2:
                    self._ch2_disp.append_chunk(t_rel, c2_arr)

            # Rolling multi-channel buffer for CCA and ML
            max_win_samp = max(256, int(round(max(self.cfg.ssvep.window_s, self.cfg.ml_window_s, 2.0) * self._fs)))
            self._win_c1.extend(float(v) for v in (c1_arr if has_c1 else c2_arr))
            self._win_c2.extend(float(v) for v in (c2_arr if has_c2 else c1_arr))
            while len(self._win_c1) > max_win_samp:
                self._win_c1.popleft()
            while len(self._win_c2) > max_win_samp:
                self._win_c2.popleft()

            # 1. Spectral analysis & EMG/flatline gate
            self._spec.append_chunk(c1_arr if has_c1 else np.empty(0), c2_arr if has_c2 else None)
            res = self._spec.compute(
                has_ch1=has_c1,
                has_ch2=has_c2,
                combine_mode=self.cfg.channel_combine_mode,
                artifact_ptp_uv=1e9,  # Handled explicitly by ConfigurableBlinkDetector below
                artifact_emg_ratio=self.cfg.blink.emg_ratio_threshold,
            )

            # 2. Configurable Eye-Blink Detector
            blink_res = self._blink_det.process_chunk(
                t_rel,
                c1_arr if has_c1 else None,
                c2_arr if has_c2 else None,
            )
            blink_bad = bool(blink_res["artifact"])
            for bc in blink_res["new_blinks"]:
                ev_b = NeuroArtifactEvent(
                    kind="ARTIFACT_BLINK",
                    time_s=bc.time_s,
                    lsl_time=float(lsl_t[-1]),
                    channel="EOG/Frontal",
                    value=float(bc.amp_uv),
                    threshold=float(self.cfg.blink.amp_threshold_uv),
                    extra={"dur_ms": round(bc.duration_ms, 1), "corr": round(bc.template_corr, 3)},
                )
                self._last_event = ev_b
                if self._outlets is not None:
                    self._outlets.push_event(ev_b)

            emg_bad = bool(res["emg_ratio"] > self.cfg.blink.emg_ratio_threshold)
            art_now = bool(blink_bad or emg_bad or (res["ready"] and res["signal_quality"] <= 0.05))
            if art_now != self._prev_artifact_active:
                self._prev_artifact_active = art_now
                if art_now and not blink_bad and emg_bad:
                    ev = NeuroArtifactEvent(
                        kind="ARTIFACT_EMG",
                        time_s=float(t_rel[-1]),
                        lsl_time=float(lsl_t[-1]),
                        channel="Ch1/Ch2",
                        value=float(res["emg_ratio"]),
                        threshold=float(self.cfg.blink.emg_ratio_threshold),
                    )
                    self._last_event = ev
                    if self._outlets is not None:
                        self._outlets.push_event(ev)
                elif not art_now:
                    ev = NeuroArtifactEvent(
                        kind="SIGNAL_RECOVERED",
                        time_s=float(t_rel[-1]),
                        lsl_time=float(lsl_t[-1]),
                        channel="Ch1/Ch2",
                        value=float(res["signal_quality"]),
                        threshold=0.0,
                    )
                    self._last_event = ev
                    if self._outlets is not None:
                        self._outlets.push_event(ev)

            # 3. Conceptual Detectors: ERP Template, ERD/ERS, Configurable Asymmetry, CCA, ML
            comb_sig = 0.5 * (c1_arr + c2_arr) if (has_c1 and has_c2) else (c1_arr if has_c1 else c2_arr)
            erp_res = self._erp_det.process_chunk(t_rel, comb_sig, artifact_active=art_now)
            for et, eamp, er in erp_res["match_events"]:
                ev_e = NeuroArtifactEvent(
                    kind=f"ERP_MATCH:{self.cfg.erp.preset_name}",
                    time_s=float(et),
                    lsl_time=float(lsl_t[-1]),
                    channel=self.cfg.channel_combine_mode,
                    value=float(eamp),
                    threshold=float(self.cfg.erp.corr_threshold),
                    extra={"corr": round(float(er), 3)},
                )
                self._last_event = ev_e
                if self._outlets is not None:
                    self._outlets.push_event(ev_e)

            freqs, p1, p2, pc = self._spec.get_psd_curves()
            erd_pow, erd_pct, erd_str = self._erd_det.compute_from_psd(freqs, pc)
            band_asym = compute_band_asymmetry(freqs, p1, p2, self.cfg.asymmetry)

            cca_n = max(32, int(round(self.cfg.ssvep.window_s * self._fs)))
            if len(self._win_c1) >= min(cca_n, int(self._fs)):
                win_mat = np.column_stack([
                    np.asarray(self._win_c1, dtype=float)[-cca_n:],
                    np.asarray(self._win_c2, dtype=float)[-cca_n:],
                ])
                cca_res = self._cca_det.evaluate(win_mat)
            else:
                cca_res = {"cca_target": 0.0, "cca_max": 0.0, "cca_diff": 0.0, "winner_hz": 0.0}

            ml_win_n = max(64, int(round(self.cfg.ml_window_s * self._fs)))
            if self._ml_mgr._model is not None and len(self._win_c1) >= ml_win_n:
                ml_prob = self._ml_mgr.predict_proba(
                    np.vstack([
                        np.asarray(self._win_c1, dtype=float)[-ml_win_n:],
                        np.asarray(self._win_c2, dtype=float)[-ml_win_n:],
                    ])
                )
            else:
                ml_prob = self._ml_mgr.last_prob

            band_rel = res["band_rel"]
            band_abs = res["band_abs"]
            feat_map = {
                "alpha_rel": float(band_rel["alpha"]),
                "beta_rel": float(band_rel["beta"]),
                "theta_rel": float(band_rel["theta"]),
                "smr_rel": float(band_rel["smr"]),
                "delta_rel": float(band_rel["delta"]),
                "gamma_rel": float(band_rel["gamma"]),
                "alpha_beta_ratio": float(res["alpha_beta_ratio"]),
                "theta_beta_ratio": float(res["theta_beta_ratio"]),
                "engagement_idx": float(res["engagement_idx"]),
                "alpha_asymmetry": float(res["alpha_asymmetry"]),
                "band_asymmetry": float(band_asym),
                "erd_ers_pct": float(erd_pct),
                "erd_desync_strength": float(erd_str),
                "erp_template_corr": float(erp_res["corr"]),
                "ssvep_cca_target": float(cca_res["cca_target"]),
                "ssvep_cca_diff": float(cca_res["cca_diff"]),
                "ml_class1_prob": float(ml_prob),
                "alpha_abs": float(band_abs["alpha"]),
                "beta_abs": float(band_abs["beta"]),
                "peak_alpha_hz": float(res["peak_alpha_hz"]),
            }
            if res["ready"]:
                self._last_feature_map = feat_map

            if self._calibrating:
                self._cal_eeg_chunks.append(comb_sig.copy())
                if res["ready"]:
                    if erd_pow > 0:
                        self._cal_erd_powers.append(float(erd_pow))
                    for fk, fv in feat_map.items():
                        if np.isfinite(fv):
                            self._cal_feat_samples_all.setdefault(fk, []).append(float(fv))
                            if not art_now:
                                self._cal_feat_samples.setdefault(fk, []).append(float(fv))
                    if self._cal_start_t is None:
                        self._cal_start_t = float(t_rel[0])
                    elapsed_cal = self._t_latest - self._cal_start_t
                    self._cal_progress_pct = int(
                        min(100.0, max(0.0, 100.0 * elapsed_cal / max(1.0, self.cfg.calibration_duration_s)))
                    )
                    if elapsed_cal >= self.cfg.calibration_duration_s:
                        self._finish_calibration_locked()

            ctrl_norm = self._compute_control_norm_locked(feat_map, artifact_active=art_now)
            blink_rate = self._blink_det.rolling_rate_per_min(self._t_latest)

            if self.record_feature_buffers and res["ready"]:
                t_pt = np.array([self._t_latest], dtype=float)
                self._alpha_hist.append_chunk(t_pt, np.array([feat_map["alpha_rel"]]))
                self._beta_hist.append_chunk(t_pt, np.array([feat_map["beta_rel"]]))
                self._theta_hist.append_chunk(t_pt, np.array([feat_map["theta_rel"]]))
                self._ctrl_hist.append_chunk(t_pt, np.array([ctrl_norm]))

            q_val = 0.0 if blink_bad else float(res["signal_quality"])
            self._last_snapshot = NeuroSnapshot(
                eeg_ch1=c1_val,
                eeg_ch2=c2_val,
                delta_rel=feat_map["delta_rel"],
                theta_rel=feat_map["theta_rel"],
                alpha_rel=feat_map["alpha_rel"],
                smr_rel=feat_map["smr_rel"],
                beta_rel=feat_map["beta_rel"],
                gamma_rel=feat_map["gamma_rel"],
                alpha_beta_ratio=feat_map["alpha_beta_ratio"],
                theta_beta_ratio=feat_map["theta_beta_ratio"],
                engagement_idx=feat_map["engagement_idx"],
                alpha_asymmetry=feat_map["alpha_asymmetry"],
                peak_alpha_hz=feat_map["peak_alpha_hz"],
                artifact_flag=1.0 if art_now else 0.0,
                signal_quality=q_val,
                neurofeedback_norm=ctrl_norm,
                band_asymmetry=band_asym,
                erd_ers_pct=erd_pct,
                erd_desync_strength=erd_str,
                erp_template_corr=float(erp_res["corr"]),
                ssvep_cca_target=float(cca_res["cca_target"]),
                ssvep_cca_diff=float(cca_res["cca_diff"]),
                ssvep_cca_max=float(cca_res["cca_max"]),
                ssvep_winner_hz=float(cca_res["winner_hz"]),
                ml_class1_prob=float(ml_prob),
                blink_count=int(self._blink_det.blink_count),
                blink_rate_per_min=float(blink_rate),
                last_blink_corr=float(self._blink_det.last_blink_corr),
                last_blink_dur_ms=float(self._blink_det.last_blink_dur_ms),
                alpha_abs=feat_map["alpha_abs"],
                beta_abs=feat_map["beta_abs"],
            )

            if self._outlets is not None:
                if self._outlets.raw_outlet is not None:
                    self._outlets.push_raw_chunk(data, lsl_t)
                self._outlets.push_filtered_chunk(np.column_stack([c1_arr, c2_arr]), lsl_t)
                self._outlets.push_features(self._last_snapshot, float(lsl_t[-1]))
            return True

    def get_graph_render_data(
        self,
        include_signals: bool = True,
        include_features: bool = True,
    ) -> dict[str, Any]:
        empty = np.empty(0, dtype=float)
        with self._lock:
            if include_signals:
                t1, y1 = self._ch1_disp.get_curve()
                t2, y2 = self._ch2_disp.get_curve()
            else:
                t1 = y1 = t2 = y2 = empty

            if include_features:
                pf, p1, p2, pc = self._spec.get_psd_curves()
                ht, ha = self._alpha_hist.get_curve()
                _, hb = self._beta_hist.get_curve()
                _, hth = self._theta_hist.get_curve()
                _, hc = self._ctrl_hist.get_curve()
                blinks = list(self._blink_det.display_blinks)
                erp_hits = list(self._erp_det.display_matches)
            else:
                pf = p1 = p2 = pc = ht = ha = hb = hth = hc = empty
                blinks = []
                erp_hits = []

            return {
                "t1": t1, "y1": y1, "t2": t2, "y2": y2,
                "psd_f": pf, "psd_1": p1, "psd_2": p2, "psd_c": pc,
                "hist_t": ht, "hist_alpha": ha, "hist_beta": hb, "hist_theta": hth, "hist_ctrl": hc,
                "blinks": blinks,
                "erp_matches": erp_hits,
                "t_latest": self._t_latest,
            }

    def get_feature_render_data(
        self,
    ) -> tuple[NeuroSnapshot, NeuroArtifactEvent | None, float, bool, int, str, int, int]:
        with self._lock:
            return (
                self._last_snapshot,
                self._last_event,
                self._t_latest,
                self._calibrating,
                self._cal_progress_pct,
                self._cal_summary,
                self.calibration_version,
                self.total_samples_processed,
            )

    def save_calibration(self, path: Path) -> Path:
        path = Path(path)
        with self._lock:
            payload = {"version": 2, "config": self.cfg.to_dict()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_calibration(self, path: Path) -> NeuroPipelineConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        with self._lock:
            if "config" in data:
                self.cfg = NeuroPipelineConfig.from_dict(data["config"])
                self.update_config(self.cfg, rebuild_filters=True)
                self._erp_det.rebuild_template(self.cfg.erp, preserve_adapted=False)
            self._cal_summary = "Loaded saved neurofeedback config & calibration."
            self.calibration_version += 1
            return self.cfg
