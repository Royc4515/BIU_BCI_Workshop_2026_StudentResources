"""Thread-safe real-time 2-channel EEG processing, PSD feature extraction, & LSL engine."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .dsp_eeg import (
    CausalEEGPreprocessor,
    MultiResRingBuffer,
    RollingSpectralAnalyzer,
)
from .lsl_io import LSLInputSource, NeurofeedbackLSLOutlets, SyntheticEEGSource
from .models import (
    NEURO_CONTROL_FEATURES,
    NeuroArtifactEvent,
    NeuroPipelineConfig,
    NeuroSnapshot,
)


class NeurofeedbackEngine:
    """Thread-safe real-time EEG spectral engine, artifact gate, calibrator, & LSL broadcaster."""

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

        # Waveform ring buffers & feature time-series buffers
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

            self._clear_display_buffers_locked()
            self._t_latest = 0.0
            self._last_snapshot = NeuroSnapshot()
            self._last_event = None
            self._control_ema = None
            self._prev_artifact_active = False
            self._cal_feat_samples.clear()
            self._cal_feat_samples_all.clear()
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
            if rebuild_filters:
                self._ch1_pre.rebuild_filters(cfg)
                self._ch2_pre.rebuild_filters(cfg)
            else:
                self._ch1_pre.cfg = cfg
                self._ch2_pre.cfg = cfg
            if self._last_feature_map:
                ctrl_val = self._compute_control_norm_locked(self._last_feature_map, artifact_active=False)
                self._last_snapshot.neurofeedback_norm = ctrl_val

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

        self.cfg.control.cal_feature_stats = ctrl_stats
        cmin, cmax = self.cfg.control.recompute_cal_bounds()
        n_pure = len(next(iter(self._cal_feat_samples.values()), []))
        self._cal_summary = (
            f"Calibrated over {n_pure if n_pure else n_clean} windows "
            f"[{cmin:.3f} .. {cmax:.3f}]"
        )
        self.calibration_version += 1

    def _compute_control_norm_locked(self, feat_map: dict[str, float], *, artifact_active: bool) -> float:
        ctrl = self.cfg.control
        if artifact_active and self.cfg.hold_control_on_artifact and self._control_ema is not None:
            return float(np.clip(self._control_ema, 0.0, 1.0))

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

            self._spec.append_chunk(c1_arr if has_c1 else np.empty(0), c2_arr if has_c2 else None)
            res = self._spec.compute(
                has_ch1=has_c1,
                has_ch2=has_c2,
                combine_mode=self.cfg.channel_combine_mode,
                artifact_ptp_uv=self.cfg.artifact_ptp_uv,
                artifact_emg_ratio=self.cfg.artifact_emg_ratio,
            )

            art_now = bool(res["artifact"])
            if art_now != self._prev_artifact_active:
                self._prev_artifact_active = art_now
                ev = NeuroArtifactEvent(
                    kind=res["artifact_kind"] if art_now else "SIGNAL_RECOVERED",
                    time_s=float(t_rel[-1]),
                    lsl_time=float(lsl_t[-1]),
                    channel="Ch1/Ch2",
                    value=float(res["max_ptp"]),
                    threshold=float(self.cfg.artifact_ptp_uv),
                )
                self._last_event = ev
                if self._outlets is not None:
                    self._outlets.push_event(ev)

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
                "alpha_abs": float(band_abs["alpha"]),
                "beta_abs": float(band_abs["beta"]),
                "peak_alpha_hz": float(res["peak_alpha_hz"]),
            }
            if res["ready"]:
                self._last_feature_map = feat_map

            if self._calibrating and res["ready"]:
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

            if self.record_feature_buffers and res["ready"]:
                t_pt = np.array([self._t_latest], dtype=float)
                self._alpha_hist.append_chunk(t_pt, np.array([feat_map["alpha_rel"]]))
                self._beta_hist.append_chunk(t_pt, np.array([feat_map["beta_rel"]]))
                self._theta_hist.append_chunk(t_pt, np.array([feat_map["theta_rel"]]))
                self._ctrl_hist.append_chunk(t_pt, np.array([ctrl_norm]))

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
                signal_quality=float(res["signal_quality"]),
                neurofeedback_norm=ctrl_norm,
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
            else:
                pf = p1 = p2 = pc = ht = ha = hb = hth = hc = empty

            return {
                "t1": t1, "y1": y1, "t2": t2, "y2": y2,
                "psd_f": pf, "psd_1": p1, "psd_2": p2, "psd_c": pc,
                "hist_t": ht, "hist_alpha": ha, "hist_beta": hb, "hist_theta": hth, "hist_ctrl": hc,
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
            payload = {"version": 1, "config": self.cfg.to_dict()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_calibration(self, path: Path) -> NeuroPipelineConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        with self._lock:
            if "config" in data:
                self.cfg = NeuroPipelineConfig.from_dict(data["config"])
                self.update_config(self.cfg, rebuild_filters=True)
            self._cal_summary = "Loaded saved neurofeedback config & calibration."
            self.calibration_version += 1
            return self.cfg
