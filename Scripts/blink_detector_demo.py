"""Standalone Interactive Eye-Blink Detector Demonstration Script (Classroom & Offline Analysis).

Walks students visually through the two-stage pipeline behind real-time blink artifact detection:
  Stage 1: EOG Bandpass Filter (default 0.5-6.0 Hz) -> isolates slow frontal blink pulses from
           high-frequency jaw EMG bursts and slow DC baseline drift.
  Stage 2: Morphology & Template Gate -> measures amplitude, polarity, half-height duration
           (default 80-650 ms), edge slope (uV/s), and canonical blink template correlation (r)
           to reject sharp 15 ms electrode pops while catching real single & double blinks.

Usage:
    python blink_detector_demo.py
    python blink_detector_demo.py --file path/to/recording.csv
    python blink_detector_demo.py --headless-export path/to/out_dir
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from neurofeedback.detectors_conceptual import BlinkCandidate, detect_blinks_offline
from neurofeedback.models import BlinkDetectorConfig

pg.setConfigOptions(antialias=False)


def generate_blink_teaching_scenario(
    fs: float = 200.0,
    duration_s: float = 30.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a 30 s frontal EEG teaching signal with known blinks + non-blink confounds."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs

    # Pink-ish 1/f background + mild 10 Hz Alpha
    white = rng.normal(0.0, 1.0, n)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    scale = 1.0 / np.maximum(freqs, 0.5) ** 0.8
    scale[0] = 0.0
    bg = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    bg = (bg / np.std(bg)) * 9.0 + 6.0 * np.sin(2.0 * np.pi * 10.2 * t)

    # Add realistic slow drift (< 0.1 Hz) and 50 Hz mains hum so raw-amplitude fails
    drift = 32.0 * np.sin(2.0 * np.pi * 0.08 * t + 0.3) + 18.0
    hum = 16.0 * np.sin(2.0 * np.pi * 50.0 * t)
    sig = bg + drift + hum

    # 5 Ground-truth blinks (4 isolated + 1 realistic double blink pair)
    true_blinks_t = [3.5, 9.2, 16.0, 16.75, 25.2]
    for bt in true_blinks_t:
        pulse = 175.0 * np.exp(-(((t - bt) / 0.115) ** 2)) - 42.0 * np.exp(-(((t - (bt + 0.24)) / 0.16) ** 2))
        sig += pulse

    # Confound 1: Sharp 18 ms electrode pop spike at t = 6.2 s (+170 uV raw, fails duration/corr)
    pop_t = 6.2
    sig += 170.0 * np.exp(-(((t - pop_t) / 0.008) ** 2))

    # Confound 2: Jaw-clench EMG burst at t = 20.0-22.5 s (28-60 Hz, +/-125 uV raw, killed by 0.5-6 Hz EOG BP)
    from scipy import signal as sp_sig
    emg_sos = sp_sig.butter(3, [28.0 / (0.5 * fs), min(60.0, 0.48 * fs) / (0.5 * fs)], btype="bandpass", output="sos")
    emg = sp_sig.sosfiltfilt(emg_sos, rng.normal(0.0, 1.0, n))
    emg = emg / np.std(emg) * 42.0
    emg_mask = (t >= 20.0) & (t <= 22.5)
    env = np.zeros(n)
    env[emg_mask] = np.hanning(int(np.sum(emg_mask)))
    sig += emg * env

    annotations = [
        (3.5, "True Blink #1"),
        (6.2, "Electrode Pop (18ms)"),
        (9.2, "True Blink #2"),
        (16.0, "Double Blink A"),
        (16.75, "Double Blink B"),
        (21.2, "Jaw EMG Burst (28-60 Hz)"),
        (25.2, "True Blink #5"),
    ]
    return {
        "t": t,
        "raw": sig,
        "fs": float(fs),
        "true_blinks_t": true_blinks_t,
        "annotations": annotations,
        "label": "Built-in Teaching Scenario (5 Blinks + Electrode Pop + Jaw EMG + 50 Hz)",
    }


def load_recording_for_blink_demo(path: Path) -> dict[str, Any]:
    """Load channel 0 from CSV or XDF cleanly using signal_analyzer's loader."""
    from signal_analyzer.io_loader import load_csv, load_xdf

    p = Path(path)
    rec = load_xdf(p) if p.suffix.lower() == ".xdf" else load_csv(p)
    sig = rec.raw_data[:, 0]
    t = rec.time_s - rec.time_s[0]
    return {
        "t": t,
        "raw": sig,
        "fs": float(rec.sample_rate),
        "true_blinks_t": [],
        "annotations": [],
        "label": f"{p.name} ({rec.channel_names[0]} @ {rec.sample_rate:.1f} Hz)",
    }


def score_detections(
    true_blinks_t: list[float],
    accepted: list[BlinkCandidate],
    tol_s: float = 0.25,
) -> dict[str, Any]:
    """Compute TP / FP / Missed / Precision / Recall when ground-truth timestamps exist."""
    if not true_blinks_t:
        return {"has_truth": False, "tp": len(accepted), "fp": 0, "missed": 0, "precision": 1.0, "recall": 1.0}

    matched_det: set[int] = set()
    tp = 0
    for tt in true_blinks_t:
        best_i = None
        best_err = tol_s
        for idx, c in enumerate(accepted):
            if idx in matched_det:
                continue
            err = abs(c.time_s - tt)
            if err <= best_err:
                best_err = err
                best_i = idx
        if best_i is not None:
            matched_det.add(best_i)
            tp += 1

    fp = len(accepted) - tp
    missed = len(true_blinks_t) - tp
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + missed)
    return {"has_truth": True, "tp": tp, "fp": fp, "missed": missed, "precision": prec, "recall": rec}


class BlinkDetectorDemoWindow(QMainWindow):
    """Interactive 3-stage visualizer for teaching blink detection features and false-positive rejection."""

    def __init__(self, scenario: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BCI Workshop — Interactive Eye-Blink Detector Demonstration")
        self.resize(1380, 860)
        self._data = scenario
        self._cfg = BlinkDetectorConfig()
        self._span_regions: list[Any] = []

        self._build_ui()
        self._run_detection_and_render()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # Left 3 Synchronized Plots
        left = QVBoxLayout()
        left.setSpacing(6)

        top_info = QHBoxLayout()
        self.lbl_source = QLabel(f"Source: {self._data['label']}")
        self.lbl_source.setStyleSheet("font-weight: 700;")
        self.btn_load = QPushButton("Load CSV / XDF...")
        self.btn_load.clicked.connect(self._on_load_file)
        self.btn_builtin = QPushButton("Reset to Built-in Demo")
        self.btn_builtin.clicked.connect(self._on_reset_builtin)
        top_info.addWidget(self.lbl_source, 1)
        top_info.addWidget(self.btn_builtin)
        top_info.addWidget(self.btn_load)
        left.addLayout(top_info)

        self.plot_raw = pg.PlotWidget(background="w")
        self.plot_raw.setTitle("Stage 0 — Raw Frontal EEG (uV) | Green = Accepted Blink Span", color="#111827")
        self.plot_raw.showGrid(x=True, y=True, alpha=0.2)
        self.plot_raw.setLabel("left", "Raw (uV)")
        self.raw_curve = self.plot_raw.plot(pen=pg.mkPen("#374151", width=1.1))
        left.addWidget(self.plot_raw, 1)

        self.plot_eog = pg.PlotWidget(background="w")
        self.plot_eog.setTitle("Stage 1 — EOG Bandpass + Morphology Gate | Dashed = ± Amp Threshold", color="#111827")
        self.plot_eog.showGrid(x=True, y=True, alpha=0.2)
        self.plot_eog.setLabel("left", "EOG BP (uV)")
        self.eog_curve = self.plot_eog.plot(pen=pg.mkPen("#1d4ed8", width=1.5))
        self.thr_pos_line = pg.InfiniteLine(pos=75.0, angle=0, movable=False, pen=pg.mkPen("#dc2626", width=1.2, style=Qt.PenStyle.DashLine))
        self.thr_neg_line = pg.InfiniteLine(pos=-75.0, angle=0, movable=False, pen=pg.mkPen("#dc2626", width=1.2, style=Qt.PenStyle.DashLine))
        self.plot_eog.addItem(self.thr_pos_line)
        self.plot_eog.addItem(self.thr_neg_line)
        self.eog_acc_scatter = pg.ScatterPlotItem(symbol="t", size=12, brush=pg.mkBrush("#059669"), pen=pg.mkPen("#111827"))
        self.eog_rej_scatter = pg.ScatterPlotItem(symbol="x", size=11, brush=pg.mkBrush("#dc2626"), pen=pg.mkPen("#dc2626"))
        self.plot_eog.addItem(self.eog_acc_scatter)
        self.plot_eog.addItem(self.eog_rej_scatter)
        self.plot_eog.setXLink(self.plot_raw)
        left.addWidget(self.plot_eog, 1)

        self.plot_corr = pg.PlotWidget(background="w")
        self.plot_corr.setTitle("Stage 2 — Canonical Blink Template Correlation (r) | Rejects Non-Blink Spikes", color="#111827")
        self.plot_corr.showGrid(x=True, y=True, alpha=0.2)
        self.plot_corr.setLabel("left", "Template r")
        self.plot_corr.setLabel("bottom", "Time (s)")
        self.plot_corr.setYRange(-1.05, 1.05, padding=0.02)
        self.corr_curve = self.plot_corr.plot(pen=pg.mkPen("#7c3aed", width=1.4))
        self.corr_thr_line = pg.InfiniteLine(pos=0.50, angle=0, movable=False, pen=pg.mkPen("#059669", width=1.2, style=Qt.PenStyle.DashLine))
        self.plot_corr.addItem(self.corr_thr_line)
        self.plot_corr.setXLink(self.plot_raw)
        left.addWidget(self.plot_corr, 1)

        root.addLayout(left, 3)

        # Right Parameter & Diagnostic Panel
        right = QVBoxLayout()
        right.setSpacing(8)
        ctrl_box = QGroupBox("Blink Detector Parameters (Live Recompute)")
        form = QFormLayout(ctrl_box)

        bp_row = QHBoxLayout()
        self.spin_bp_lo = self._dspin(self._cfg.bp_low_hz, 0.1, 10.0, 0.1, 1)
        self.spin_bp_hi = self._dspin(self._cfg.bp_high_hz, 1.0, 25.0, 0.5, 1)
        self.spin_bp_lo.valueChanged.connect(self._on_param_changed)
        self.spin_bp_hi.valueChanged.connect(self._on_param_changed)
        bp_row.addWidget(QLabel("Lo:"))
        bp_row.addWidget(self.spin_bp_lo)
        bp_row.addWidget(QLabel("Hi:"))
        bp_row.addWidget(self.spin_bp_hi)
        form.addRow("EOG Bandpass (Hz):", bp_row)

        self.spin_amp = self._dspin(self._cfg.amp_threshold_uv, 10.0, 1000.0, 5.0, 0)
        self.spin_amp.valueChanged.connect(self._on_param_changed)
        form.addRow("Amplitude Min (uV):", self.spin_amp)

        self.pol_combo = QComboBox()
        self.pol_combo.addItem("Both (+/-)", "both")
        self.pol_combo.addItem("Positive Only (+)", "positive")
        self.pol_combo.addItem("Negative Only (-)", "negative")
        self.pol_combo.currentIndexChanged.connect(self._on_param_changed)
        form.addRow("Polarity:", self.pol_combo)

        dur_row = QHBoxLayout()
        self.spin_min_dur = self._dspin(self._cfg.min_duration_ms, 10.0, 500.0, 10.0, 0)
        self.spin_max_dur = self._dspin(self._cfg.max_duration_ms, 100.0, 2000.0, 25.0, 0)
        self.spin_min_dur.valueChanged.connect(self._on_param_changed)
        self.spin_max_dur.valueChanged.connect(self._on_param_changed)
        dur_row.addWidget(QLabel("Min:"))
        dur_row.addWidget(self.spin_min_dur)
        dur_row.addWidget(QLabel("Max:"))
        dur_row.addWidget(self.spin_max_dur)
        form.addRow("Duration (ms):", dur_row)

        self.spin_slope = self._dspin(self._cfg.min_slope_uv_per_s, 0.0, 5000.0, 25.0, 0)
        self.spin_slope.valueChanged.connect(self._on_param_changed)
        form.addRow("Min Slope (uV/s):", self.spin_slope)

        self.spin_corr = self._dspin(self._cfg.template_corr_threshold, 0.0, 0.98, 0.05, 2)
        self.spin_corr.valueChanged.connect(self._on_param_changed)
        form.addRow("Template Corr Min:", self.spin_corr)

        self.spin_refrac = self._dspin(self._cfg.refractory_ms, 50.0, 2000.0, 25.0, 0)
        self.spin_refrac.valueChanged.connect(self._on_param_changed)
        form.addRow("Refractory (ms):", self.spin_refrac)

        self.btn_reset_params = QPushButton("Reset Recommended Defaults")
        self.btn_reset_params.clicked.connect(self._on_reset_defaults)
        form.addRow(self.btn_reset_params)
        right.addWidget(ctrl_box)

        score_box = QGroupBox("Score vs Ground Truth")
        s_lay = QVBoxLayout(score_box)
        self.lbl_score = QLabel("--")
        self.lbl_score.setStyleSheet("font-size: 13px; font-weight: 700;")
        self.lbl_score.setWordWrap(True)
        s_lay.addWidget(self.lbl_score)
        right.addWidget(score_box)

        diag_box = QGroupBox("Candidate Feature Breakdown (Accepted & Rejected)")
        d_lay = QVBoxLayout(diag_box)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["t (s)", "Amp", "Dur ms", "Slope", "Corr", "Verdict"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        d_lay.addWidget(self.table)
        right.addWidget(diag_box, 1)

        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setMinimumWidth(420)
        right_w.setMaximumWidth(500)
        root.addWidget(right_w, 1)

    @staticmethod
    def _dspin(val: float, lo: float, hi: float, step: float, dec: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setValue(float(val))
        return s

    def _on_param_changed(self) -> None:
        self._cfg.bp_low_hz = float(self.spin_bp_lo.value())
        self._cfg.bp_high_hz = max(self._cfg.bp_low_hz + 0.5, float(self.spin_bp_hi.value()))
        self._cfg.amp_threshold_uv = float(self.spin_amp.value())
        self._cfg.polarity = str(self.pol_combo.currentData() or "both")
        self._cfg.min_duration_ms = float(self.spin_min_dur.value())
        self._cfg.max_duration_ms = max(self._cfg.min_duration_ms + 20.0, float(self.spin_max_dur.value()))
        self._cfg.min_slope_uv_per_s = float(self.spin_slope.value())
        self._cfg.template_corr_threshold = float(self.spin_corr.value())
        self._cfg.refractory_ms = float(self.spin_refrac.value())
        self._run_detection_and_render()

    def _on_reset_defaults(self) -> None:
        self._cfg = BlinkDetectorConfig()
        for w, v in (
            (self.spin_bp_lo, self._cfg.bp_low_hz),
            (self.spin_bp_hi, self._cfg.bp_high_hz),
            (self.spin_amp, self._cfg.amp_threshold_uv),
            (self.spin_min_dur, self._cfg.min_duration_ms),
            (self.spin_max_dur, self._cfg.max_duration_ms),
            (self.spin_slope, self._cfg.min_slope_uv_per_s),
            (self.spin_corr, self._cfg.template_corr_threshold),
            (self.spin_refrac, self._cfg.refractory_ms),
        ):
            w.blockSignals(True)
            w.setValue(float(v))
            w.blockSignals(False)
        self.pol_combo.blockSignals(True)
        self.pol_combo.setCurrentIndex(0)
        self.pol_combo.blockSignals(False)
        self._run_detection_and_render()

    def _on_reset_builtin(self) -> None:
        self._data = generate_blink_teaching_scenario()
        self.lbl_source.setText(f"Source: {self._data['label']}")
        self._run_detection_and_render()

    def _on_load_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Load EEG Recording (CSV / XDF)", "", "EEG Files (*.csv *.xdf)")
        if not chosen:
            return
        try:
            self._data = load_recording_for_blink_demo(Path(chosen))
            self.lbl_source.setText(f"Source: {self._data['label']}")
            self._run_detection_and_render()
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))

    def _run_detection_and_render(self) -> None:
        t = self._data["t"]
        raw = self._data["raw"]
        fs = self._data["fs"]

        eog_filt, corr_trace, accepted, rejected = detect_blinks_offline(t, raw, fs, self._cfg)
        self.raw_curve.setData(t, raw)
        self.eog_curve.setData(t, eog_filt)
        self.corr_curve.setData(t, corr_trace)

        self.thr_pos_line.setValue(self._cfg.amp_threshold_uv)
        self.thr_neg_line.setValue(-self._cfg.amp_threshold_uv)
        self.corr_thr_line.setValue(self._cfg.template_corr_threshold)

        for reg in self._span_regions:
            self.plot_raw.removeItem(reg)
        self._span_regions.clear()
        for c in accepted:
            reg = pg.LinearRegionItem([c.time_s - 0.18, c.time_s + 0.25], brush=pg.mkBrush(16, 185, 129, 45), movable=False)
            reg.setZValue(-10)
            self.plot_raw.addItem(reg)
            self._span_regions.append(reg)

        self.eog_acc_scatter.setData(x=[c.time_s for c in accepted], y=[c.amp_uv for c in accepted])
        self.eog_rej_scatter.setData(x=[c.time_s for c in rejected], y=[c.amp_uv for c in rejected])

        sc = score_detections(self._data.get("true_blinks_t", []), accepted)
        if sc["has_truth"]:
            self.lbl_score.setText(
                f"Detected: {len(accepted)} (TP={sc['tp']}, FP={sc['fp']}, Missed={sc['missed']}) | "
                f"Precision={100*sc['precision']:.0f}%, Recall={100*sc['recall']:.0f}%"
            )
        else:
            self.lbl_score.setText(f"Detected Blinks: {len(accepted)} | Rejected Candidates: {len(rejected)}")

        rows = sorted(accepted + rejected, key=lambda c: c.time_s)
        self.table.setRowCount(len(rows))
        for r_i, c in enumerate(rows):
            vals = [
                f"{c.time_s:.2f}",
                f"{c.amp_uv:+.0f}",
                f"{c.duration_ms:.0f}",
                f"{c.slope_uv_per_s:.0f}",
                f"{c.template_corr:+.2f}",
                c.reason,
            ]
            for c_i, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c.accepted:
                    item.setForeground(pg.mkColor("#047857"))
                else:
                    item.setForeground(pg.mkColor("#b91c1c"))
                self.table.setItem(r_i, c_i, item)


def _run_headless_export(out_dir: Path, src_file: Path | None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_recording_for_blink_demo(src_file) if src_file else generate_blink_teaching_scenario()
    cfg = BlinkDetectorConfig()
    eog_filt, corr_trace, accepted, rejected = detect_blinks_offline(data["t"], data["raw"], data["fs"], cfg)
    sc = score_detections(data.get("true_blinks_t", []), accepted)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
    t = data["t"]
    ax1.plot(t, data["raw"], color="#374151", lw=0.9, label="Raw Frontal EEG")
    for c in accepted:
        ax1.axvspan(c.time_s - 0.18, c.time_s + 0.25, color="#10b981", alpha=0.25)
    for tt, lbl in data.get("annotations", []):
        ax1.text(tt, float(np.max(data["raw"])) * 0.92, lbl, fontsize=7.5, rotation=20, ha="center")
    ax1.set_ylabel("Raw (uV)")
    ax1.set_title(f"Blink Detector Pipeline Demo — {data['label']}")
    ax1.grid(alpha=0.25)

    ax2.plot(t, eog_filt, color="#1d4ed8", lw=1.2, label="EOG Bandpass (0.5-6 Hz)")
    ax2.axhline(cfg.amp_threshold_uv, color="#dc2626", ls="--", lw=1.0)
    ax2.axhline(-cfg.amp_threshold_uv, color="#dc2626", ls="--", lw=1.0)
    ax2.scatter([c.time_s for c in accepted], [c.amp_uv for c in accepted], color="#059669", marker="v", s=55, zorder=5, label="Accepted Blink")
    ax2.scatter([c.time_s for c in rejected], [c.amp_uv for c in rejected], color="#dc2626", marker="x", s=55, zorder=5, label="Rejected Candidate")
    ax2.set_ylabel("EOG BP (uV)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(alpha=0.25)

    ax3.plot(t, corr_trace, color="#7c3aed", lw=1.1, label="Canonical Blink Template Corr (r)")
    ax3.axhline(cfg.template_corr_threshold, color="#059669", ls="--", lw=1.0, label=f"Min Corr ({cfg.template_corr_threshold:.2f})")
    ax3.set_ylabel("Template r")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylim(-1.05, 1.05)
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    out_png = out_dir / "blink_detector_demo.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"[Blink Demo] TP={sc['tp']} FP={sc['fp']} Missed={sc['missed']} | Saved {out_png}", flush=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive Eye-Blink Detector Demonstration")
    p.add_argument("--file", type=Path, default=None, help="Optional CSV or XDF recording to inspect.")
    p.add_argument("--headless-export", type=Path, default=None, help="Export static PNG summary without opening GUI.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.headless_export is not None:
        return _run_headless_export(args.headless_export, args.file)

    data = load_recording_for_blink_demo(args.file) if args.file else generate_blink_teaching_scenario()
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    win = BlinkDetectorDemoWindow(data)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
