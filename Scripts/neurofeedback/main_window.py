"""Real-Time 2-Channel EEG Neurofeedback Studio PyQt6 + PyQtGraph main window."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .dsp_eeg import default_realtime_filter_params
from .engine import NeurofeedbackEngine
from .lsl_io import LSLInputSource, SyntheticEEGSource, discover_eeg_lsl_streams
from .models import (
    NEURO_CONTROL_FEATURES,
    REALTIME_FILTER_DISPLAY_NAMES,
    REALTIME_FILTER_TYPES,
    CausalFilterSpec,
    NeuroPipelineConfig,
    default_eeg_filters,
)

pg.setConfigOptions(antialias=False)


class _LiveViewBox(pg.ViewBox):
    """ViewBox distinguishing X zoom (keeps live follow) from X pan (pauses) and Y scale edits."""

    x_zoomed = pyqtSignal(float)
    x_panned = pyqtSignal()
    y_manual_changed = pyqtSignal(float, float)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._programmatic = False

    def wheelEvent(self, ev: Any, axis: int | None = None) -> None:
        super().wheelEvent(ev, axis)
        if self._programmatic:
            return
        vr = self.viewRange()
        if axis in (None, 0):
            self.x_zoomed.emit(max(0.5, float(vr[0][1] - vr[0][0])))
        if axis in (None, 1):
            self.y_manual_changed.emit(float(vr[1][0]), float(vr[1][1]))

    def mouseDragEvent(self, ev: Any, axis: int | None = None) -> None:
        before = self.viewRange()
        super().mouseDragEvent(ev, axis)
        if self._programmatic:
            return
        after = self.viewRange()
        btn = ev.button()
        if btn == Qt.MouseButton.LeftButton:
            x_moved = abs(float(after[0][0]) - float(before[0][0])) > 1e-9 or abs(float(after[0][1]) - float(before[0][1])) > 1e-9
            y_moved = abs(float(after[1][0]) - float(before[1][0])) > 1e-9 or abs(float(after[1][1]) - float(before[1][1])) > 1e-9
            if axis in (None, 0) and x_moved:
                self.x_panned.emit()
            if axis in (None, 1) and y_moved:
                self.y_manual_changed.emit(float(after[1][0]), float(after[1][1]))
        elif btn == Qt.MouseButton.RightButton:
            if axis in (None, 0):
                self.x_zoomed.emit(max(0.5, float(after[0][1] - after[0][0])))
            if axis in (None, 1):
                self.y_manual_changed.emit(float(after[1][0]), float(after[1][1]))


class RealtimeFilterCard(QFrame):
    """Ordered card representing one causal EEG IIR filter stage."""

    changed = pyqtSignal()
    move_up = pyqtSignal(str)
    move_down = pyqtSignal(str)
    removed = pyqtSignal(str)

    def __init__(
        self,
        spec: CausalFilterSpec,
        index: int,
        total: int,
        fs: float,
        error_msg: str | None = None,
        dark_theme: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setObjectName("realtimeFilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(4)
        title = f"{index + 1}. {REALTIME_FILTER_DISPLAY_NAMES.get(spec.filter_type, spec.filter_type)}"
        self.enable_cb = QCheckBox(title)
        self.enable_cb.setChecked(spec.enabled)
        font = self.enable_cb.font()
        font.setBold(True)
        self.enable_cb.setFont(font)
        self.enable_cb.toggled.connect(self._on_enable_toggled)
        header.addWidget(self.enable_cb, 1)

        btn_up = QPushButton("↑")
        btn_up.setFixedSize(24, 22)
        btn_up.setEnabled(index > 0)
        btn_up.clicked.connect(lambda: self.move_up.emit(self.spec.id))

        btn_dn = QPushButton("↓")
        btn_dn.setFixedSize(24, 22)
        btn_dn.setEnabled(index < total - 1)
        btn_dn.clicked.connect(lambda: self.move_down.emit(self.spec.id))

        btn_del = QPushButton("×")
        btn_del.setFixedSize(24, 22)
        btn_del.setStyleSheet("color: #dc2626; font-weight: bold;")
        btn_del.clicked.connect(lambda: self.removed.emit(self.spec.id))

        header.addWidget(btn_up)
        header.addWidget(btn_dn)
        header.addWidget(btn_del)
        root.addLayout(header)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        max_freq = max(1.0, float(fs) * 0.499)
        row = 0
        if spec.filter_type in {"lowpass", "highpass"}:
            grid.addWidget(QLabel("Cutoff (Hz):"), row, 0)
            self.cutoff_spin = self._freq_spin(float(spec.params.get("cutoff_hz", 10.0)), 0.1, max_freq, 0.5)
            self.cutoff_spin.valueChanged.connect(lambda v: self._set_param("cutoff_hz", v))
            grid.addWidget(self.cutoff_spin, row, 1)
            row += 1
        else:
            grid.addWidget(QLabel("Low (Hz):"), row, 0)
            self.low_spin = self._freq_spin(float(spec.params.get("low_hz", 1.0)), 0.1, max_freq, 0.5)
            self.low_spin.valueChanged.connect(lambda v: self._set_param("low_hz", v))
            grid.addWidget(self.low_spin, row, 1)
            row += 1

            grid.addWidget(QLabel("High (Hz):"), row, 0)
            self.high_spin = self._freq_spin(float(spec.params.get("high_hz", 45.0)), 0.1, max_freq, 0.5)
            self.high_spin.valueChanged.connect(lambda v: self._set_param("high_hz", v))
            grid.addWidget(self.high_spin, row, 1)
            row += 1

        grid.addWidget(QLabel("Order:"), row, 0)
        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 8)
        self.order_spin.setValue(int(spec.params.get("order", 4)))
        self.order_spin.valueChanged.connect(lambda v: self._set_param("order", v))
        grid.addWidget(self.order_spin, row, 1)
        root.addLayout(grid)

        self.err_lbl = QLabel("")
        self.err_lbl.setWordWrap(True)
        root.addWidget(self.err_lbl)

        self.apply_theme(dark_theme)
        self.set_error(error_msg)

    @staticmethod
    def _freq_spin(val: float, lo: float, hi: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(2)
        spin.setRange(lo, max(lo + 0.1, hi))
        spin.setSingleStep(step)
        spin.setValue(float(val))
        return spin

    def _on_enable_toggled(self, checked: bool) -> None:
        self.spec.enabled = checked
        self.changed.emit()

    def _set_param(self, key: str, value: Any) -> None:
        self.spec.params[key] = value
        self.changed.emit()

    def set_error(self, error_msg: str | None) -> None:
        self.err_lbl.setText(error_msg or "")
        self.err_lbl.setVisible(bool(error_msg))

    def apply_theme(self, dark: bool) -> None:
        bg, border, fg = ("#26292e", "#3f434a", "#f3f4f6") if dark else ("#f9fafb", "#d1d5db", "#111827")
        err_fg = "#f87171" if dark else "#b91c1c"
        self.setStyleSheet(
            f"#realtimeFilterCard {{ background-color: {bg}; border: 1px solid {border}; border-radius: 6px; }}\n"
            f"#realtimeFilterCard QLabel {{ color: {fg}; background: transparent; }}"
        )
        pal = QPalette(self.enable_cb.palette())
        for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
            pal.setColor(role, QColor(fg))
        self.enable_cb.setPalette(pal)
        self.err_lbl.setStyleSheet(f"color: {err_fg}; font-size: 11px; background: transparent;")


class NeurofeedbackWindow(QMainWindow):
    """Real-time 2-channel EEG viewer, PSD/band analyzer, & LSL neurofeedback broadcaster."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        show_signals: bool = True,
        show_features: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("BCI Workshop — Real-Time 2-Channel Neurofeedback Studio")
        self.resize(1380, 880)

        self._engine = NeurofeedbackEngine(NeuroPipelineConfig())
        self._discovered_streams: list[dict[str, Any]] = []
        self._fs: float = 200.0
        self._last_cal_version: int = 0
        self._last_dir = Path.cwd()
        self._filter_cards: dict[str, RealtimeFilterCard] = {}
        self._active_input_stream_name: str = "SyntheticEEGSignals"
        self._rec_proc: subprocess.Popen[str] | None = None
        self._rec_dir: Path | None = None
        self._rec_stats: dict[str, Any] = {}
        self._rec_reader_thread: threading.Thread | None = None
        self._follow_live_x: bool = True
        self._view_span_x: float = float(self.cfg.display_window_s)
        self._ctrl_weight_spins: dict[str, QDoubleSpinBox] = {}

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_ui_tick)

        self._build_ui(show_signals=show_signals, show_features=show_features)
        self._apply_theme_styles()
        self._refresh_streams(initial=True)
        self._sync_control_ui_from_cfg()
        self._rebuild_filter_cards()
        self._on_vis_toggled()

    @property
    def cfg(self) -> NeuroPipelineConfig:
        return self._engine.cfg

    @cfg.setter
    def cfg(self, value: NeuroPipelineConfig) -> None:
        self._engine.cfg = value

    @property
    def _running(self) -> bool:
        return self._engine.running

    def _build_ui(self, *, show_signals: bool, show_features: bool) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- Top Control Bar ---
        self._top_bar = QFrame()
        self._top_bar.setObjectName("topControlBar")
        top_lay = QVBoxLayout(self._top_bar)
        top_lay.setContentsMargins(10, 8, 10, 8)
        top_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("EEG Stream:"))
        self.stream_combo = QComboBox()
        self.stream_combo.setMinimumWidth(240)
        self.stream_combo.currentIndexChanged.connect(self._on_stream_selected)
        row1.addWidget(self.stream_combo)

        self.refresh_btn = QPushButton("Refresh LSL")
        self.refresh_btn.clicked.connect(lambda: self._refresh_streams(initial=False))
        row1.addWidget(self.refresh_btn)

        row1.addWidget(QLabel("EEG Ch1:"))
        self.ch1_combo = QComboBox()
        self.ch1_combo.currentIndexChanged.connect(self._on_channel_changed)
        row1.addWidget(self.ch1_combo)

        row1.addWidget(QLabel("EEG Ch2:"))
        self.ch2_combo = QComboBox()
        self.ch2_combo.currentIndexChanged.connect(self._on_channel_changed)
        row1.addWidget(self.ch2_combo)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._toggle_start)
        row1.addWidget(self.start_btn)

        self.cal_btn = QPushButton("Calibrate (15s)")
        self.cal_btn.setEnabled(False)
        self.cal_btn.clicked.connect(self.start_calibration)
        row1.addWidget(self.cal_btn)

        self.rec_btn = QPushButton("Record")
        self.rec_btn.setEnabled(False)
        self.rec_btn.clicked.connect(self._toggle_record)
        row1.addWidget(self.rec_btn)

        self.cal_bar = QProgressBar()
        self.cal_bar.setFixedWidth(100)
        self.cal_bar.setVisible(False)
        row1.addWidget(self.cal_bar)

        self.save_cal_btn = QPushButton("Save Cal")
        self.save_cal_btn.clicked.connect(self._on_save_cal_clicked)
        row1.addWidget(self.save_cal_btn)

        self.load_cal_btn = QPushButton("Load Cal")
        self.load_cal_btn.clicked.connect(self._on_load_cal_clicked)
        row1.addWidget(self.load_cal_btn)
        row1.addStretch(1)
        top_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(14)
        self.lsl_out_cb = QCheckBox("Broadcast LSL")
        self.lsl_out_cb.setChecked(True)
        self.lsl_out_cb.toggled.connect(self._on_broadcast_toggled)
        row2.addWidget(self.lsl_out_cb)

        self.cb_show_signals = QCheckBox("Show Signals")
        self.cb_show_signals.setChecked(bool(show_signals))
        self.cb_show_signals.setToolTip("Show live EEG Ch1 & Ch2 waveform plots.")
        self.cb_show_signals.toggled.connect(self._on_vis_toggled)
        row2.addWidget(self.cb_show_signals)

        self.cb_show_features = QCheckBox("Show Features")
        self.cb_show_features.setChecked(bool(show_features))
        self.cb_show_features.setToolTip("Show Live PSD & Band Power / Control history plots (right-side KPIs stay live).")
        self.cb_show_features.toggled.connect(self._on_vis_toggled)
        row2.addWidget(self.cb_show_features)

        self.cb_advanced = QCheckBox("Advanced Filters")
        self.cb_advanced.setChecked(False)
        self.cb_advanced.setToolTip("Show causal EEG filter stack (used when Input Preprocessed is OFF).")
        self.cb_advanced.toggled.connect(self._on_advanced_toggled)
        row2.addWidget(self.cb_advanced)

        self.home_btn = QPushButton("Return to Home")
        self.home_btn.setToolTip("Resume following live time and reset plot Y-scales to Adaptive.")
        self.home_btn.clicked.connect(self.return_to_home)
        row2.addWidget(self.home_btn)
        row2.addStretch(1)
        top_lay.addLayout(row2)
        root.addWidget(self._top_bar)

        # --- Main Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Left Plots Area
        self.left_w = QWidget()
        left_lay = QVBoxLayout(self.left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)

        self.graphs_paused_lbl = QLabel(
            "Both Signal & Feature graph visualization are OFF.\n"
            "Real-time spectral DSP and LSL broadcasting continue in the background."
        )
        self.graphs_paused_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.graphs_paused_lbl.setWordWrap(True)
        self.graphs_paused_lbl.setVisible(False)
        left_lay.addWidget(self.graphs_paused_lbl, 1)

        # Signal Waveform Plot (Ch1 + Ch2)
        self.eeg_ctrl_bar, self.eeg_ymode_combo, self.eeg_ymin_spin, self.eeg_ymax_spin = (
            self._build_yscale_strip("EEG Waveform Y-Scale:", "eeg", -150.0, 150.0)
        )
        left_lay.addWidget(self.eeg_ctrl_bar)

        self.eeg_vb = _LiveViewBox()
        self.eeg_vb.x_zoomed.connect(self._on_x_zoomed)
        self.eeg_vb.x_panned.connect(self._on_x_panned)
        self.eeg_vb.y_manual_changed.connect(lambda lo, hi: self._on_y_manual_changed("eeg", lo, hi))
        self.eeg_plot = pg.PlotWidget(background="w", viewBox=self.eeg_vb)
        self.eeg_plot.setTitle("2-Channel EEG Waveforms (Ch1 = Blue, Ch2 = Green)", color="#1f2937")
        self.eeg_plot.showGrid(x=True, y=True, alpha=0.2)
        self.eeg_plot.setLabel("left", "Amplitude (uV)")
        self.eeg_plot.setLabel("bottom", "Time (s)")
        self.ch1_curve = self.eeg_plot.plot(pen=pg.mkPen("#1d4ed8", width=1.4), name="Ch1")
        self.ch2_curve = self.eeg_plot.plot(pen=pg.mkPen("#059669", width=1.4), name="Ch2")
        left_lay.addWidget(self.eeg_plot, 1)

        # Feature Plots Row: PSD (Left) + Band Power / Control History (Right)
        self.feat_plots_w = QWidget()
        feat_lay = QHBoxLayout(self.feat_plots_w)
        feat_lay.setContentsMargins(0, 0, 0, 0)
        feat_lay.setSpacing(6)

        psd_box = QVBoxLayout()
        psd_box.setSpacing(4)
        self.psd_plot = pg.PlotWidget(background="w")
        self.psd_plot.setTitle("Live Welch PSD (1–45 Hz)", color="#1f2937")
        self.psd_plot.showGrid(x=True, y=True, alpha=0.2)
        self.psd_plot.setLabel("left", "Log Power (dB)")
        self.psd_plot.setLabel("bottom", "Frequency (Hz)")
        self.psd_plot.setXRange(1.0, 45.0, padding=0.02)
        for flo, fhi, col in (
            (1.0, 4.0, (107, 114, 128, 28)),
            (4.0, 8.0, (124, 58, 237, 28)),
            (8.0, 13.0, (16, 185, 129, 36)),
            (13.0, 30.0, (220, 38, 38, 26)),
        ):
            reg = pg.LinearRegionItem([flo, fhi], brush=pg.mkBrush(*col), movable=False)
            reg.setZValue(-10)
            self.psd_plot.addItem(reg)
        self.psd_curve_c = self.psd_plot.plot(pen=pg.mkPen("#111827", width=2.0), name="Combined")
        self.psd_curve_1 = self.psd_plot.plot(pen=pg.mkPen("#1d4ed8", width=1.1, style=Qt.PenStyle.DotLine), name="Ch1")
        self.psd_curve_2 = self.psd_plot.plot(pen=pg.mkPen("#059669", width=1.1, style=Qt.PenStyle.DotLine), name="Ch2")
        self.peak_alpha_line = pg.InfiniteLine(pos=10.0, angle=90, movable=False, pen=pg.mkPen("#059669", width=1.2, style=Qt.PenStyle.DashLine))
        self.psd_plot.addItem(self.peak_alpha_line)
        psd_box.addWidget(self.psd_plot, 1)
        feat_lay.addLayout(psd_box, 1)

        hist_box = QVBoxLayout()
        hist_box.setSpacing(4)
        self.hist_ctrl_bar, self.hist_ymode_combo, self.hist_ymin_spin, self.hist_ymax_spin = (
            self._build_yscale_strip("Band/Control Y:", "hist", 0.0, 1.0)
        )
        hist_box.addWidget(self.hist_ctrl_bar)
        self.hist_vb = _LiveViewBox()
        self.hist_vb.y_manual_changed.connect(lambda lo, hi: self._on_y_manual_changed("hist", lo, hi))
        self.hist_plot = pg.PlotWidget(background="w", viewBox=self.hist_vb)
        self.hist_plot.setTitle("Bands & Control [0–1] (Alpha=Green, Beta=Red, Control=Blue)", color="#1f2937")
        self.hist_plot.showGrid(x=True, y=True, alpha=0.2)
        self.hist_plot.setLabel("left", "Relative / [0-1]")
        self.hist_plot.setLabel("bottom", "Time (s)")
        self.hist_plot.setYRange(0.0, 1.0, padding=0.02)
        self.hist_alpha_curve = self.hist_plot.plot(pen=pg.mkPen("#059669", width=1.7), name="Alpha")
        self.hist_beta_curve = self.hist_plot.plot(pen=pg.mkPen("#dc2626", width=1.5), name="Beta")
        self.hist_theta_curve = self.hist_plot.plot(pen=pg.mkPen("#7c3aed", width=1.2, style=Qt.PenStyle.DashLine), name="Theta")
        self.hist_ctrl_curve = self.hist_plot.plot(pen=pg.mkPen("#2563eb", width=2.2), name="Control [0-1]")
        hist_box.addWidget(self.hist_plot, 1)
        feat_lay.addLayout(hist_box, 1)

        left_lay.addWidget(self.feat_plots_w, 1)
        splitter.addWidget(self.left_w)

        # Right Scrollable Panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(470)
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(6, 0, 6, 6)
        right_lay.setSpacing(10)
        scroll.setWidget(right_w)

        # KPI Summary (Always Visible)
        self.kpi_box = QGroupBox("Live Neurofeedback Metrics")
        kpi_grid = QGridLayout(self.kpi_box)
        self.lbl_alpha = self._kpi_label("-- %")
        self.lbl_beta = self._kpi_label("-- %")
        self.lbl_theta = self._kpi_label("-- %")
        self.lbl_engage = self._kpi_label("--")
        self.lbl_ab_ratio = self._kpi_label("--")
        self.lbl_peak_hz = self._kpi_label("-- Hz")
        self.lbl_quality = self._kpi_label("READY")

        kpi_grid.addWidget(QLabel("Alpha (8–13 Hz):"), 0, 0)
        kpi_grid.addWidget(self.lbl_alpha, 0, 1)
        kpi_grid.addWidget(QLabel("Beta (13–30 Hz):"), 1, 0)
        kpi_grid.addWidget(self.lbl_beta, 1, 1)
        kpi_grid.addWidget(QLabel("Theta (4–8 Hz):"), 2, 0)
        kpi_grid.addWidget(self.lbl_theta, 2, 1)
        kpi_grid.addWidget(QLabel("Engagement B/(A+T):"), 3, 0)
        kpi_grid.addWidget(self.lbl_engage, 3, 1)
        kpi_grid.addWidget(QLabel("Alpha / Beta:"), 4, 0)
        kpi_grid.addWidget(self.lbl_ab_ratio, 4, 1)
        kpi_grid.addWidget(QLabel("Peak Alpha Freq:"), 5, 0)
        kpi_grid.addWidget(self.lbl_peak_hz, 5, 1)
        kpi_grid.addWidget(QLabel("Signal Gate:"), 6, 0)
        kpi_grid.addWidget(self.lbl_quality, 6, 1)
        right_lay.addWidget(self.kpi_box)

        # Normalized Neurofeedback Control Output [0-1]
        self.ctrl_box = QGroupBox("Neurofeedback Control Output [0–1]")
        ctrl_lay = QVBoxLayout(self.ctrl_box)
        ctrl_lay.setSpacing(6)

        val_row = QHBoxLayout()
        self.ctrl_bar = QProgressBar()
        self.ctrl_bar.setRange(0, 1000)
        self.ctrl_bar.setTextVisible(False)
        self.ctrl_bar.setFixedHeight(14)
        self.lbl_ctrl_val = self._kpi_label("0.00")
        val_row.addWidget(self.ctrl_bar, 1)
        val_row.addWidget(self.lbl_ctrl_val)
        ctrl_lay.addLayout(val_row)

        ctrl_form = QFormLayout()
        ctrl_form.setSpacing(5)
        self.ctrl_source_combo = QComboBox()
        for key, label in NEURO_CONTROL_FEATURES:
            self.ctrl_source_combo.addItem(label, key)
        self.ctrl_source_combo.addItem("Weighted Combination", "__weighted__")
        self.ctrl_source_combo.currentIndexChanged.connect(self._on_control_cfg_changed)
        ctrl_form.addRow("Source:", self.ctrl_source_combo)

        self.ctrl_weights_widget = QWidget()
        w_grid = QGridLayout(self.ctrl_weights_widget)
        w_grid.setContentsMargins(0, 0, 0, 0)
        w_grid.setSpacing(4)
        for idx, (fkey, flabel) in enumerate(NEURO_CONTROL_FEATURES[:8]):
            sp = self._dspin(self.cfg.control.weights.get(fkey, 0.0), -10.0, 10.0, 0.1, 2)
            sp.valueChanged.connect(self._on_control_cfg_changed)
            self._ctrl_weight_spins[fkey] = sp
            w_grid.addWidget(QLabel(flabel + ":"), idx, 0)
            w_grid.addWidget(sp, idx, 1)
        self.ctrl_weights_widget.setVisible(False)
        ctrl_form.addRow(self.ctrl_weights_widget)

        self.ctrl_norm_combo = QComboBox()
        self.ctrl_norm_combo.addItem("Manual Range", "manual")
        self.ctrl_norm_combo.addItem("From Calibration (mean ± 2 SD)", "calibration")
        self.ctrl_norm_combo.currentIndexChanged.connect(self._on_control_cfg_changed)
        ctrl_form.addRow("Normalize:", self.ctrl_norm_combo)

        self.ctrl_min_spin = self._dspin(self.cfg.control.manual_min, -1e6, 1e6, 0.05, 3)
        self.ctrl_min_spin.valueChanged.connect(self._on_control_cfg_changed)
        ctrl_form.addRow("Range Min:", self.ctrl_min_spin)

        self.ctrl_max_spin = self._dspin(self.cfg.control.manual_max, -1e6, 1e6, 0.05, 3)
        self.ctrl_max_spin.valueChanged.connect(self._on_control_cfg_changed)
        ctrl_form.addRow("Range Max:", self.ctrl_max_spin)

        self.cb_ctrl_invert = QCheckBox("Invert (1 - value)")
        self.cb_ctrl_invert.setChecked(self.cfg.control.invert)
        self.cb_ctrl_invert.toggled.connect(self._on_control_cfg_changed)
        ctrl_form.addRow(self.cb_ctrl_invert)

        self.spin_ctrl_smooth = self._dspin(self.cfg.control.smoothing, 0.0, 0.95, 0.05, 2)
        self.spin_ctrl_smooth.valueChanged.connect(self._on_control_cfg_changed)
        ctrl_form.addRow("Smoothing (EMA):", self.spin_ctrl_smooth)

        self.cb_hold_art = QCheckBox("Freeze Control on Blink/EMG Artifact")
        self.cb_hold_art.setChecked(self.cfg.hold_control_on_artifact)
        self.cb_hold_art.toggled.connect(self._on_cfg_changed)
        ctrl_form.addRow(self.cb_hold_art)

        self.lbl_cal_status = QLabel("Uncalibrated (using manual bounds)")
        self.lbl_cal_status.setWordWrap(True)
        ctrl_form.addRow(self.lbl_cal_status)

        ctrl_lay.addLayout(ctrl_form)
        right_lay.addWidget(self.ctrl_box)

        # EEG & OpenBCI GUI Pipeline Settings
        cfg_box = QGroupBox("EEG & OpenBCI GUI Settings")
        form = QFormLayout(cfg_box)

        self.cb_preprocessed = QCheckBox("Input already preprocessed (OpenBCI GUI)")
        self.cb_preprocessed.setChecked(self.cfg.input_already_preprocessed)
        self.cb_preprocessed.setToolTip(
            "Keep ON when OpenBCI GUI already applies 1-50 Hz bandpass/notch before LSL; turn OFF for raw TimeSeriesRaw."
        )
        self.cb_preprocessed.toggled.connect(self._on_filter_cfg_changed)
        form.addRow(self.cb_preprocessed)

        self.cb_remove_dc = QCheckBox("Remove Slow DC Drift (0.35 Hz HP)")
        self.cb_remove_dc.setChecked(self.cfg.remove_dc_offset)
        self.cb_remove_dc.toggled.connect(self._on_cfg_changed)
        form.addRow(self.cb_remove_dc)

        self.cb_notch = QCheckBox("50 Hz Mains Notch (Raw Mode)")
        self.cb_notch.setChecked(self.cfg.notch_50hz)
        self.cb_notch.setEnabled(not self.cfg.input_already_preprocessed)
        self.cb_notch.toggled.connect(self._on_filter_cfg_changed)
        form.addRow(self.cb_notch)

        self.combine_combo = QComboBox()
        self.combine_combo.addItem("Mean PSD (Ch1 + Ch2) / 2", "mean")
        self.combine_combo.addItem("Channel 1 Only", "ch1")
        self.combine_combo.addItem("Channel 2 Only", "ch2")
        self.combine_combo.currentIndexChanged.connect(self._on_cfg_changed)
        form.addRow("Combine Electrodes:", self.combine_combo)

        self.spin_psd_win = self._dspin(self.cfg.psd_window_s, 1.0, 10.0, 0.5, 1)
        self.spin_psd_win.valueChanged.connect(self._on_cfg_changed)
        form.addRow("PSD Window (s):", self.spin_psd_win)

        self.spin_disp_win = self._dspin(self.cfg.display_window_s, 4.0, 60.0, 1.0, 1)
        self.spin_disp_win.valueChanged.connect(self._on_cfg_changed)
        form.addRow("Waveform Window (s):", self.spin_disp_win)

        self.spin_art_ptp = self._dspin(self.cfg.artifact_ptp_uv, 20.0, 2000.0, 10.0, 0)
        self.spin_art_ptp.valueChanged.connect(self._on_cfg_changed)
        form.addRow("Blink Limit (uV ptp):", self.spin_art_ptp)

        self.spin_art_emg = self._dspin(self.cfg.artifact_emg_ratio, 0.1, 2.0, 0.05, 2)
        self.spin_art_emg.valueChanged.connect(self._on_cfg_changed)
        form.addRow("EMG Ratio Limit:", self.spin_art_emg)

        right_lay.addWidget(cfg_box)

        # Advanced Filter Stack (hidden unless cb_advanced checked)
        self.adv_filter_box = QGroupBox("Advanced EEG Causal Filters (Raw Mode)")
        adv_lay = QVBoxLayout(self.adv_filter_box)
        adv_lay.setSpacing(6)

        add_row = QHBoxLayout()
        self.adv_add_type_combo = QComboBox()
        for ftype in REALTIME_FILTER_TYPES:
            self.adv_add_type_combo.addItem(REALTIME_FILTER_DISPLAY_NAMES[ftype], ftype)
        self.adv_add_btn = QPushButton("+ Add")
        self.adv_add_btn.clicked.connect(self._on_add_filter_clicked)
        self.adv_reset_btn = QPushButton("Reset")
        self.adv_reset_btn.clicked.connect(self._on_reset_filters_clicked)
        add_row.addWidget(self.adv_add_type_combo, 1)
        add_row.addWidget(self.adv_add_btn)
        add_row.addWidget(self.adv_reset_btn)
        adv_lay.addLayout(add_row)

        self._filter_cards_container = QWidget()
        self._filter_cards_lay = QVBoxLayout(self._filter_cards_container)
        self._filter_cards_lay.setContentsMargins(0, 0, 0, 0)
        self._filter_cards_lay.setSpacing(6)
        adv_lay.addWidget(self._filter_cards_container)

        self.adv_filter_box.setVisible(False)
        right_lay.addWidget(self.adv_filter_box)

        right_lay.addStretch(1)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

        self.status_lbl = QLabel("Idle — select OpenBCI LSL EEG stream (or Synthetic 2-Ch EEG) and click Start.")
        self.statusBar().addWidget(self.status_lbl, 1)

    def _is_dark_theme(self) -> bool:
        return self.palette().color(QPalette.ColorRole.Window).lightness() < 128

    def _apply_theme_styles(self) -> None:
        dark = self._is_dark_theme()
        if dark:
            bar_bg, bar_border, bar_fg, cb_box_bg, muted_fg = "#2b2d30", "#43464b", "#f3f4f6", "#1e2024", "#9ca3af"
            paused_bg, paused_border = "#1f2226", "#374151"
            c_alpha, c_beta, c_theta, c_ok = "#34d399", "#f87171", "#a78bfa", "#34d399"
        else:
            bar_bg, bar_border, bar_fg, cb_box_bg, muted_fg = "#f3f4f6", "#d1d5db", "#111827", "#ffffff", "#4b5563"
            paused_bg, paused_border = "#f9fafb", "#e5e7eb"
            c_alpha, c_beta, c_theta, c_ok = "#059669", "#dc2626", "#7c3aed", "#059669"

        self._top_bar.setStyleSheet(
            f"#topControlBar {{ background-color: {bar_bg}; border: 1px solid {bar_border}; border-radius: 6px; }}\n"
            f"#topControlBar QLabel {{ color: {bar_fg}; background: transparent; }}"
        )
        for cb in (self.lsl_out_cb, self.cb_show_signals, self.cb_show_features, self.cb_advanced):
            pal = QPalette(self.palette())
            pal.setColor(QPalette.ColorRole.WindowText, QColor(bar_fg))
            pal.setColor(QPalette.ColorRole.Text, QColor(bar_fg))
            pal.setColor(QPalette.ColorRole.ButtonText, QColor(bar_fg))
            pal.setColor(QPalette.ColorRole.Base, QColor(cb_box_bg))
            pal.setColor(QPalette.ColorRole.Mid, QColor(muted_fg))
            cb.setPalette(pal)

        self.start_btn.setStyleSheet("background: #2563eb; color: #ffffff; font-weight: 600; padding: 5px 14px; border-radius: 4px;")
        self.lbl_cal_status.setStyleSheet(f"color: {muted_fg}; font-size: 11px;")
        self.graphs_paused_lbl.setStyleSheet(
            f"color: {muted_fg}; background-color: {paused_bg}; border: 1px dashed {paused_border}; border-radius: 6px; padding: 24px; font-size: 13px;"
        )
        self.lbl_alpha.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {c_alpha};")
        self.lbl_beta.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {c_beta};")
        self.lbl_theta.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {c_theta};")
        self.lbl_ctrl_val.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {c_ok};")
        for card in self._filter_cards.values():
            card.apply_theme(dark)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self._apply_theme_styles()
        super().changeEvent(event)

    @staticmethod
    def _kpi_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        return lbl

    @staticmethod
    def _dspin(val: float, lo: float, hi: float, step: float, dec: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setValue(float(val))
        return s

    def _build_yscale_strip(
        self, title: str, target: str, default_min: float, default_max: float
    ) -> tuple[QWidget, QComboBox, QDoubleSpinBox, QDoubleSpinBox]:
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(6)
        lay.addWidget(QLabel(title))

        mode_cb = QComboBox()
        mode_cb.addItem("Adaptive Y", "adaptive")
        mode_cb.addItem("Fixed Y", "fixed")
        mode_cb.currentIndexChanged.connect(lambda: self._on_ymode_changed(target))
        lay.addWidget(mode_cb)

        lay.addWidget(QLabel("Min:"))
        ymin_sp = self._dspin(default_min, -1e9, 1e9, 5.0, 2)
        ymin_sp.setMaximumWidth(84)
        ymin_sp.setEnabled(False)
        ymin_sp.valueChanged.connect(lambda: self._on_yspin_changed(target))
        lay.addWidget(ymin_sp)

        lay.addWidget(QLabel("Max:"))
        ymax_sp = self._dspin(default_max, -1e9, 1e9, 5.0, 2)
        ymax_sp.setMaximumWidth(84)
        ymax_sp.setEnabled(False)
        ymax_sp.valueChanged.connect(lambda: self._on_yspin_changed(target))
        lay.addWidget(ymax_sp)
        lay.addStretch(1)
        return bar, mode_cb, ymin_sp, ymax_sp

    def _plot_parts(self, target: str) -> tuple[pg.PlotWidget, _LiveViewBox, QComboBox, QDoubleSpinBox, QDoubleSpinBox]:
        if target == "hist":
            return self.hist_plot, self.hist_vb, self.hist_ymode_combo, self.hist_ymin_spin, self.hist_ymax_spin
        return self.eeg_plot, self.eeg_vb, self.eeg_ymode_combo, self.eeg_ymin_spin, self.eeg_ymax_spin

    def _on_ymode_changed(self, target: str) -> None:
        plot, vb, mode_cb, ymin_sp, ymax_sp = self._plot_parts(target)
        is_fixed = mode_cb.currentData() == "fixed"
        ymin_sp.setEnabled(is_fixed)
        ymax_sp.setEnabled(is_fixed)
        vb._programmatic = True
        try:
            if is_fixed:
                yr = vb.viewRange()[1]
                lo, hi = float(yr[0]), float(yr[1])
                if hi <= lo:
                    lo, hi = (-100.0, 100.0) if target == "eeg" else (0.0, 1.0)
                ymin_sp.blockSignals(True)
                ymax_sp.blockSignals(True)
                ymin_sp.setValue(lo)
                ymax_sp.setValue(hi)
                ymin_sp.blockSignals(False)
                ymax_sp.blockSignals(False)
                plot.enableAutoRange(axis="y", enable=False)
                plot.setYRange(lo, hi, padding=0.0)
            else:
                plot.enableAutoRange(axis="y", enable=True)
        finally:
            vb._programmatic = False

    def _on_yspin_changed(self, target: str) -> None:
        plot, vb, mode_cb, ymin_sp, ymax_sp = self._plot_parts(target)
        if mode_cb.currentData() != "fixed":
            return
        lo = float(ymin_sp.value())
        hi = max(lo + 1e-3, float(ymax_sp.value()))
        vb._programmatic = True
        try:
            plot.enableAutoRange(axis="y", enable=False)
            plot.setYRange(lo, hi, padding=0.0)
        finally:
            vb._programmatic = False

    def _on_x_zoomed(self, span_s: float) -> None:
        self._view_span_x = max(0.5, min(600.0, float(span_s)))
        if self._follow_live_x:
            t_latest = self._engine.get_feature_render_data()[2]
            if t_latest > 0:
                self._apply_live_x_range(t_latest)
        self._update_status_text(self._engine.get_feature_render_data()[2])

    def _on_x_panned(self) -> None:
        self._follow_live_x = False
        self._update_status_text(self._engine.get_feature_render_data()[2])

    def _on_y_manual_changed(self, target: str, y0: float, y1: float) -> None:
        plot, vb, mode_cb, ymin_sp, ymax_sp = self._plot_parts(target)
        lo, hi = (float(y0), float(y1)) if y1 > y0 else (float(y0), float(y0) + 1e-3)
        mode_cb.blockSignals(True)
        ymin_sp.blockSignals(True)
        ymax_sp.blockSignals(True)
        try:
            idx = mode_cb.findData("fixed")
            if idx >= 0:
                mode_cb.setCurrentIndex(idx)
            ymin_sp.setEnabled(True)
            ymax_sp.setEnabled(True)
            ymin_sp.setValue(lo)
            ymax_sp.setValue(hi)
        finally:
            mode_cb.blockSignals(False)
            ymin_sp.blockSignals(False)
            ymax_sp.blockSignals(False)
        vb._programmatic = True
        try:
            plot.enableAutoRange(axis="y", enable=False)
        finally:
            vb._programmatic = False

    def _apply_live_x_range(self, t_latest: float) -> None:
        span = max(0.5, float(self._view_span_x))
        x0 = max(0.0, float(t_latest) - span)
        x1 = max(span, float(t_latest))
        self.eeg_vb._programmatic = True
        try:
            self.eeg_plot.setXRange(x0, x1, padding=0.0)
        finally:
            self.eeg_vb._programmatic = False

    def return_to_home(self) -> None:
        """Resume following live time and reset EEG & History Y-scales to Adaptive."""
        self._follow_live_x = True
        self._view_span_x = float(self.cfg.display_window_s)
        for target in ("eeg", "hist"):
            plot, vb, mode_cb, ymin_sp, ymax_sp = self._plot_parts(target)
            mode_cb.blockSignals(True)
            idx = mode_cb.findData("adaptive")
            if idx >= 0:
                mode_cb.setCurrentIndex(idx)
            mode_cb.blockSignals(False)
            ymin_sp.setEnabled(False)
            ymax_sp.setEnabled(False)
            vb._programmatic = True
            try:
                plot.enableAutoRange(axis="y", enable=True)
            finally:
                vb._programmatic = False
        t_latest = self._engine.get_feature_render_data()[2]
        self._apply_live_x_range(t_latest if t_latest > 0 else self._view_span_x)
        self._update_status_text(t_latest)

    def _refresh_streams(self, initial: bool = False) -> None:
        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        self.stream_combo.addItem("[Synthetic 2-Ch EEG (200 Hz Sim)]", -1)
        self._discovered_streams = []
        if not initial:
            try:
                self._discovered_streams = discover_eeg_lsl_streams(timeout_s=0.8)
            except Exception as exc:
                self.status_lbl.setText(f"LSL discovery error: {exc}")
        for idx, meta in enumerate(self._discovered_streams):
            self.stream_combo.addItem(
                f"{meta['name']} ({meta['type']}, {meta['channel_count']} ch, {meta['nominal_srate']:.0f} Hz)",
                idx,
            )
        self.stream_combo.blockSignals(False)
        self._on_stream_selected(self.stream_combo.currentIndex())

    def _on_stream_selected(self, _idx: int) -> None:
        data_idx = self.stream_combo.currentData()
        if data_idx is None or int(data_idx) < 0:
            labels = ["Ch1: Frontal L (Sim)", "Ch2: Frontal R (Sim)"]
        else:
            meta = self._discovered_streams[int(data_idx)]
            labels = [f"Ch{i + 1}" for i in range(meta["channel_count"])]

        self.ch1_combo.blockSignals(True)
        self.ch2_combo.blockSignals(True)
        self.ch1_combo.clear()
        self.ch2_combo.clear()
        self.ch1_combo.addItem("None", -1)
        self.ch2_combo.addItem("None", -1)
        for i, lbl in enumerate(labels):
            self.ch1_combo.addItem(lbl, i)
            self.ch2_combo.addItem(lbl, i)
        if len(labels) >= 1:
            self.ch1_combo.setCurrentIndex(1)
        if len(labels) >= 2:
            self.ch2_combo.setCurrentIndex(2)
        self.ch1_combo.blockSignals(False)
        self.ch2_combo.blockSignals(False)
        self._on_channel_changed()

    def _selected_channels(self) -> tuple[int, int]:
        d1, d2 = self.ch1_combo.currentData(), self.ch2_combo.currentData()
        return (int(d1) if d1 is not None else -1), (int(d2) if d2 is not None else -1)

    def _on_channel_changed(self) -> None:
        self._engine.set_channels(*self._selected_channels())

    def _on_broadcast_toggled(self, checked: bool) -> None:
        self._engine.set_broadcast_lsl(checked)
        self._update_status_text()

    def _on_vis_toggled(self) -> None:
        show_sig = self.cb_show_signals.isChecked()
        show_feat = self.cb_show_features.isChecked()
        self._engine.set_display_recording(signals=show_sig, features=show_feat)

        self.eeg_ctrl_bar.setVisible(show_sig)
        self.eeg_plot.setVisible(show_sig)
        self.feat_plots_w.setVisible(show_feat)
        self.graphs_paused_lbl.setVisible(not (show_sig or show_feat))

        if show_sig:
            self._timer.setInterval(50)
        elif show_feat:
            self._timer.setInterval(100)
        else:
            self._timer.setInterval(250)

        if self._running:
            self._render_ui()

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.adv_filter_box.setVisible(bool(checked))

    def _rebuild_filter_cards(self) -> None:
        while self._filter_cards_lay.count():
            w = self._filter_cards_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self._filter_cards.clear()

        errs = self._engine.get_filter_errors()
        dark = self._is_dark_theme()
        for idx, spec in enumerate(self.cfg.eeg_filters):
            card = RealtimeFilterCard(
                spec=spec,
                index=idx,
                total=len(self.cfg.eeg_filters),
                fs=self._fs,
                error_msg=errs.get(spec.id),
                dark_theme=dark,
                parent=self._filter_cards_container,
            )
            card.changed.connect(self._on_filter_stack_params_changed)
            card.move_up.connect(lambda fid: self._move_filter(fid, -1))
            card.move_down.connect(lambda fid: self._move_filter(fid, 1))
            card.removed.connect(self._remove_filter)
            self._filter_cards[spec.id] = card
            self._filter_cards_lay.addWidget(card)

    def _on_filter_stack_params_changed(self) -> None:
        self._engine.update_config(self.cfg, rebuild_filters=True)
        errs = self._engine.get_filter_errors()
        for fid, card in self._filter_cards.items():
            card.set_error(errs.get(fid))

    def _on_add_filter_clicked(self) -> None:
        ftype = str(self.adv_add_type_combo.currentData() or "bandpass")
        self.cfg.eeg_filters.append(CausalFilterSpec(filter_type=ftype, params=default_realtime_filter_params(ftype, self._fs)))
        self._engine.update_config(self.cfg, rebuild_filters=True)
        self._rebuild_filter_cards()

    def _on_reset_filters_clicked(self) -> None:
        self.cfg.eeg_filters = default_eeg_filters(1.0, 45.0, include_notch=self.cfg.notch_50hz)
        self._engine.update_config(self.cfg, rebuild_filters=True)
        self._rebuild_filter_cards()

    def _move_filter(self, fid: str, delta: int) -> None:
        specs = self.cfg.eeg_filters
        for i, s in enumerate(specs):
            if s.id == fid and 0 <= i + delta < len(specs):
                specs[i], specs[i + delta] = specs[i + delta], specs[i]
                self._engine.update_config(self.cfg, rebuild_filters=True)
                self._rebuild_filter_cards()
                return

    def _remove_filter(self, fid: str) -> None:
        for i, s in enumerate(self.cfg.eeg_filters):
            if s.id == fid:
                self.cfg.eeg_filters.pop(i)
                self._engine.update_config(self.cfg, rebuild_filters=True)
                self._rebuild_filter_cards()
                return

    def _on_filter_cfg_changed(self) -> None:
        cfg = self._engine.cfg
        cfg.input_already_preprocessed = self.cb_preprocessed.isChecked()
        self.cb_notch.setEnabled(not cfg.input_already_preprocessed)
        cfg.notch_50hz = self.cb_notch.isChecked()
        self._engine.update_config(cfg, rebuild_filters=True)

    def _on_cfg_changed(self) -> None:
        cfg = self._engine.cfg
        cfg.remove_dc_offset = self.cb_remove_dc.isChecked()
        cfg.channel_combine_mode = str(self.combine_combo.currentData() or "mean")
        cfg.psd_window_s = float(self.spin_psd_win.value())
        cfg.display_window_s = float(self.spin_disp_win.value())
        if self._follow_live_x:
            self._view_span_x = cfg.display_window_s
        cfg.artifact_ptp_uv = float(self.spin_art_ptp.value())
        cfg.artifact_emg_ratio = float(self.spin_art_emg.value())
        cfg.hold_control_on_artifact = self.cb_hold_art.isChecked()
        self._engine.update_config(cfg, rebuild_filters=False)

    def _sync_control_ui_from_cfg(self) -> None:
        ctrl = self.cfg.control
        widgets: list[Any] = [
            self.ctrl_source_combo, self.ctrl_norm_combo, self.ctrl_min_spin,
            self.ctrl_max_spin, self.cb_ctrl_invert, self.spin_ctrl_smooth,
            *self._ctrl_weight_spins.values(),
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            src_key = "__weighted__" if ctrl.mode == "weighted" else ctrl.primary_feature
            s_idx = self.ctrl_source_combo.findData(src_key)
            if s_idx >= 0:
                self.ctrl_source_combo.setCurrentIndex(s_idx)
            self.ctrl_weights_widget.setVisible(ctrl.mode == "weighted")
            for k, sp in self._ctrl_weight_spins.items():
                sp.setValue(float(ctrl.weights.get(k, 0.0)))

            n_idx = self.ctrl_norm_combo.findData(ctrl.norm_mode)
            if n_idx >= 0:
                self.ctrl_norm_combo.setCurrentIndex(n_idx)
            is_cal = ctrl.norm_mode == "calibration"
            self.ctrl_min_spin.setReadOnly(is_cal)
            self.ctrl_max_spin.setReadOnly(is_cal)
            if is_cal:
                cmin, cmax = ctrl.recompute_cal_bounds()
                self.ctrl_min_spin.setValue(cmin)
                self.ctrl_max_spin.setValue(cmax)
            else:
                self.ctrl_min_spin.setValue(ctrl.manual_min)
                self.ctrl_max_spin.setValue(ctrl.manual_max)
            self.cb_ctrl_invert.setChecked(bool(ctrl.invert))
            self.spin_ctrl_smooth.setValue(float(ctrl.smoothing))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _on_control_cfg_changed(self) -> None:
        ctrl = self.cfg.control
        src_data = str(self.ctrl_source_combo.currentData() or "alpha_rel")
        if src_data == "__weighted__":
            ctrl.mode = "weighted"
            for k, sp in self._ctrl_weight_spins.items():
                ctrl.weights[k] = float(sp.value())
        else:
            ctrl.mode = "single"
            ctrl.primary_feature = src_data
        self.ctrl_weights_widget.setVisible(ctrl.mode == "weighted")

        ctrl.norm_mode = str(self.ctrl_norm_combo.currentData() or "manual")
        is_cal = ctrl.norm_mode == "calibration"
        self.ctrl_min_spin.setReadOnly(is_cal)
        self.ctrl_max_spin.setReadOnly(is_cal)
        if is_cal:
            cmin, cmax = ctrl.recompute_cal_bounds()
            self.ctrl_min_spin.blockSignals(True)
            self.ctrl_max_spin.blockSignals(True)
            self.ctrl_min_spin.setValue(cmin)
            self.ctrl_max_spin.setValue(cmax)
            self.ctrl_min_spin.blockSignals(False)
            self.ctrl_max_spin.blockSignals(False)
        else:
            ctrl.manual_min = float(self.ctrl_min_spin.value())
            ctrl.manual_max = float(self.ctrl_max_spin.value())

        ctrl.invert = self.cb_ctrl_invert.isChecked()
        ctrl.smoothing = float(self.spin_ctrl_smooth.value())
        self._engine.update_config(self.cfg)

    def _toggle_start(self) -> None:
        if self._engine.running:
            self.stop_stream()
        else:
            self.start_stream()

    def select_stream_by_name(self, stream_name: str, refresh: bool = True) -> bool:
        target = stream_name.strip().lower()
        if not target or target == "synthetic":
            self.stream_combo.setCurrentIndex(0)
            return True
        if refresh:
            self._refresh_streams(initial=False)
        for idx, meta in enumerate(self._discovered_streams):
            if target in meta["name"].lower():
                ci = self.stream_combo.findData(idx)
                if ci >= 0:
                    self.stream_combo.setCurrentIndex(ci)
                    return True
        return False

    def select_channels(self, ch1: int, ch2: int) -> None:
        i1 = self.ch1_combo.findData(int(ch1))
        if i1 >= 0:
            self.ch1_combo.setCurrentIndex(i1)
        i2 = self.ch2_combo.findData(int(ch2))
        if i2 >= 0:
            self.ch2_combo.setCurrentIndex(i2)
        self._on_channel_changed()

    def start_stream(self, *, start_thread: bool = True) -> None:
        if self._engine.running:
            return
        data_idx = self.stream_combo.currentData()
        try:
            if data_idx is None or int(data_idx) < 0:
                source: LSLInputSource | SyntheticEEGSource = SyntheticEEGSource(
                    fs=200.0, preprocessed=self.cb_preprocessed.isChecked()
                )
                self._fs = 200.0
                self._active_input_stream_name = "SyntheticEEGSignals"
            else:
                meta = self._discovered_streams[int(data_idx)]
                source = LSLInputSource(meta["info"])
                self._fs = meta["nominal_srate"] if meta["nominal_srate"] > 0 else 200.0
                self._active_input_stream_name = str(meta["name"])
        except Exception as exc:
            QMessageBox.critical(self, "Stream Error", f"Could not open LSL EEG stream:\n{exc}")
            return

        c1, c2 = self._selected_channels()
        self._engine.set_display_recording(
            signals=self.cb_show_signals.isChecked(),
            features=self.cb_show_features.isChecked(),
        )
        self._engine.start(
            source,
            fs=self._fs,
            ch1_idx=c1,
            ch2_idx=c2,
            broadcast_lsl=self.lsl_out_cb.isChecked(),
            start_thread=start_thread,
        )
        self.start_btn.setText("Stop")
        self.cal_btn.setEnabled(True)
        self.rec_btn.setEnabled(True)
        self.stream_combo.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self._rebuild_filter_cards()
        self._on_vis_toggled()
        self._timer.start()
        self._update_status_text()

    def stop_stream(self) -> None:
        self.stop_recording()
        self._timer.stop()
        self._engine.stop()
        self.cal_bar.setVisible(False)
        self.start_btn.setText("Start")
        self.cal_btn.setEnabled(False)
        self.rec_btn.setEnabled(False)
        self.stream_combo.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.status_lbl.setText("Stopped.")

    def _toggle_record(self) -> None:
        if self._rec_proc is not None and self._rec_proc.poll() is None:
            self.stop_recording()
        else:
            self.start_recording()

    def _watch_recorder_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if line.startswith("REC_STATUS "):
                    try:
                        self._rec_stats = json.loads(line[len("REC_STATUS ") :])
                    except Exception:
                        pass
        except Exception:
            pass

    def start_recording(self, out_dir: Path | None = None) -> Path | None:
        if not self._engine.running:
            return None
        if self._rec_proc is not None and self._rec_proc.poll() is None:
            return self._rec_dir
        if not self.lsl_out_cb.isChecked():
            self.lsl_out_cb.setChecked(True)

        if out_dir is None:
            chosen = QFileDialog.getExistingDirectory(self, "Select Folder for Neurofeedback LSL Recording", str(self._last_dir))
            if not chosen:
                return None
            self._last_dir = Path(chosen)
            session_dir = Path(chosen) / f"neurofeedback_rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        else:
            session_dir = Path(out_dir)
            self._last_dir = session_dir.parent

        session_dir.mkdir(parents=True, exist_ok=True)
        recorder_script = Path(__file__).resolve().parent.parent / "neurofeedback_recorder.py"
        cmd = [
            sys.executable, "-u", str(recorder_script),
            "--out-dir", str(session_dir),
            "--raw-stream", self._active_input_stream_name,
            "--stdin-stop", "--json-progress",
        ]
        self._rec_stats = {}
        self._rec_dir = session_dir
        self._rec_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self._rec_reader_thread = threading.Thread(target=self._watch_recorder_output, args=(self._rec_proc,), daemon=True)
        self._rec_reader_thread.start()
        self.rec_btn.setText("Stop Rec")
        self.rec_btn.setStyleSheet("background: #dc2626; color: #ffffff; font-weight: 600;")
        return session_dir

    def stop_recording(self) -> None:
        proc, rec_dir, reader = self._rec_proc, self._rec_dir, self._rec_reader_thread
        self._rec_proc = self._rec_reader_thread = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=3.0)
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.5)
        self._rec_stats = {}
        self.rec_btn.setText("Record")
        self.rec_btn.setStyleSheet("")
        if rec_dir is not None and (rec_dir / "recording_meta.json").is_file():
            self.status_lbl.setText(f"Recording saved to {rec_dir}")

    def start_calibration(self) -> None:
        if not self._engine.running:
            return
        self._engine.start_calibration()
        self.cal_bar.setRange(0, 100)
        self.cal_bar.setValue(0)
        self.cal_bar.setVisible(True)
        self.status_lbl.setText(f"Calibrating EEG baseline ({self.cfg.calibration_duration_s:.0f}s)...")

    def _on_ui_tick(self) -> None:
        if not self._engine.running:
            if self._engine.last_error:
                err = self._engine.last_error
                self.stop_stream()
                self.status_lbl.setText(f"Stream error: {err}")
            return
        self._render_ui()

    def process_once(self) -> None:
        if self._engine.running and self._engine.step_once():
            self._render_ui()

    def _update_status_text(self, t_latest: float = 0.0) -> None:
        if not self._engine.running:
            return
        mode_s = "Preprocessed" if self.cfg.input_already_preprocessed else "Raw+Filters"
        msg = (
            f"EEG @ ~{self._fs:.0f} Hz ({mode_s}) | t={t_latest:.1f}s | "
            f"LSL={'ON' if self.lsl_out_cb.isChecked() else 'OFF'} | "
            f"Control={self._engine.get_feature_render_data()[0].neurofeedback_norm:.2f}"
        )
        if not self._follow_live_x:
            msg += " | Paused X (Return to Home)"
        self.status_lbl.setText(msg)

    def _render_ui(self) -> None:
        s, last_ev, t_latest, cal_active, cal_pct, cal_summary, cal_ver, _ = self._engine.get_feature_render_data()

        if cal_active:
            if not self.cal_bar.isVisible():
                self.cal_bar.setVisible(True)
            self.cal_bar.setValue(cal_pct)
        elif self.cal_bar.isVisible():
            self.cal_bar.setVisible(False)

        if cal_ver != self._last_cal_version:
            self._last_cal_version = cal_ver
            self._sync_control_ui_from_cfg()
            if cal_summary:
                self.lbl_cal_status.setText(cal_summary)
                self.status_lbl.setText(f"Calibration complete: {cal_summary}")
                cal_active = False

        show_sig = self.cb_show_signals.isChecked()
        show_feat = self.cb_show_features.isChecked()
        if show_sig or show_feat:
            gd = self._engine.get_graph_render_data(include_signals=show_sig, include_features=show_feat)
            if show_sig:
                self.ch1_curve.setData(gd["t1"], gd["y1"])
                self.ch2_curve.setData(gd["t2"], gd["y2"])
                if self._follow_live_x and gd["t_latest"] > 0:
                    self._apply_live_x_range(gd["t_latest"])

            if show_feat and len(gd["psd_f"]) > 0:
                pf = gd["psd_f"]
                mask = (pf >= 1.0) & (pf <= 48.0)
                if np.any(mask):
                    f_sub = pf[mask]
                    self.psd_curve_c.setData(f_sub, 10.0 * np.log10(gd["psd_c"][mask] + 1e-12))
                    if len(gd["psd_1"]) == len(pf):
                        self.psd_curve_1.setData(f_sub, 10.0 * np.log10(gd["psd_1"][mask] + 1e-12))
                    else:
                        self.psd_curve_1.setData([], [])
                    if len(gd["psd_2"]) == len(pf):
                        self.psd_curve_2.setData(f_sub, 10.0 * np.log10(gd["psd_2"][mask] + 1e-12))
                    else:
                        self.psd_curve_2.setData([], [])
                self.peak_alpha_line.setValue(float(s.peak_alpha_hz))

                ht = gd["hist_t"]
                if len(ht) > 0:
                    self.hist_alpha_curve.setData(ht, gd["hist_alpha"])
                    self.hist_beta_curve.setData(ht, gd["hist_beta"])
                    self.hist_theta_curve.setData(ht, gd["hist_theta"])
                    self.hist_ctrl_curve.setData(ht, gd["hist_ctrl"])

        # Right-panel KPIs stay live even if graphs are hidden
        self.lbl_alpha.setText(f"{100.0 * s.alpha_rel:4.1f} %")
        self.lbl_beta.setText(f"{100.0 * s.beta_rel:4.1f} %")
        self.lbl_theta.setText(f"{100.0 * s.theta_rel:4.1f} %")
        self.lbl_engage.setText(f"{s.engagement_idx:.2f}")
        self.lbl_ab_ratio.setText(f"{s.alpha_beta_ratio:.2f}")
        self.lbl_peak_hz.setText(f"{s.peak_alpha_hz:.1f} Hz")

        if s.artifact_flag > 0.5:
            kind = last_ev.kind if last_ev is not None else "ARTIFACT"
            self.lbl_quality.setText(f"{kind} ({int(round(100 * s.signal_quality))}%)")
            self.lbl_quality.setStyleSheet("font-size: 14px; font-weight: 700; color: #dc2626;")
        else:
            self.lbl_quality.setText(f"CLEAN ({int(round(100 * s.signal_quality))}%)")
            self.lbl_quality.setStyleSheet("font-size: 14px; font-weight: 700; color: #059669;")

        self.ctrl_bar.setValue(int(round(max(0.0, min(1.0, s.neurofeedback_norm)) * 1000)))
        self.lbl_ctrl_val.setText(f"{s.neurofeedback_norm:.2f}")
        if not cal_active:
            self._update_status_text(t_latest)

    def save_calibration_to_path(self, path: Path) -> Path:
        return self._engine.save_calibration(Path(path))

    def load_calibration_from_path(self, path: Path) -> None:
        cfg = self._engine.load_calibration(Path(path))
        widgets: tuple[Any, ...] = (
            self.cb_preprocessed,
            self.cb_remove_dc,
            self.cb_notch,
            self.combine_combo,
            self.spin_psd_win,
            self.spin_disp_win,
            self.spin_art_ptp,
            self.spin_art_emg,
            self.cb_hold_art,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self.cb_preprocessed.setChecked(cfg.input_already_preprocessed)
            self.cb_remove_dc.setChecked(cfg.remove_dc_offset)
            self.cb_notch.setChecked(cfg.notch_50hz)
            self.cb_notch.setEnabled(not cfg.input_already_preprocessed)
            c_idx = self.combine_combo.findData(cfg.channel_combine_mode)
            if c_idx >= 0:
                self.combine_combo.setCurrentIndex(c_idx)
            self.spin_psd_win.setValue(cfg.psd_window_s)
            self.spin_disp_win.setValue(cfg.display_window_s)
            self.spin_art_ptp.setValue(cfg.artifact_ptp_uv)
            self.spin_art_emg.setValue(cfg.artifact_emg_ratio)
            self.cb_hold_art.setChecked(cfg.hold_control_on_artifact)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._last_cal_version = self._engine.calibration_version
        self._sync_control_ui_from_cfg()
        self._rebuild_filter_cards()
        self.lbl_cal_status.setText("Loaded saved neurofeedback calibration.")

    def _on_save_cal_clicked(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Save Neurofeedback Calibration", str(self._last_dir / "neurofeedback_cal.json"), "JSON (*.json)")
        if not chosen:
            return
        out = self.save_calibration_to_path(Path(chosen))
        self._last_dir = out.parent
        self.status_lbl.setText(f"Saved calibration to {out.name}")

    def _on_load_cal_clicked(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Load Neurofeedback Calibration", str(self._last_dir), "JSON (*.json)")
        if not chosen:
            return
        self.load_calibration_from_path(Path(chosen))
        self._last_dir = Path(chosen).parent
        self.status_lbl.setText(f"Loaded calibration from {Path(chosen).name}")

    def closeEvent(self, event: Any) -> None:
        self.stop_stream()
        super().closeEvent(event)
