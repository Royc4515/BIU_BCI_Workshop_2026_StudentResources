"""Real-Time 2-Channel EEG Neurofeedback Studio PyQt6 + PyQtGraph main window."""

from __future__ import annotations

import copy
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
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .detectors_conceptual import CANONICAL_ERP_PRESETS
from .dsp_eeg import default_realtime_filter_params
from .engine import NeurofeedbackEngine
from .erp_template_dialog import ERPTemplateDialog
from .lsl_io import LSLInputSource, SyntheticEEGSource, discover_eeg_lsl_streams
from .models import (
    NEURO_CONTROL_FEATURES,
    REALTIME_FILTER_DISPLAY_NAMES,
    REALTIME_FILTER_TYPES,
    CausalFilterSpec,
    ERPTemplateConfig,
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
    """Real-time 2-channel EEG studio with conceptual detectors, editable ERPs, ML/NN, & blink lab."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        show_signals: bool = True,
        show_features: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("BCI Workshop — Real-Time 2-Channel Neurofeedback Studio")
        self.resize(1420, 900)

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
        self._erp_dialog: ERPTemplateDialog | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_ui_tick)

        self._build_ui(show_signals=show_signals, show_features=show_features)
        self._apply_theme_styles()
        self._refresh_streams(initial=True)
        self._sync_all_ui_from_cfg()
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
        self.cb_show_signals.toggled.connect(self._on_vis_toggled)
        row2.addWidget(self.cb_show_signals)

        self.cb_show_features = QCheckBox("Show Features")
        self.cb_show_features.setChecked(bool(show_features))
        self.cb_show_features.toggled.connect(self._on_vis_toggled)
        row2.addWidget(self.cb_show_features)

        self.cb_advanced = QCheckBox("Advanced Filters")
        self.cb_advanced.setChecked(False)
        self.cb_advanced.toggled.connect(self._on_advanced_toggled)
        row2.addWidget(self.cb_advanced)

        self.home_btn = QPushButton("Return to Home")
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
            "Real-time spectral DSP, conceptual detectors, & LSL broadcasting continue in the background."
        )
        self.graphs_paused_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.graphs_paused_lbl.setWordWrap(True)
        self.graphs_paused_lbl.setVisible(False)
        left_lay.addWidget(self.graphs_paused_lbl, 1)

        self.eeg_ctrl_bar, self.eeg_ymode_combo, self.eeg_ymin_spin, self.eeg_ymax_spin = (
            self._build_yscale_strip("EEG Waveform Y-Scale:", "eeg", -150.0, 150.0)
        )
        left_lay.addWidget(self.eeg_ctrl_bar)

        self.eeg_vb = _LiveViewBox()
        self.eeg_vb.x_zoomed.connect(self._on_x_zoomed)
        self.eeg_vb.x_panned.connect(self._on_x_panned)
        self.eeg_vb.y_manual_changed.connect(lambda lo, hi: self._on_y_manual_changed("eeg", lo, hi))
        self.eeg_plot = pg.PlotWidget(background="w", viewBox=self.eeg_vb)
        self.eeg_plot.setTitle("2-Channel EEG Waveforms (Ch1=Blue, Ch2=Green, Blink=Amber, ERP=Purple)", color="#1f2937")
        self.eeg_plot.showGrid(x=True, y=True, alpha=0.2)
        self.eeg_plot.setLabel("left", "Amplitude (uV)")
        self.eeg_plot.setLabel("bottom", "Time (s)")
        self.ch1_curve = self.eeg_plot.plot(pen=pg.mkPen("#1d4ed8", width=1.4), name="Ch1")
        self.ch2_curve = self.eeg_plot.plot(pen=pg.mkPen("#059669", width=1.4), name="Ch2")
        self.blink_scatter = pg.ScatterPlotItem(
            symbol="t", size=11, brush=pg.mkBrush("#d97706"), pen=pg.mkPen("#111827")
        )
        self.erp_scatter = pg.ScatterPlotItem(
            symbol="d", size=10, brush=pg.mkBrush("#7c3aed"), pen=pg.mkPen("#111827")
        )
        self.eeg_plot.addItem(self.blink_scatter)
        self.eeg_plot.addItem(self.erp_scatter)
        left_lay.addWidget(self.eeg_plot, 1)

        # Feature Plots Row: PSD + History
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

        # Right Scrollable Control Panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(520)
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(6, 0, 6, 6)
        right_lay.setSpacing(8)
        scroll.setWidget(right_w)

        # --- KPI Summary ---
        self.kpi_box = QGroupBox("Live EEG & Detector Readouts")
        kpi_grid = QGridLayout(self.kpi_box)
        kpi_grid.setVerticalSpacing(4)
        self.lbl_alpha = self._kpi_label("-- %")
        self.lbl_beta = self._kpi_label("-- %")
        self.lbl_theta = self._kpi_label("-- %")
        self.lbl_engage = self._kpi_label("--")
        self.lbl_asym = self._kpi_label("--")
        self.lbl_erd = self._kpi_label("-- %")
        self.lbl_erp = self._kpi_label("--")
        self.lbl_cca = self._kpi_label("--")
        self.lbl_ml_kpi = self._kpi_label("0.50")
        self.lbl_blink_kpi = self._kpi_label("0 /min")
        self.lbl_quality = self._kpi_label("READY")

        kpi_grid.addWidget(QLabel("Alpha:"), 0, 0)
        kpi_grid.addWidget(self.lbl_alpha, 0, 1)
        kpi_grid.addWidget(QLabel("Beta:"), 0, 2)
        kpi_grid.addWidget(self.lbl_beta, 0, 3)

        kpi_grid.addWidget(QLabel("Theta:"), 1, 0)
        kpi_grid.addWidget(self.lbl_theta, 1, 1)
        kpi_grid.addWidget(QLabel("Engagement:"), 1, 2)
        kpi_grid.addWidget(self.lbl_engage, 1, 3)

        kpi_grid.addWidget(QLabel("Asymmetry:"), 2, 0)
        kpi_grid.addWidget(self.lbl_asym, 2, 1)
        kpi_grid.addWidget(QLabel("ERD/ERS:"), 2, 2)
        kpi_grid.addWidget(self.lbl_erd, 2, 3)

        kpi_grid.addWidget(QLabel("ERP r:"), 3, 0)
        kpi_grid.addWidget(self.lbl_erp, 3, 1)
        kpi_grid.addWidget(QLabel("SSVEP CCA:"), 3, 2)
        kpi_grid.addWidget(self.lbl_cca, 3, 3)

        kpi_grid.addWidget(QLabel("ML P(C1):"), 4, 0)
        kpi_grid.addWidget(self.lbl_ml_kpi, 4, 1)
        kpi_grid.addWidget(QLabel("Blinks:"), 4, 2)
        kpi_grid.addWidget(self.lbl_blink_kpi, 4, 3)

        kpi_grid.addWidget(QLabel("Signal Gate:"), 5, 0)
        kpi_grid.addWidget(self.lbl_quality, 5, 1, 1, 3)
        right_lay.addWidget(self.kpi_box)

        # --- Normalized Neurofeedback Control Output [0-1] ---
        self.ctrl_box = QGroupBox("Neurofeedback Control Output [0–1]")
        ctrl_lay = QVBoxLayout(self.ctrl_box)
        ctrl_lay.setSpacing(5)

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
        ctrl_form.setSpacing(4)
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

        rng_row = QHBoxLayout()
        self.ctrl_min_spin = self._dspin(self.cfg.control.manual_min, -1e6, 1e6, 0.05, 3)
        self.ctrl_min_spin.valueChanged.connect(self._on_control_cfg_changed)
        self.ctrl_max_spin = self._dspin(self.cfg.control.manual_max, -1e6, 1e6, 0.05, 3)
        self.ctrl_max_spin.valueChanged.connect(self._on_control_cfg_changed)
        rng_row.addWidget(QLabel("Min:"))
        rng_row.addWidget(self.ctrl_min_spin)
        rng_row.addWidget(QLabel("Max:"))
        rng_row.addWidget(self.ctrl_max_spin)
        ctrl_form.addRow("Bounds:", rng_row)

        opt_row = QHBoxLayout()
        self.cb_ctrl_invert = QCheckBox("Invert (1-v)")
        self.cb_ctrl_invert.setChecked(self.cfg.control.invert)
        self.cb_ctrl_invert.toggled.connect(self._on_control_cfg_changed)
        self.spin_ctrl_smooth = self._dspin(self.cfg.control.smoothing, 0.0, 0.95, 0.05, 2)
        self.spin_ctrl_smooth.valueChanged.connect(self._on_control_cfg_changed)
        opt_row.addWidget(self.cb_ctrl_invert)
        opt_row.addWidget(QLabel("EMA:"))
        opt_row.addWidget(self.spin_ctrl_smooth)
        ctrl_form.addRow("Response:", opt_row)

        self.lbl_cal_status = QLabel("Uncalibrated (using manual bounds)")
        self.lbl_cal_status.setWordWrap(True)
        ctrl_form.addRow(self.lbl_cal_status)

        ctrl_lay.addLayout(ctrl_form)
        right_lay.addWidget(self.ctrl_box)

        # --- 4-Tab Configuration Panel ---
        self.settings_tabs = QTabWidget()

        # TAB 1: EEG & Filters
        tab_eeg = QWidget()
        t1_lay = QVBoxLayout(tab_eeg)
        t1_form = QFormLayout()

        self.cb_preprocessed = QCheckBox("Input already preprocessed (OpenBCI GUI)")
        self.cb_preprocessed.setChecked(self.cfg.input_already_preprocessed)
        self.cb_preprocessed.toggled.connect(self._on_filter_cfg_changed)
        t1_form.addRow(self.cb_preprocessed)

        self.cb_remove_dc = QCheckBox("Remove Slow DC Drift (0.35 Hz HP)")
        self.cb_remove_dc.setChecked(self.cfg.remove_dc_offset)
        self.cb_remove_dc.toggled.connect(self._on_cfg_changed)
        t1_form.addRow(self.cb_remove_dc)

        self.cb_notch = QCheckBox("50 Hz Mains Notch (Raw Mode)")
        self.cb_notch.setChecked(self.cfg.notch_50hz)
        self.cb_notch.setEnabled(not self.cfg.input_already_preprocessed)
        self.cb_notch.toggled.connect(self._on_filter_cfg_changed)
        t1_form.addRow(self.cb_notch)

        self.combine_combo = QComboBox()
        self.combine_combo.addItem("Mean PSD (Ch1 + Ch2) / 2", "mean")
        self.combine_combo.addItem("Channel 1 Only", "ch1")
        self.combine_combo.addItem("Channel 2 Only", "ch2")
        self.combine_combo.currentIndexChanged.connect(self._on_cfg_changed)
        t1_form.addRow("Combine Electrodes:", self.combine_combo)

        self.spin_psd_win = self._dspin(self.cfg.psd_window_s, 1.0, 10.0, 0.5, 1)
        self.spin_psd_win.valueChanged.connect(self._on_cfg_changed)
        t1_form.addRow("PSD / CCA Win (s):", self.spin_psd_win)

        self.spin_disp_win = self._dspin(self.cfg.display_window_s, 4.0, 60.0, 1.0, 1)
        self.spin_disp_win.valueChanged.connect(self._on_cfg_changed)
        t1_form.addRow("Waveform Window (s):", self.spin_disp_win)
        t1_lay.addLayout(t1_form)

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
        t1_lay.addWidget(self.adv_filter_box)
        t1_lay.addStretch(1)
        self.settings_tabs.addTab(tab_eeg, "EEG & Filters")

        # TAB 2: Conceptual Detectors (Asymmetry, ERD/ERS, ERP Templates, SSVEP CCA)
        tab_det = QWidget()
        t2_lay = QVBoxLayout(tab_det)
        t2_lay.setSpacing(8)

        asym_box = QGroupBox("1. Hemispheric Asymmetry (Ch1 vs Ch2)")
        af = QFormLayout(asym_box)
        self.asym_band_combo = QComboBox()
        for k, lbl in (("alpha", "Alpha (8–13 Hz)"), ("mu", "Mu (8–12 Hz)"), ("beta", "Beta (13–30 Hz)"), ("theta", "Theta (4–8 Hz)"), ("broadband", "Broadband (1–45 Hz)")):
            self.asym_band_combo.addItem(lbl, k)
        self.asym_band_combo.currentIndexChanged.connect(self._on_asym_cfg_changed)
        af.addRow("Band:", self.asym_band_combo)
        self.asym_formula_combo = QComboBox()
        self.asym_formula_combo.addItem("Log Ratio: ln(P_Ch2) - ln(P_Ch1)", "log_diff")
        self.asym_formula_combo.addItem("Normalized: (Ch2 - Ch1)/(Ch2 + Ch1)", "norm_diff")
        self.asym_formula_combo.currentIndexChanged.connect(self._on_asym_cfg_changed)
        af.addRow("Formula:", self.asym_formula_combo)
        t2_lay.addWidget(asym_box)

        erd_box = QGroupBox("2. ERD / ERS (Event-Related Desynchronization)")
        ef = QFormLayout(erd_box)
        self.erd_band_combo = QComboBox()
        for k, lbl in (("mu", "Mu (8–12 Hz)"), ("alpha", "Alpha (8–13 Hz)"), ("smr", "SMR (12–15 Hz)"), ("beta", "Beta (13–30 Hz)"), ("theta", "Theta (4–8 Hz)"), ("custom", "Custom Band")):
            self.erd_band_combo.addItem(lbl, k)
        self.erd_band_combo.currentIndexChanged.connect(self._on_erd_cfg_changed)
        ef.addRow("Band:", self.erd_band_combo)
        erd_cust_row = QHBoxLayout()
        self.erd_lo_spin = self._dspin(8.0, 0.5, 60.0, 0.5, 1)
        self.erd_hi_spin = self._dspin(12.0, 1.0, 80.0, 0.5, 1)
        self.erd_lo_spin.valueChanged.connect(self._on_erd_cfg_changed)
        self.erd_hi_spin.valueChanged.connect(self._on_erd_cfg_changed)
        erd_cust_row.addWidget(QLabel("Lo:"))
        erd_cust_row.addWidget(self.erd_lo_spin)
        erd_cust_row.addWidget(QLabel("Hi:"))
        erd_cust_row.addWidget(self.erd_hi_spin)
        ef.addRow("Custom Hz:", erd_cust_row)
        self.btn_erd_base = QPushButton("Capture Resting Baseline Now")
        self.btn_erd_base.clicked.connect(self._on_capture_erd_baseline)
        self.lbl_erd_base = QLabel("Baseline: unset (run Calibrate or Capture)")
        ef.addRow(self.btn_erd_base)
        ef.addRow(self.lbl_erd_base)
        t2_lay.addWidget(erd_box)

        erp_box = QGroupBox("3. Adaptive ERP / Waveform Template Matcher")
        pf = QFormLayout(erp_box)
        erp_row = QHBoxLayout()
        self.erp_preset_combo = QComboBox()
        for name in CANONICAL_ERP_PRESETS:
            self.erp_preset_combo.addItem(name, name)
        self.erp_preset_combo.addItem("Custom Vector", "Custom Vector")
        self.erp_preset_combo.currentIndexChanged.connect(self._on_erp_inline_changed)
        self.btn_erp_edit = QPushButton("Edit / Custom Vector...")
        self.btn_erp_edit.clicked.connect(self._open_erp_dialog)
        erp_row.addWidget(self.erp_preset_combo, 1)
        erp_row.addWidget(self.btn_erp_edit)
        pf.addRow("Template:", erp_row)

        self.spin_erp_prior = self._dspin(self.cfg.erp.prior_weight, 0.0, 1.0, 0.05, 2)
        self.spin_erp_prior.valueChanged.connect(self._on_erp_inline_changed)
        pf.addRow("Bayesian Prior Weight:", self.spin_erp_prior)

        erp_opt = QHBoxLayout()
        self.cb_erp_online = QCheckBox("Online EMA Anneal")
        self.cb_erp_online.setChecked(self.cfg.erp.online_adapt)
        self.cb_erp_online.toggled.connect(self._on_erp_inline_changed)
        self.btn_erp_reset = QPushButton("Reset Prior")
        self.btn_erp_reset.clicked.connect(self._on_erp_reset_prior)
        erp_opt.addWidget(self.cb_erp_online)
        erp_opt.addWidget(self.btn_erp_reset)
        pf.addRow(erp_opt)
        t2_lay.addWidget(erp_box)

        cca_box = QGroupBox("4. Calibration-Free SSVEP CCA")
        cf = QFormLayout(cca_box)
        self.ssvep_freqs_edit = QLineEdit("10, 12, 15")
        self.ssvep_freqs_edit.editingFinished.connect(self._on_ssvep_cfg_changed)
        cf.addRow("Stim Freqs (Hz):", self.ssvep_freqs_edit)
        cca_row = QHBoxLayout()
        self.ssvep_target_spin = self._dspin(self.cfg.ssvep.target_freq_hz, 1.0, 50.0, 1.0, 1)
        self.ssvep_target_spin.valueChanged.connect(self._on_ssvep_cfg_changed)
        self.ssvep_harm_spin = QSpinBox()
        self.ssvep_harm_spin.setRange(1, 5)
        self.ssvep_harm_spin.setValue(int(self.cfg.ssvep.n_harmonics))
        self.ssvep_harm_spin.valueChanged.connect(self._on_ssvep_cfg_changed)
        cca_row.addWidget(QLabel("Target:"))
        cca_row.addWidget(self.ssvep_target_spin)
        cca_row.addWidget(QLabel("Harm:"))
        cca_row.addWidget(self.ssvep_harm_spin)
        cf.addRow("Target & Harmonics:", cca_row)
        t2_lay.addWidget(cca_box)
        t2_lay.addStretch(1)
        self.settings_tabs.addTab(tab_det, "Detectors")

        # TAB 3: Supervised ML / Neural Net Classifier (Shrinkage LDA / Riemannian MDM / Compact EEGNet)
        tab_ml = QWidget()
        t3_lay = QVBoxLayout(tab_ml)
        t3_lay.setSpacing(8)

        ml_box = QGroupBox("Online 2-Class Classifier & Neural Net")
        mf = QVBoxLayout(ml_box)
        m_row = QHBoxLayout()
        m_row.addWidget(QLabel("Model:"))
        self.ml_model_combo = QComboBox()
        self.ml_model_combo.addItem("Shrinkage LDA (16 Spectral+Asym)", "shrinkage_lda")
        self.ml_model_combo.addItem("Riemannian MDM (2x2 SPD Cov)", "riemannian_mdm")
        self.ml_model_combo.addItem("Compact EEGNet (PyTorch CPU)", "eegnet")
        self.ml_model_combo.currentIndexChanged.connect(self._on_ml_model_changed)
        m_row.addWidget(self.ml_model_combo, 1)
        mf.addLayout(m_row)

        tr_row1 = QHBoxLayout()
        self.btn_add_c0 = QPushButton("+ Add Class 0 Trial")
        self.btn_add_c0.clicked.connect(lambda: self._on_add_ml_trial(0))
        self.btn_add_c1 = QPushButton("+ Add Class 1 Trial")
        self.btn_add_c1.clicked.connect(lambda: self._on_add_ml_trial(1))
        tr_row1.addWidget(self.btn_add_c0)
        tr_row1.addWidget(self.btn_add_c1)
        mf.addLayout(tr_row1)

        tr_row2 = QHBoxLayout()
        self.btn_ml_train = QPushButton("Train & Cross-Validate")
        self.btn_ml_train.clicked.connect(self._on_train_ml)
        self.btn_ml_clear = QPushButton("Clear Trials")
        self.btn_ml_clear.clicked.connect(self._on_clear_ml)
        tr_row2.addWidget(self.btn_ml_train, 2)
        tr_row2.addWidget(self.btn_ml_clear, 1)
        mf.addLayout(tr_row2)

        tr_row3 = QHBoxLayout()
        self.btn_ml_save = QPushButton("Save Weights...")
        self.btn_ml_save.clicked.connect(self._on_save_ml_weights)
        self.btn_ml_load = QPushButton("Load Weights...")
        self.btn_ml_load.clicked.connect(self._on_load_ml_weights)
        tr_row3.addWidget(self.btn_ml_save)
        tr_row3.addWidget(self.btn_ml_load)
        mf.addLayout(tr_row3)

        self.lbl_ml_status = QLabel("Untrained (C0=0, C1=0). Add >=3 trials per class.")
        self.lbl_ml_status.setWordWrap(True)
        mf.addWidget(self.lbl_ml_status)
        t3_lay.addWidget(ml_box)

        eval_box = QGroupBox("New-Trial Generalization Check (Train CV vs Live)")
        ev_lay = QVBoxLayout(eval_box)
        ev_btns = QHBoxLayout()
        self.btn_eval_c0 = QPushButton("Test True=0")
        self.btn_eval_c0.clicked.connect(lambda: self._on_eval_ml(0))
        self.btn_eval_c1 = QPushButton("Test True=1")
        self.btn_eval_c1.clicked.connect(lambda: self._on_eval_ml(1))
        self.btn_eval_reset = QPushButton("Reset")
        self.btn_eval_reset.clicked.connect(self._on_reset_ml_eval)
        ev_btns.addWidget(self.btn_eval_c0)
        ev_btns.addWidget(self.btn_eval_c1)
        ev_btns.addWidget(self.btn_eval_reset)
        ev_lay.addLayout(ev_btns)
        self.lbl_ml_eval = QLabel("Live New-Trial Accuracy: -- (0/0)")
        self.lbl_ml_eval.setWordWrap(True)
        ev_lay.addWidget(self.lbl_ml_eval)
        t3_lay.addWidget(eval_box)
        t3_lay.addStretch(1)
        self.settings_tabs.addTab(tab_ml, "ML / NN")

        # TAB 4: Configurable Eye-Blink & Artifact Gate
        tab_blink = QWidget()
        t4_lay = QVBoxLayout(tab_blink)
        bform = QFormLayout()
        bform.setVerticalSpacing(4)

        self.cb_blink_enable = QCheckBox("Enable Configurable Blink Detector")
        self.cb_blink_enable.setChecked(self.cfg.blink.enabled)
        self.cb_blink_enable.toggled.connect(self._on_blink_cfg_changed)
        bform.addRow(self.cb_blink_enable)

        bp_row = QHBoxLayout()
        self.blink_bp_lo_spin = self._dspin(self.cfg.blink.bp_low_hz, 0.1, 10.0, 0.1, 1)
        self.blink_bp_hi_spin = self._dspin(self.cfg.blink.bp_high_hz, 1.0, 25.0, 0.5, 1)
        self.blink_bp_lo_spin.valueChanged.connect(self._on_blink_cfg_changed)
        self.blink_bp_hi_spin.valueChanged.connect(self._on_blink_cfg_changed)
        bp_row.addWidget(QLabel("Lo:"))
        bp_row.addWidget(self.blink_bp_lo_spin)
        bp_row.addWidget(QLabel("Hi:"))
        bp_row.addWidget(self.blink_bp_hi_spin)
        bform.addRow("EOG Bandpass (Hz):", bp_row)

        self.blink_amp_spin = self._dspin(self.cfg.blink.amp_threshold_uv, 10.0, 1000.0, 5.0, 0)
        self.blink_amp_spin.valueChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("Amplitude Min (uV):", self.blink_amp_spin)

        self.blink_pol_combo = QComboBox()
        self.blink_pol_combo.addItem("Both (+/-)", "both")
        self.blink_pol_combo.addItem("Positive Only (+)", "positive")
        self.blink_pol_combo.addItem("Negative Only (-)", "negative")
        self.blink_pol_combo.currentIndexChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("Polarity:", self.blink_pol_combo)

        dur_row = QHBoxLayout()
        self.blink_min_dur_spin = self._dspin(self.cfg.blink.min_duration_ms, 15.0, 500.0, 10.0, 0)
        self.blink_max_dur_spin = self._dspin(self.cfg.blink.max_duration_ms, 100.0, 2000.0, 25.0, 0)
        self.blink_min_dur_spin.valueChanged.connect(self._on_blink_cfg_changed)
        self.blink_max_dur_spin.valueChanged.connect(self._on_blink_cfg_changed)
        dur_row.addWidget(QLabel("Min:"))
        dur_row.addWidget(self.blink_min_dur_spin)
        dur_row.addWidget(QLabel("Max:"))
        dur_row.addWidget(self.blink_max_dur_spin)
        bform.addRow("Duration Range (ms):", dur_row)

        self.blink_slope_spin = self._dspin(self.cfg.blink.min_slope_uv_per_s, 0.0, 5000.0, 20.0, 0)
        self.blink_slope_spin.valueChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("Min Slope (uV/s):", self.blink_slope_spin)

        self.blink_corr_spin = self._dspin(self.cfg.blink.template_corr_threshold, 0.0, 0.98, 0.05, 2)
        self.blink_corr_spin.valueChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("Template Corr Min:", self.blink_corr_spin)

        tm_row = QHBoxLayout()
        self.blink_refrac_spin = self._dspin(self.cfg.blink.refractory_ms, 50.0, 2000.0, 25.0, 0)
        self.blink_hold_spin = self._dspin(self.cfg.blink.hold_pad_ms, 0.0, 2500.0, 50.0, 0)
        self.blink_refrac_spin.valueChanged.connect(self._on_blink_cfg_changed)
        self.blink_hold_spin.valueChanged.connect(self._on_blink_cfg_changed)
        tm_row.addWidget(QLabel("Refrac:"))
        tm_row.addWidget(self.blink_refrac_spin)
        tm_row.addWidget(QLabel("Hold:"))
        tm_row.addWidget(self.blink_hold_spin)
        bform.addRow("Refractory / Hold (ms):", tm_row)

        self.blink_emg_spin = self._dspin(self.cfg.blink.emg_ratio_threshold, 0.1, 2.0, 0.05, 2)
        self.blink_emg_spin.valueChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("EMG Ratio Limit:", self.blink_emg_spin)

        self.blink_action_combo = QComboBox()
        self.blink_action_combo.addItem("Freeze Control Value", "freeze")
        self.blink_action_combo.addItem("Zero Control Value (0.0)", "zero")
        self.blink_action_combo.addItem("Flag Only (No Gate)", "flag_only")
        self.blink_action_combo.currentIndexChanged.connect(self._on_blink_cfg_changed)
        bform.addRow("Gate Action:", self.blink_action_combo)

        t4_lay.addLayout(bform)
        self.lbl_blink_stats = QLabel("Blinks: 0 (0.0 /min) | Last dur: -- ms, r=--")
        self.lbl_blink_stats.setWordWrap(True)
        t4_lay.addWidget(self.lbl_blink_stats)
        t4_lay.addStretch(1)
        self.settings_tabs.addTab(tab_blink, "Blink & Artifacts")

        right_lay.addWidget(self.settings_tabs, 1)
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
        self.lbl_alpha.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {c_alpha};")
        self.lbl_beta.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {c_beta};")
        self.lbl_theta.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {c_theta};")
        self.lbl_ctrl_val.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {c_ok};")
        for card in self._filter_cards.values():
            card.apply_theme(dark)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self._apply_theme_styles()
        super().changeEvent(event)

    @staticmethod
    def _kpi_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 14px; font-weight: 700;")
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
        self.blink_scatter.setVisible(show_sig and show_feat)
        self.erp_scatter.setVisible(show_sig and show_feat)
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
        cfg.ssvep.window_s = cfg.psd_window_s
        cfg.display_window_s = float(self.spin_disp_win.value())
        if self._follow_live_x:
            self._view_span_x = cfg.display_window_s
        self._engine.update_config(cfg, rebuild_filters=False)

    # --- Conceptual Detector Handlers ---
    def _on_asym_cfg_changed(self) -> None:
        self.cfg.asymmetry.band = str(self.asym_band_combo.currentData() or "alpha")
        self.cfg.asymmetry.formula = str(self.asym_formula_combo.currentData() or "log_diff")
        self._engine.update_asymmetry_config(self.cfg.asymmetry)

    def _on_erd_cfg_changed(self) -> None:
        band = str(self.erd_band_combo.currentData() or "mu")
        self.cfg.erd.band_preset = band
        self.cfg.erd.low_hz = float(self.erd_lo_spin.value())
        self.cfg.erd.high_hz = float(self.erd_hi_spin.value())
        is_cust = band == "custom"
        self.erd_lo_spin.setEnabled(is_cust)
        self.erd_hi_spin.setEnabled(is_cust)
        self._engine.update_erd_config(self.cfg.erd)

    def _on_capture_erd_baseline(self) -> None:
        pw = self._engine.capture_erd_baseline()
        self.lbl_erd_base.setText(f"Baseline captured: {pw:.2f} uV^2")

    def _on_erp_inline_changed(self) -> None:
        name = str(self.erp_preset_combo.currentData() or "P300")
        self.cfg.erp.preset_name = name
        if name in CANONICAL_ERP_PRESETS:
            self.cfg.erp.window_ms = float(CANONICAL_ERP_PRESETS[name]["window_ms"])
        self.cfg.erp.prior_weight = float(self.spin_erp_prior.value())
        self.cfg.erp.online_adapt = self.cb_erp_online.isChecked()
        self._engine.update_erp_config(self.cfg.erp, preserve_adapted=False)

    def _on_erp_reset_prior(self) -> None:
        self._engine.reset_erp_to_prior()
        self.status_lbl.setText("Active ERP template reset to prior.")

    def _apply_erp_from_dialog(self, new_cfg: ERPTemplateConfig) -> None:
        self._engine.update_erp_config(copy.deepcopy(new_cfg), preserve_adapted=False)
        widgets = (self.erp_preset_combo, self.spin_erp_prior, self.cb_erp_online)
        for w in widgets:
            w.blockSignals(True)
        try:
            idx = self.erp_preset_combo.findData(new_cfg.preset_name)
            if idx >= 0:
                self.erp_preset_combo.setCurrentIndex(idx)
            self.spin_erp_prior.setValue(new_cfg.prior_weight)
            self.cb_erp_online.setChecked(new_cfg.online_adapt)
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _open_erp_dialog(self) -> ERPTemplateDialog:
        dlg = ERPTemplateDialog(
            self.cfg.erp,
            self._fs,
            get_adapted_fn=self._engine.get_erp_templates,
            parent=self,
        )
        dlg.config_applied.connect(self._apply_erp_from_dialog)
        dlg.reset_prior_requested.connect(self._on_erp_reset_prior)
        self._erp_dialog = dlg
        dlg.show()
        return dlg

    def _on_ssvep_cfg_changed(self) -> None:
        raw_txt = self.ssvep_freqs_edit.text().replace(";", ",")
        parsed: list[float] = []
        for tok in raw_txt.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = float(tok)
                if 1.0 <= val <= 80.0:
                    parsed.append(val)
            except ValueError:
                pass
        if parsed:
            self.cfg.ssvep.stim_freqs_hz = parsed
        self.cfg.ssvep.target_freq_hz = float(self.ssvep_target_spin.value())
        self.cfg.ssvep.n_harmonics = int(self.ssvep_harm_spin.value())
        self._engine.update_ssvep_config(self.cfg.ssvep)

    # --- ML / NN Classifier Handlers ---
    def _refresh_ml_labels(self) -> None:
        st = self._engine.get_ml_status()
        self.lbl_ml_status.setText(st["status_msg"])
        ev_tot = st["eval_total"]
        ev_acc = st["eval_accuracy"]
        cv_str = f"{100 * st['cv_accuracy']:.1f}%" if st["cv_accuracy"] is not None else "--"
        ev_str = f"{100 * ev_acc:.1f}% ({st['eval_correct']}/{ev_tot})" if ev_acc is not None else "-- (0/0)"
        self.lbl_ml_eval.setText(f"Train CV: {cv_str}  |  Live New-Trial: {ev_str}")

    def _on_ml_model_changed(self) -> None:
        self._engine.set_ml_model_type(str(self.ml_model_combo.currentData() or "shrinkage_lda"))
        self._refresh_ml_labels()

    def _on_add_ml_trial(self, label: int) -> None:
        n0, n1 = self._engine.add_ml_trial(label)
        self.lbl_ml_status.setText(f"Captured trials: C0={n0}, C1={n1}. Click Train when >=3 each.")

    def _on_train_ml(self) -> None:
        try:
            self._engine.train_ml_classifier()
        except Exception as exc:
            QMessageBox.warning(self, "Classifier Training", str(exc))
        self._refresh_ml_labels()

    def _on_clear_ml(self) -> None:
        self._engine.clear_ml_trials()
        self._refresh_ml_labels()

    def _on_eval_ml(self, true_label: int) -> None:
        self._engine.record_ml_eval(true_label)
        self._refresh_ml_labels()

    def _on_reset_ml_eval(self) -> None:
        self._engine.reset_ml_eval()
        self._refresh_ml_labels()

    def _on_save_ml_weights(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Save Classifier Weights", str(self._last_dir / "eeg_classifier.json"), "JSON (*.json)")
        if not chosen:
            return
        try:
            out = self._engine.save_ml_weights(Path(chosen))
            self._last_dir = out.parent
        except Exception as exc:
            QMessageBox.warning(self, "Save Weights", str(exc))

    def _on_load_ml_weights(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Load Classifier Weights", str(self._last_dir), "JSON (*.json)")
        if not chosen:
            return
        st = self._engine.load_ml_weights(Path(chosen))
        idx = self.ml_model_combo.findData(st["model_type"])
        if idx >= 0:
            self.ml_model_combo.blockSignals(True)
            self.ml_model_combo.setCurrentIndex(idx)
            self.ml_model_combo.blockSignals(False)
        self._refresh_ml_labels()

    # --- Blink Detector Handlers ---
    def _on_blink_cfg_changed(self) -> None:
        b = self.cfg.blink
        b.enabled = self.cb_blink_enable.isChecked()
        b.bp_low_hz = float(self.blink_bp_lo_spin.value())
        b.bp_high_hz = max(b.bp_low_hz + 0.5, float(self.blink_bp_hi_spin.value()))
        b.amp_threshold_uv = float(self.blink_amp_spin.value())
        b.polarity = str(self.blink_pol_combo.currentData() or "both")
        b.min_duration_ms = float(self.blink_min_dur_spin.value())
        b.max_duration_ms = max(b.min_duration_ms + 20.0, float(self.blink_max_dur_spin.value()))
        b.min_slope_uv_per_s = float(self.blink_slope_spin.value())
        b.template_corr_threshold = float(self.blink_corr_spin.value())
        b.refractory_ms = float(self.blink_refrac_spin.value())
        b.hold_pad_ms = float(self.blink_hold_spin.value())
        b.emg_ratio_threshold = float(self.blink_emg_spin.value())
        b.action = str(self.blink_action_combo.currentData() or "freeze")
        self._engine.update_blink_config(b)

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

    def _sync_all_ui_from_cfg(self) -> None:
        self._sync_control_ui_from_cfg()
        b = self.cfg.blink
        widgets: tuple[Any, ...] = (
            self.cb_preprocessed, self.cb_remove_dc, self.cb_notch, self.combine_combo,
            self.spin_psd_win, self.spin_disp_win,
            self.asym_band_combo, self.asym_formula_combo,
            self.erd_band_combo, self.erd_lo_spin, self.erd_hi_spin,
            self.erp_preset_combo, self.spin_erp_prior, self.cb_erp_online,
            self.ssvep_freqs_edit, self.ssvep_target_spin, self.ssvep_harm_spin,
            self.ml_model_combo,
            self.cb_blink_enable, self.blink_bp_lo_spin, self.blink_bp_hi_spin,
            self.blink_amp_spin, self.blink_pol_combo, self.blink_min_dur_spin,
            self.blink_max_dur_spin, self.blink_slope_spin, self.blink_corr_spin,
            self.blink_refrac_spin, self.blink_hold_spin, self.blink_emg_spin,
            self.blink_action_combo,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self.cb_preprocessed.setChecked(self.cfg.input_already_preprocessed)
            self.cb_remove_dc.setChecked(self.cfg.remove_dc_offset)
            self.cb_notch.setChecked(self.cfg.notch_50hz)
            self.cb_notch.setEnabled(not self.cfg.input_already_preprocessed)
            for cb, val in (
                (self.combine_combo, self.cfg.channel_combine_mode),
                (self.asym_band_combo, self.cfg.asymmetry.band),
                (self.asym_formula_combo, self.cfg.asymmetry.formula),
                (self.erd_band_combo, self.cfg.erd.band_preset),
                (self.erp_preset_combo, self.cfg.erp.preset_name),
                (self.ml_model_combo, self.cfg.ml_model_type),
                (self.blink_pol_combo, b.polarity),
                (self.blink_action_combo, b.action),
            ):
                idx = cb.findData(val)
                if idx >= 0:
                    cb.setCurrentIndex(idx)

            self.spin_psd_win.setValue(self.cfg.psd_window_s)
            self.spin_disp_win.setValue(self.cfg.display_window_s)
            self.erd_lo_spin.setValue(self.cfg.erd.low_hz)
            self.erd_hi_spin.setValue(self.cfg.erd.high_hz)
            self.erd_lo_spin.setEnabled(self.cfg.erd.band_preset == "custom")
            self.erd_hi_spin.setEnabled(self.cfg.erd.band_preset == "custom")
            if self.cfg.erd.baseline_power:
                self.lbl_erd_base.setText(f"Baseline: {self.cfg.erd.baseline_power:.2f} uV^2")
            self.spin_erp_prior.setValue(self.cfg.erp.prior_weight)
            self.cb_erp_online.setChecked(self.cfg.erp.online_adapt)
            self.ssvep_freqs_edit.setText(", ".join(f"{x:g}" for x in self.cfg.ssvep.stim_freqs_hz))
            self.ssvep_target_spin.setValue(self.cfg.ssvep.target_freq_hz)
            self.ssvep_harm_spin.setValue(int(self.cfg.ssvep.n_harmonics))

            self.cb_blink_enable.setChecked(b.enabled)
            self.blink_bp_lo_spin.setValue(b.bp_low_hz)
            self.blink_bp_hi_spin.setValue(b.bp_high_hz)
            self.blink_amp_spin.setValue(b.amp_threshold_uv)
            self.blink_min_dur_spin.setValue(b.min_duration_ms)
            self.blink_max_dur_spin.setValue(b.max_duration_ms)
            self.blink_slope_spin.setValue(b.min_slope_uv_per_s)
            self.blink_corr_spin.setValue(b.template_corr_threshold)
            self.blink_refrac_spin.setValue(b.refractory_ms)
            self.blink_hold_spin.setValue(b.hold_pad_ms)
            self.blink_emg_spin.setValue(b.emg_ratio_threshold)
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
            self._sync_all_ui_from_cfg()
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

            if show_sig and show_feat:
                if gd["blinks"]:
                    self.blink_scatter.setData(x=[p[0] for p in gd["blinks"]], y=[p[1] for p in gd["blinks"]])
                else:
                    self.blink_scatter.setData(x=[], y=[])
                if gd["erp_matches"]:
                    self.erp_scatter.setData(x=[p[0] for p in gd["erp_matches"]], y=[p[1] for p in gd["erp_matches"]])
                else:
                    self.erp_scatter.setData(x=[], y=[])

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

        # Right-panel KPIs always stay live
        self.lbl_alpha.setText(f"{100.0 * s.alpha_rel:4.1f} %")
        self.lbl_beta.setText(f"{100.0 * s.beta_rel:4.1f} %")
        self.lbl_theta.setText(f"{100.0 * s.theta_rel:4.1f} %")
        self.lbl_engage.setText(f"{s.engagement_idx:.2f}")
        self.lbl_asym.setText(f"{s.band_asymmetry:+.2f}")
        self.lbl_erd.setText(f"{s.erd_ers_pct:+.1f} %" if self.cfg.erd.baseline_power else "-- %")
        self.lbl_erp.setText(f"{s.erp_template_corr:+.2f}")
        self.lbl_cca.setText(f"{s.ssvep_cca_target:.2f} ({s.ssvep_winner_hz:g}Hz)")
        self.lbl_ml_kpi.setText(f"{s.ml_class1_prob:.2f}")
        self.lbl_blink_kpi.setText(f"{s.blink_count} ({s.blink_rate_per_min:.1f}/m)")
        self.lbl_blink_stats.setText(
            f"Blinks: {s.blink_count} ({s.blink_rate_per_min:.1f} /min) | "
            f"Last dur: {s.last_blink_dur_ms:.0f} ms, r={s.last_blink_corr:.2f}"
        )

        if s.artifact_flag > 0.5:
            kind = last_ev.kind if last_ev is not None else "ARTIFACT"
            self.lbl_quality.setText(f"{kind} ({int(round(100 * s.signal_quality))}%)")
            self.lbl_quality.setStyleSheet("font-size: 13px; font-weight: 700; color: #dc2626;")
        else:
            self.lbl_quality.setText(f"CLEAN ({int(round(100 * s.signal_quality))}%)")
            self.lbl_quality.setStyleSheet("font-size: 13px; font-weight: 700; color: #059669;")

        self.ctrl_bar.setValue(int(round(max(0.0, min(1.0, s.neurofeedback_norm)) * 1000)))
        self.lbl_ctrl_val.setText(f"{s.neurofeedback_norm:.2f}")
        if not cal_active:
            self._update_status_text(t_latest)

    def save_calibration_to_path(self, path: Path) -> Path:
        return self._engine.save_calibration(Path(path))

    def load_calibration_from_path(self, path: Path) -> None:
        self._engine.load_calibration(Path(path))
        self._last_cal_version = self._engine.calibration_version
        self._sync_all_ui_from_cfg()
        self._rebuild_filter_cards()
        self.lbl_cal_status.setText("Loaded saved neurofeedback config & calibration.")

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
        if self._erp_dialog is not None:
            self._erp_dialog.close()
        self.stop_stream()
        super().closeEvent(event)
