"""Interactive ERP & Custom Waveform Template Editor Dialog for Neurofeedback Studio."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .detectors_conceptual import (
    CANONICAL_ERP_PRESETS,
    build_erp_prior_template,
    format_control_points_text,
    parse_custom_template_vector,
)
from .models import ERPTemplateConfig


class ERPTemplateDialog(QDialog):
    """Edit canonical ERP presets, manipulate timing/polarity, or supply custom `(t, V)` vectors."""

    config_applied = pyqtSignal(object)  # emits updated ERPTemplateConfig
    reset_prior_requested = pyqtSignal()

    def __init__(
        self,
        cfg: ERPTemplateConfig,
        fs: float,
        get_adapted_fn: Callable[[], tuple[np.ndarray, np.ndarray, int]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ERP & Waveform Template Designer (Presets + Custom Vector)")
        self.resize(840, 620)
        self._cfg = copy.deepcopy(cfg)
        self._fs = max(float(fs), 10.0)
        self._get_adapted_fn = get_adapted_fn

        self._build_ui()
        self._load_cfg_into_ui(self._cfg)
        self._refresh_preview()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setSpacing(12)

        # Left pane: Live waveform preview + Vector Editor
        left = QVBoxLayout()
        left.setSpacing(8)

        self.preview_plot = pg.PlotWidget(background="w")
        self.preview_plot.setMinimumHeight(250)
        self.preview_plot.showGrid(x=True, y=True, alpha=0.25)
        self.preview_plot.setTitle("Prior (Dashed Gray) vs. Active / Adapted Template (Blue)", color="#111827")
        self.preview_plot.setLabel("bottom", "Time Window (ms)")
        self.preview_plot.setLabel("left", "Normalized Amplitude")
        self.preview_plot.addLine(y=0.0, pen=pg.mkPen("#9ca3af", width=1.0, style=Qt.PenStyle.DotLine))
        self.prior_curve = self.preview_plot.plot(
            pen=pg.mkPen("#6b7280", width=2.0, style=Qt.PenStyle.DashLine), name="Prior"
        )
        self.active_curve = self.preview_plot.plot(pen=pg.mkPen("#1d4ed8", width=2.4), name="Active")
        left.addWidget(self.preview_plot, 1)

        vec_box = QGroupBox("Custom Template Vector: `time_ms, voltage` pairs OR comma-separated voltages")
        vec_lay = QVBoxLayout(vec_box)
        self.lbl_desc = QLabel("")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet("color: #4b5563; font-size: 11px;")
        vec_lay.addWidget(self.lbl_desc)

        self.vec_edit = QPlainTextEdit()
        self.vec_edit.setMaximumHeight(165)
        self.vec_edit.setPlaceholderText("e.g.\n0.0, 0.0\n100.0, -0.2\n170.0, -1.0\n260.0, +0.2\n400.0, 0.0")
        vec_lay.addWidget(self.vec_edit)

        vec_btns = QHBoxLayout()
        self.btn_apply_vec = QPushButton("Apply Vector Text")
        self.btn_apply_vec.clicked.connect(self._on_apply_vector_text)
        self.btn_load_csv = QPushButton("Load CSV...")
        self.btn_load_csv.clicked.connect(self._on_load_csv)
        self.btn_export_csv = QPushButton("Export CSV...")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        vec_btns.addWidget(self.btn_apply_vec)
        vec_btns.addWidget(self.btn_load_csv)
        vec_btns.addWidget(self.btn_export_csv)
        vec_lay.addLayout(vec_btns)
        left.addWidget(vec_box)
        root.addLayout(left, 3)

        # Right pane: Preset, Parametric Shape, Bayesian & Detection Params
        right = QVBoxLayout()
        right.setSpacing(8)

        shape_box = QGroupBox("Preset & Parametric Manipulation")
        sform = QFormLayout(shape_box)

        self.preset_combo = QComboBox()
        for name in CANONICAL_ERP_PRESETS:
            self.preset_combo.addItem(name, name)
        self.preset_combo.addItem("Custom Vector", "Custom Vector")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        sform.addRow("Preset:", self.preset_combo)

        self.pol_combo = QComboBox()
        self.pol_combo.addItem("As Defined (+1)", 1)
        self.pol_combo.addItem("Inverted (-1)", -1)
        self.pol_combo.currentIndexChanged.connect(self._on_param_changed)
        sform.addRow("Polarity:", self.pol_combo)

        self.spin_win = self._dspin(600.0, 60.0, 2000.0, 20.0, 0)
        self.spin_win.valueChanged.connect(self._on_param_changed)
        sform.addRow("Window (ms):", self.spin_win)

        self.spin_shift = self._dspin(0.0, -400.0, 400.0, 10.0, 0)
        self.spin_shift.valueChanged.connect(self._on_param_changed)
        sform.addRow("Latency Shift (ms):", self.spin_shift)

        self.spin_width = self._dspin(1.0, 0.35, 2.50, 0.05, 2)
        self.spin_width.valueChanged.connect(self._on_param_changed)
        sform.addRow("Width Scale:", self.spin_width)
        right.addWidget(shape_box)

        adapt_box = QGroupBox("Bayesian Prior & Online Annealing")
        aform = QFormLayout(adapt_box)
        self.spin_prior_w = self._dspin(0.50, 0.0, 1.0, 0.05, 2)
        self.spin_prior_w.valueChanged.connect(self._on_param_changed)
        aform.addRow("Prior Weight (0–1):", self.spin_prior_w)

        self.cb_online = QCheckBox("Online EMA Adaptation (during task)")
        self.cb_online.toggled.connect(self._on_param_changed)
        aform.addRow(self.cb_online)

        self.spin_ema_lr = self._dspin(0.08, 0.01, 0.40, 0.01, 2)
        self.spin_ema_lr.valueChanged.connect(self._on_param_changed)
        aform.addRow("EMA Learning Rate:", self.spin_ema_lr)

        self.spin_corr = self._dspin(0.65, 0.20, 0.98, 0.05, 2)
        self.spin_corr.valueChanged.connect(self._on_param_changed)
        aform.addRow("Match Corr Min:", self.spin_corr)

        self.spin_amp = self._dspin(12.0, 1.0, 500.0, 2.0, 1)
        self.spin_amp.valueChanged.connect(self._on_param_changed)
        aform.addRow("Min Amp (uV ptp):", self.spin_amp)

        self.spin_refrac = self._dspin(0.45, 0.10, 5.0, 0.05, 2)
        self.spin_refrac.valueChanged.connect(self._on_param_changed)
        aform.addRow("Refractory (s):", self.spin_refrac)
        right.addWidget(adapt_box)

        self.lbl_adapt_status = QLabel("Adapted updates: 0")
        right.addWidget(self.lbl_adapt_status)
        right.addStretch(1)

        btn_row = QHBoxLayout()
        self.btn_reset_prior = QPushButton("Reset Active -> Prior")
        self.btn_reset_prior.clicked.connect(self._on_reset_prior)
        self.btn_apply_studio = QPushButton("Apply to Studio")
        self.btn_apply_studio.setStyleSheet("background: #2563eb; color: #ffffff; font-weight: 600; padding: 5px 12px;")
        self.btn_apply_studio.clicked.connect(self._on_apply_studio)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_reset_prior)
        btn_row.addWidget(self.btn_apply_studio)
        btn_row.addWidget(self.btn_close)
        right.addLayout(btn_row)
        root.addLayout(right, 2)

    @staticmethod
    def _dspin(val: float, lo: float, hi: float, step: float, dec: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setValue(float(val))
        return s

    def _load_cfg_into_ui(self, cfg: ERPTemplateConfig) -> None:
        widgets = (
            self.preset_combo, self.pol_combo, self.spin_win, self.spin_shift,
            self.spin_width, self.spin_prior_w, self.cb_online, self.spin_ema_lr,
            self.spin_corr, self.spin_amp, self.spin_refrac,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            idx = self.preset_combo.findData(cfg.preset_name)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
            pidx = self.pol_combo.findData(1 if int(cfg.polarity) >= 0 else -1)
            if pidx >= 0:
                self.pol_combo.setCurrentIndex(pidx)
            self.spin_win.setValue(cfg.window_ms)
            self.spin_shift.setValue(cfg.latency_shift_ms)
            self.spin_width.setValue(cfg.width_scale)
            self.spin_prior_w.setValue(cfg.prior_weight)
            self.cb_online.setChecked(cfg.online_adapt)
            self.spin_ema_lr.setValue(cfg.ema_lr)
            self.spin_corr.setValue(cfg.corr_threshold)
            self.spin_amp.setValue(cfg.amp_min_uv)
            self.spin_refrac.setValue(cfg.refractory_s)
            self.vec_edit.setPlainText(format_control_points_text(cfg))
            self._update_desc()
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _update_desc(self) -> None:
        name = str(self.preset_combo.currentData() or "P300")
        if name == "Custom Vector":
            self.lbl_desc.setText("Using custom `(time_ms, voltage)` vector edited below.")
        else:
            self.lbl_desc.setText(str(CANONICAL_ERP_PRESETS.get(name, {}).get("desc", "")))

    def _sync_cfg_from_controls(self) -> None:
        self._cfg.preset_name = str(self.preset_combo.currentData() or "P300")
        self._cfg.polarity = int(self.pol_combo.currentData() or 1)
        self._cfg.window_ms = float(self.spin_win.value())
        self._cfg.latency_shift_ms = float(self.spin_shift.value())
        self._cfg.width_scale = float(self.spin_width.value())
        self._cfg.prior_weight = float(self.spin_prior_w.value())
        self._cfg.online_adapt = self.cb_online.isChecked()
        self._cfg.ema_lr = float(self.spin_ema_lr.value())
        self._cfg.corr_threshold = float(self.spin_corr.value())
        self._cfg.amp_min_uv = float(self.spin_amp.value())
        self._cfg.refractory_s = float(self.spin_refrac.value())

    def _on_preset_changed(self) -> None:
        name = str(self.preset_combo.currentData() or "P300")
        if name in CANONICAL_ERP_PRESETS:
            self.spin_win.blockSignals(True)
            self.spin_shift.blockSignals(True)
            self.spin_width.blockSignals(True)
            self.spin_win.setValue(float(CANONICAL_ERP_PRESETS[name]["window_ms"]))
            self.spin_shift.setValue(0.0)
            self.spin_width.setValue(1.0)
            self.spin_win.blockSignals(False)
            self.spin_shift.blockSignals(False)
            self.spin_width.blockSignals(False)
        self._sync_cfg_from_controls()
        self.vec_edit.setPlainText(format_control_points_text(self._cfg))
        self._update_desc()
        self._refresh_preview()

    def _on_param_changed(self) -> None:
        self._sync_cfg_from_controls()
        self._refresh_preview()

    def _on_apply_vector_text(self) -> None:
        try:
            t_ms, vals = parse_custom_template_vector(self.vec_edit.toPlainText(), default_window_ms=float(self.spin_win.value()))
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Template Vector", str(exc))
            return

        self._cfg.custom_times_ms = [float(x) for x in t_ms]
        self._cfg.custom_values = [float(v) for v in vals]
        self._cfg.preset_name = "Custom Vector"
        self.preset_combo.blockSignals(True)
        idx = self.preset_combo.findData("Custom Vector")
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self.preset_combo.blockSignals(False)
        if len(t_ms) >= 2 and (t_ms[-1] - t_ms[0]) >= 60.0:
            self.spin_win.blockSignals(True)
            self.spin_win.setValue(float(t_ms[-1] - t_ms[0]))
            self.spin_win.blockSignals(False)
        self._sync_cfg_from_controls()
        self._update_desc()
        self._refresh_preview()

    def _on_load_csv(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Load Custom ERP Vector (CSV/TXT)", "", "CSV/Text (*.csv *.txt)")
        if not chosen:
            return
        self.vec_edit.setPlainText(Path(chosen).read_text(encoding="utf-8", errors="replace"))
        self._on_apply_vector_text()

    def _on_export_csv(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Export ERP Template Curve", "erp_template.csv", "CSV (*.csv)")
        if not chosen:
            return
        t_grid, tmpl = build_erp_prior_template(self._fs, self._cfg)
        lines = ["time_ms,amplitude"] + [f"{t:.3f},{v:.6f}" for t, v in zip(t_grid, tmpl)]
        Path(chosen).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _refresh_preview(self) -> None:
        t_grid, prior = build_erp_prior_template(self._fs, self._cfg)
        self.prior_curve.setData(t_grid, prior)
        if self._get_adapted_fn is not None:
            g_live, active_live, n_upd = self._get_adapted_fn()
            if len(active_live) == len(t_grid) and n_upd > 0:
                self.active_curve.setData(g_live, active_live)
                self.lbl_adapt_status.setText(f"Online/Bayesian adapted updates: {n_upd}")
                return
        self.active_curve.setData(t_grid, prior)
        self.lbl_adapt_status.setText("Previewing prior template (unadapted).")

    def _on_reset_prior(self) -> None:
        self.reset_prior_requested.emit()
        self._refresh_preview()

    def _on_apply_studio(self) -> None:
        self._sync_cfg_from_controls()
        self.config_applied.emit(copy.deepcopy(self._cfg))
        self._refresh_preview()

    def get_config(self) -> ERPTemplateConfig:
        self._sync_cfg_from_controls()
        return copy.deepcopy(self._cfg)
