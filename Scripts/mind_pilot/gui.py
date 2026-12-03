"""PyQt6 + pyqtgraph front-end for MindPilot (same stack as the course Studios)."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox,
                             QProgressBar, QPushButton, QScrollArea, QSlider, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget)

from .actuators import LslOutletActuator, ServoActuator, StepperActuator, list_serial_ports
from .control import Calibration, CalibrationError, MapperConfig
from .decoders import DECODERS, create_decoder
from .engine import BciPipeline, SessionLogger, TickResult
from .game import CorridorGame
from .sources import LslMarkerListener, LslSource, SignalSource, SimulatedSource, discover_streams

TICK_MS = 33
PLOT_EVERY = 2  # redraw plots every N ticks (~15 fps)
RAW_SECONDS = 5.0
FEATURE_SECONDS = 30.0
PREP_S, PHASE_S = 3.0, 8.0


class ValueMeter(QWidget):
    """Big vertical 0-1 bar with on/off threshold marks."""

    def __init__(self) -> None:
        super().__init__()
        self.value, self.active, self.on_thr, self.off_thr = 0.0, False, 0.65, 0.45
        self.label = "ACTIVE"
        self.setMinimumWidth(110)

    def set_state(self, value: float, active: bool) -> None:
        self.value, self.active = value, active
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        bar = QRectF(25, 30, w - 50, h - 70)
        p.fillRect(self.rect(), QColor("#11151f"))
        p.setPen(QColor("#3a4256"))
        p.drawRect(bar)
        fill_h = bar.height() * self.value
        color = QColor("#80ffb4") if self.active else QColor("#4cc9f0")
        p.fillRect(QRectF(bar.left() + 1, bar.bottom() - fill_h, bar.width() - 2, fill_h), color)
        for thr, c in ((self.on_thr, "#ffd166"), (self.off_thr, "#8892a6")):
            y = bar.bottom() - bar.height() * thr
            p.setPen(QColor(c))
            p.drawLine(int(bar.left() - 6), int(y), int(bar.right() + 6), int(y))
        p.setPen(QColor("#e0e6f0"))
        p.setFont(QFont("Sans", 16, QFont.Weight.Bold))
        p.drawText(QRectF(0, 0, w, 28), Qt.AlignmentFlag.AlignCenter, f"{self.value:.2f}")
        p.setFont(QFont("Sans", 9, QFont.Weight.Bold))
        p.setPen(color if self.active else QColor("#8892a6"))
        p.drawText(QRectF(0, h - 36, w, 30), Qt.AlignmentFlag.AlignCenter, self.label if self.active else "idle")
        p.end()


class MainWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace | None = None) -> None:
        super().__init__()
        self.setWindowTitle("MindPilot - BCI Control Hub (BIU BCI Workshop 2026)")
        self.resize(1360, 860)
        self.pipe: BciPipeline | None = None
        self.source: SignalSource | None = None
        self.servo: ServoActuator | None = None
        self.stepper: StepperActuator | None = None
        self.lsl_out: LslOutletActuator | None = None
        self._tick_count = 0
        self._last_tick_wall = time.monotonic()
        self._calib_plan: list[tuple[str, str | None, float, str]] = []
        self._calib_step_end = 0.0
        self._init_args = args
        self._build_ui()
        self.refresh_sources()
        self.refresh_ports()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        if args is not None:
            self._apply_args(args)

    # ================================================================ UI build
    def _build_ui(self) -> None:
        pg.setConfigOptions(antialias=True, background="#11151f", foreground="#c8d0e0")
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.addWidget(self._build_source_box())
        sv.addWidget(self._build_decoder_box())
        sv.addWidget(self._build_calibration_box())
        sv.addWidget(self._build_control_box())
        sv.addWidget(self._build_output_box())
        sv.addWidget(self._build_sim_box())
        sv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)

        # center: tabs with plots + game
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_plots(), "Signals")
        self.game = CorridorGame()
        game_wrap = QWidget()
        gl = QVBoxLayout(game_wrap)
        gl.addWidget(self.game, 1)
        reset = QPushButton("Reset game score")
        reset.clicked.connect(self.game.reset)
        gl.addWidget(reset)
        self.tabs.addTab(game_wrap, "Corridor Flight (game)")

        # right: meter + calibration banner + event log
        right = QWidget()
        rv = QVBoxLayout(right)
        self.meter = ValueMeter()
        rv.addWidget(self.meter, 3)
        rv.addWidget(QLabel("Events"))
        self.event_list = QListWidget()
        rv.addWidget(self.event_list, 2)
        right.setMaximumWidth(260)

        center = QWidget()
        cv = QVBoxLayout(center)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setStyleSheet("font-size: 20px; font-weight: bold; padding: 10px; color: #11151f;"
                                  "background: #ffd166; border-radius: 8px;")
        self.banner.hide()
        self.calib_progress = QProgressBar()
        self.calib_progress.hide()
        cv.addWidget(self.banner)
        cv.addWidget(self.calib_progress)
        cv.addWidget(self.tabs, 1)

        split = QSplitter()
        split.addWidget(scroll)
        split.addWidget(center)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.statusBar().showMessage("Pick a source and press Start. No hardware? Use a Simulator source.")

    def _build_source_box(self) -> QGroupBox:
        box = QGroupBox("1. Signal source")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.currentIndexChanged.connect(self._on_source_selected)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_sources)
        row.addWidget(self.source_combo, 1)
        row.addWidget(refresh)
        v.addLayout(row)
        self.channel_box = QWidget()
        self.channel_layout = QHBoxLayout(self.channel_box)
        self.channel_layout.setContentsMargins(0, 0, 0, 0)
        self.channel_checks: list[QCheckBox] = []
        v.addWidget(QLabel("Channels (Ganglion course wiring: 2 & 4):"))
        v.addWidget(self.channel_box)
        self.studio_events_cb = QCheckBox("Also listen to Neuro/Biofeedback Studio events")
        v.addWidget(self.studio_events_cb)
        self.start_btn = QPushButton("Start")
        self.start_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.start_btn.clicked.connect(self.toggle_running)
        v.addWidget(self.start_btn)
        return box

    def _build_decoder_box(self) -> QGroupBox:
        box = QGroupBox("2. Decoder (what the brain/body does)")
        v = QVBoxLayout(box)
        self.decoder_combo = QComboBox()
        for key, cls in DECODERS.items():
            self.decoder_combo.addItem(cls.title, key)
        self.decoder_combo.currentIndexChanged.connect(self._on_decoder_selected)
        v.addWidget(self.decoder_combo)
        self.decoder_info = QLabel()
        self.decoder_info.setWordWrap(True)
        self.decoder_info.setStyleSheet("color: #8892a6;")
        v.addWidget(self.decoder_info)
        self._on_decoder_selected()
        return box

    def _build_calibration_box(self) -> QGroupBox:
        box = QGroupBox("3. Calibration")
        v = QVBoxLayout(box)
        self.calib_btn = QPushButton(f"Calibrate ({PHASE_S:.0f} s rest + {PHASE_S:.0f} s action)")
        self.calib_btn.clicked.connect(self.start_calibration)
        self.calib_btn.setEnabled(False)
        v.addWidget(self.calib_btn)
        self.calib_label = QLabel("Uncalibrated - using auto-range (conservative).")
        self.calib_label.setWordWrap(True)
        v.addWidget(self.calib_label)
        row = QHBoxLayout()
        save, load = QPushButton("Save..."), QPushButton("Load...")
        save.clicked.connect(self.save_calibration)
        load.clicked.connect(self.load_calibration)
        row.addWidget(save)
        row.addWidget(load)
        v.addLayout(row)
        return box

    def _build_control_box(self) -> QGroupBox:
        box = QGroupBox("4. Control mapping")
        f = QFormLayout(box)
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 3.0)
        self.smooth_spin.setSingleStep(0.1)
        self.smooth_spin.setValue(0.3)
        self.smooth_spin.setSuffix(" s")
        self.on_spin = QDoubleSpinBox()
        self.on_spin.setRange(0.05, 0.99)
        self.on_spin.setSingleStep(0.05)
        self.on_spin.setValue(0.65)
        self.off_spin = QDoubleSpinBox()
        self.off_spin.setRange(0.01, 0.95)
        self.off_spin.setSingleStep(0.05)
        self.off_spin.setValue(0.45)
        self.invert_cb = QCheckBox("Invert")
        for wdg in (self.smooth_spin, self.on_spin, self.off_spin):
            wdg.valueChanged.connect(self._apply_mapper_cfg)
        self.invert_cb.toggled.connect(self._apply_mapper_cfg)
        f.addRow("Smoothing", self.smooth_spin)
        f.addRow("ON above", self.on_spin)
        f.addRow("OFF below", self.off_spin)
        f.addRow("", self.invert_cb)
        return box

    def _build_output_box(self) -> QGroupBox:
        box = QGroupBox("5. Outputs (Arduino / LSL)")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        ref = QPushButton("Ports")
        ref.clicked.connect(self.refresh_ports)
        row.addWidget(self.port_combo, 1)
        row.addWidget(ref)
        v.addLayout(row)
        row2 = QHBoxLayout()
        self.servo_mode = QComboBox()
        self.servo_mode.addItems(ServoActuator.MODES)
        self.servo_btn = QPushButton("Connect servo")
        self.servo_btn.setCheckable(True)
        self.servo_btn.toggled.connect(self._toggle_servo)
        row2.addWidget(self.servo_mode)
        row2.addWidget(self.servo_btn)
        v.addLayout(row2)
        hint = QLabel("Servo sketch: Servo_From_Serial_Demo.  Stepper sketch: Day1_Arduino_Controller.  "
                      "Close the Arduino Serial Monitor first.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8892a6;")
        v.addWidget(hint)
        self.stepper_btn = QPushButton("Connect stepper dial")
        self.stepper_btn.setCheckable(True)
        self.stepper_btn.toggled.connect(self._toggle_stepper)
        v.addWidget(self.stepper_btn)
        self.lsl_cb = QCheckBox("Publish LSL (MindPilotControl / MindPilotEvents)")
        self.lsl_cb.toggled.connect(self._toggle_lsl)
        v.addWidget(self.lsl_cb)
        self.record_cb = QCheckBox("Record CSV session log")
        v.addWidget(self.record_cb)
        return box

    def _build_sim_box(self) -> QGroupBox:
        self.sim_box = QGroupBox("Simulator person (keys: B blink, D double, hold SPACE clench)")
        v = QVBoxLayout(self.sim_box)
        row = QHBoxLayout()
        blink, dbl = QPushButton("Blink"), QPushButton("Double blink")
        blink.clicked.connect(lambda: self._sim_blink(1))
        dbl.clicked.connect(lambda: self._sim_blink(2))
        row.addWidget(blink)
        row.addWidget(dbl)
        v.addLayout(row)
        self.clench_btn = QPushButton("Hold to clench / squeeze")
        self.clench_btn.pressed.connect(lambda: self._sim_clench(True))
        self.clench_btn.released.connect(lambda: self._sim_clench(False))
        v.addWidget(self.clench_btn)
        f = QFormLayout()
        self.relax_slider = self._slider(0, 100, 20, lambda val: self._sim_set("relax", val / 100))
        self.focus_slider = self._slider(0, 100, 30, lambda val: self._sim_set("focus", val / 100))
        self.hr_slider = self._slider(40, 160, 70, lambda val: self._sim_set("heart_bpm", float(val)))
        f.addRow("Relax (alpha)", self.relax_slider)
        f.addRow("Focus (beta)", self.focus_slider)
        f.addRow("Heart rate", self.hr_slider)
        v.addLayout(f)
        self.autopilot_cb = QCheckBox("Autopilot (acts out a 30 s demo loop)")
        self.autopilot_cb.toggled.connect(lambda on: setattr(self.source, "autopilot", on)
                                          if isinstance(self.source, SimulatedSource) else None)
        v.addWidget(self.autopilot_cb)
        QShortcut(QKeySequence("B"), self, activated=lambda: self._sim_blink(1))
        QShortcut(QKeySequence("D"), self, activated=lambda: self._sim_blink(2))
        return self.sim_box

    @staticmethod
    def _slider(lo: int, hi: int, val: int, cb) -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        s.valueChanged.connect(cb)
        return s

    def _build_plots(self) -> QWidget:
        wrap = QWidget()
        v = QVBoxLayout(wrap)
        self.raw_plot = pg.PlotWidget(title="Selected channels (raw)")
        self.proc_plot = pg.PlotWidget(title="Decoder signal (filtered)")
        self.feat_plot = pg.PlotWidget(title="Feature (white) & control value 0-1 (cyan, right axis)")
        for pw in (self.raw_plot, self.proc_plot, self.feat_plot):
            pw.showGrid(x=True, y=True, alpha=0.2)
            v.addWidget(pw, 1)
        self.raw_curves: list[pg.PlotDataItem] = []
        self.proc_curve = self.proc_plot.plot(pen=pg.mkPen("#ffd166", width=1.5))
        self.thr_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ff6b6b", style=Qt.PenStyle.DashLine))
        self.proc_plot.addItem(self.thr_line)
        self.thr_line.hide()
        self.feat_curve = self.feat_plot.plot(pen=pg.mkPen("#e0e6f0", width=1.5))
        self.cal_lines = [pg.InfiniteLine(angle=0, pen=pg.mkPen(c, style=Qt.PenStyle.DotLine))
                          for c in ("#8892a6", "#80ffb4")]
        for ln in self.cal_lines:
            self.feat_plot.addItem(ln)
            ln.hide()
        # control value on a secondary axis
        self.val_view = pg.ViewBox()
        self.feat_plot.showAxis("right")
        self.feat_plot.scene().addItem(self.val_view)
        self.feat_plot.getAxis("right").linkToView(self.val_view)
        self.val_view.setXLink(self.feat_plot)
        self.val_view.setYRange(0, 1.05)
        self.val_curve = pg.PlotCurveItem(pen=pg.mkPen("#4cc9f0", width=2))
        self.val_view.addItem(self.val_curve)
        self.feat_plot.getViewBox().sigResized.connect(
            lambda: self.val_view.setGeometry(self.feat_plot.getViewBox().sceneBoundingRect()))
        return wrap

    # ================================================================ sources / ports
    def refresh_sources(self) -> None:
        current = self.source_combo.currentText()
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for prof in SimulatedSource.PROFILES:
            label = {"ganglion": "Simulator: Ganglion EEG (4 ch)", "emg": "Simulator: Arduino EMG (Olimex)",
                     "ecg": "Simulator: Arduino ECG (AD8232)"}[prof]
            self.source_combo.addItem(label, f"sim:{prof}")
        try:
            for meta in discover_streams(1.0):
                self.source_combo.addItem("LSL: " + meta.display, meta)
        except Exception as exc:  # pylsl missing / no network
            self.statusBar().showMessage(f"LSL discovery unavailable: {exc}")
        idx = self.source_combo.findText(current)
        self.source_combo.blockSignals(False)
        self.source_combo.setCurrentIndex(max(0, idx))
        self._on_source_selected()

    def refresh_ports(self) -> None:
        self.port_combo.clear()
        for dev, desc in list_serial_ports():
            self.port_combo.addItem(f"{dev}", dev)
            self.port_combo.setItemData(self.port_combo.count() - 1, desc, Qt.ItemDataRole.ToolTipRole)
        self.port_combo.addItem("loop://", "loop://")  # test without an Arduino

    def _make_source(self) -> SignalSource:
        data = self.source_combo.currentData()
        if isinstance(data, str) and data.startswith("sim:"):
            return SimulatedSource(data.split(":", 1)[1], autopilot=self.autopilot_cb.isChecked())
        return LslSource(data)

    def _on_source_selected(self) -> None:
        data = self.source_combo.currentData()
        if data is None:
            return
        if isinstance(data, str):
            prof = data.split(":", 1)[1]
            n, defaults = (4, [1, 3]) if prof == "ganglion" else (1, [0])
            labels = SimulatedSource(prof).labels
            rec = {"ganglion": "jaw_clench", "emg": "emg_envelope", "ecg": "heart_rate"}[prof]
            self.sim_box.setVisible(True)
        else:
            n, labels = data.n_channels, data.labels
            defaults = [1, 3] if data.looks_like_ganglion else [0]
            rec = "direct" if n == 1 and data.fs <= 60 else ("jaw_clench" if n >= 2 else "emg_envelope")
            self.sim_box.setVisible(False)
        for cb in self.channel_checks:  # remove immediately (deleteLater alone can leave stale boxes)
            self.channel_layout.removeWidget(cb)
            cb.setParent(None)
            cb.deleteLater()
        self.channel_checks = []
        for i in range(n):
            cb = QCheckBox(str(i + 1))
            cb.setToolTip(labels[i] if i < len(labels) else "")
            cb.setChecked(i in defaults)
            self.channel_layout.addWidget(cb)
            self.channel_checks.append(cb)
        self.decoder_combo.setCurrentIndex(self.decoder_combo.findData(rec))

    def _on_decoder_selected(self) -> None:
        cls = DECODERS[self.decoder_combo.currentData()]
        self.decoder_info.setText(f"<b>Hardware:</b> {cls.hardware}<br>{cls.description}")
        if hasattr(self, "meter"):  # called once during construction, before the meter exists
            self.meter.label = cls.active_name

    # ================================================================ run / stop
    def toggle_running(self) -> None:
        if self.pipe is None:
            self.start()
        else:
            self.stop()

    def start(self) -> None:
        channels = [i for i, cb in enumerate(self.channel_checks) if cb.isChecked()]
        if not channels:
            QMessageBox.warning(self, "MindPilot", "Select at least one channel.")
            return
        try:
            self.source = self._make_source()
            decoder = create_decoder(self.decoder_combo.currentData())
            markers = None
            if self.studio_events_cb.isChecked():
                markers = LslMarkerListener()
                markers.start()
            logger = None
            if self.record_cb.isChecked():
                path = Path.cwd() / f"mindpilot_session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                logger = SessionLogger(path)
                self.statusBar().showMessage(f"Recording to {path}")
            self.pipe = BciPipeline(self.source, channels, decoder, self._mapper_cfg(),
                                    marker_listener=markers, logger=logger)
            self.pipe.start()
        except Exception as exc:
            self.pipe = None
            QMessageBox.critical(self, "MindPilot", f"Could not start:\n{exc}")
            return
        for act in (self.servo, self.stepper, self.lsl_out):
            if act is not None:
                self.pipe.actuators.append(act)  # already connected
        self._reset_buffers(len(channels))
        self.meter.label = decoder.active_name
        self.start_btn.setText("Stop")
        self.calib_btn.setEnabled(True)
        for w in (self.source_combo, self.decoder_combo, self.channel_box):
            w.setEnabled(False)
        if decoder.default_range is not None:
            lo, hi = decoder.default_range
            self.calib_label.setText(f"Uncalibrated - default range {lo:g}-{hi:g} ({decoder.feature_label}).")
        else:
            self.calib_label.setText("Uncalibrated - using auto-range (conservative). "
                                     "Calibrate for reliable control.")
        self._last_tick_wall = time.monotonic()
        self.timer.start(TICK_MS)
        self.statusBar().showMessage(f"Running: {self.source.name} @ {self.source.fs:g} Hz, "
                                     f"channels {[c + 1 for c in channels]}, decoder '{decoder.title}'")

    def stop(self) -> None:
        self.timer.stop()
        if self.pipe is not None:
            self.pipe.actuators.clear()  # keep serial ports open for the next run
            self.pipe.stop()
        self.pipe = None
        self._abort_calibration()
        self.start_btn.setText("Start")
        self.calib_btn.setEnabled(False)
        for w in (self.source_combo, self.decoder_combo, self.channel_box):
            w.setEnabled(True)

    def _reset_buffers(self, n_ch: int) -> None:
        fs = self.source.fs
        n_raw = int(RAW_SECONDS * fs)
        self.raw_buf = np.zeros((0, n_ch))
        self.proc_buf = np.zeros(0)
        self.n_raw = n_raw
        self.feat_hist: deque[tuple[float, float]] = deque()
        self.val_hist: deque[tuple[float, float]] = deque()
        self.raw_plot.clear()
        colors = ["#4cc9f0", "#f72585", "#80ffb4", "#ffd166"]
        self.raw_curves = [self.raw_plot.plot(pen=pg.mkPen(colors[i % 4], width=1)) for i in range(n_ch)]
        self.event_list.clear()

    # ================================================================ main loop
    def _on_tick(self) -> None:
        if self.pipe is None:
            return
        now = time.monotonic()
        dt = now - self._last_tick_wall
        self._last_tick_wall = now
        try:
            res = self.pipe.tick()
        except Exception as exc:
            self.stop()
            QMessageBox.critical(self, "MindPilot", f"Stopped: {exc}")
            return
        self._consume(res, dt)
        self._calibration_tick()

    def _consume(self, res: TickResult, dt: float) -> None:
        st = res.state
        self.meter.set_state(st.value, st.active)
        if self.tabs.currentWidget() is self.game.parentWidget():  # only score while the player sees it
            self.game.step(dt, st.value, res.events)
        for err in res.errors:
            self._log_event(f"ERROR {err}")
            self._sync_output_buttons()
        for e in res.events:
            self._log_event(e)
        if res.raw.shape[0]:
            self.raw_buf = np.vstack([self.raw_buf, res.raw])[-self.n_raw:]
            if res.display is not None:
                self.proc_buf = np.concatenate([self.proc_buf, np.ravel(res.display)])[-self.n_raw:]
        t = self.pipe.signal_time
        if st.feature is not None:
            self.feat_hist.append((t, st.feature))
            self.val_hist.append((t, st.value))
            while self.feat_hist and t - self.feat_hist[0][0] > FEATURE_SECONDS:
                self.feat_hist.popleft()
                self.val_hist.popleft()
        self._tick_count += 1
        if self._tick_count % PLOT_EVERY == 0 and self.tabs.currentIndex() == 0:
            self._redraw()

    def _redraw(self) -> None:
        fs = self.source.fs
        if len(self.raw_buf):
            x = (np.arange(len(self.raw_buf)) - len(self.raw_buf)) / fs
            raw = self.raw_buf - np.median(self.raw_buf, axis=0)  # remove DC offset for display
            for i, c in enumerate(self.raw_curves):
                c.setData(x, raw[:, i])
        if len(self.proc_buf):
            x = (np.arange(len(self.proc_buf)) - len(self.proc_buf)) / fs
            self.proc_curve.setData(x, self.proc_buf)
        thr = getattr(self.pipe.decoder, "threshold", None)
        if thr is not None:
            self.thr_line.setValue(thr)
            self.thr_line.show()
        else:
            self.thr_line.hide()
        if self.feat_hist:
            ft = np.array(self.feat_hist)
            vt = np.array(self.val_hist)
            self.feat_curve.setData(ft[:, 0], ft[:, 1])
            self.val_curve.setData(vt[:, 0], vt[:, 1])
        cal = self.pipe.mapper.calibration
        for ln, val in zip(self.cal_lines, (cal.low, cal.high) if cal else (None, None)):
            if val is None:
                ln.hide()
            else:
                ln.setValue(val)
                ln.show()

    def _log_event(self, text: str) -> None:
        t = self.pipe.signal_time if self.pipe else 0.0
        self.event_list.insertItem(0, f"{t:7.1f}s  {text}")
        while self.event_list.count() > 200:
            self.event_list.takeItem(self.event_list.count() - 1)

    # ================================================================ calibration
    def start_calibration(self) -> None:
        if self.pipe is None:
            return
        dec = self.pipe.decoder
        self._calib_plan = [
            ("prep", None, PREP_S, f"Get ready - REST: {dec.rest_prompt}"),
            ("rest", "rest", PHASE_S, f"REST: {dec.rest_prompt}"),
            ("prep", None, PREP_S, f"Get ready - ACTION: {dec.active_prompt}"),
            ("active", "active", PHASE_S, f"ACTION: {dec.active_prompt}"),
        ]
        self.calib_btn.setEnabled(False)
        self._next_calib_step()

    def _next_calib_step(self) -> None:
        if self.pipe is None:
            return
        self.pipe.end_calibration_phase()
        if not self._calib_plan:
            self._finish_calibration()
            return
        _, phase, dur, text = self._calib_plan.pop(0)
        if phase:
            self.pipe.begin_calibration_phase(phase)
        self._calib_step_end = time.monotonic() + dur
        self._calib_step_dur = dur
        self.banner.setText(text)
        self.banner.show()
        self.calib_progress.setRange(0, 1000)
        self.calib_progress.show()

    def _calibration_tick(self) -> None:
        if not self.banner.isVisible() or not self._calib_step_end:
            return
        remaining = self._calib_step_end - time.monotonic()
        self.calib_progress.setValue(int(1000 * (1 - max(0.0, remaining) / self._calib_step_dur)))
        if remaining <= 0:
            self._next_calib_step()

    def _finish_calibration(self) -> None:
        self._calib_step_end = 0.0
        self.banner.hide()
        self.calib_progress.hide()
        self.calib_btn.setEnabled(True)
        try:
            cal = self.pipe.finish_calibration()
        except CalibrationError as exc:
            self.calib_label.setText(f"<span style='color:#ff6b6b'>Calibration failed:</span> {exc}")
            return
        self._show_calibration(cal)

    def _show_calibration(self, cal: Calibration) -> None:
        color = {"excellent": "#80ffb4", "good": "#80ffb4", "weak": "#ffd166", "poor": "#ff6b6b"}[cal.quality]
        self.calib_label.setText(
            f"rest = {cal.low:.4g}, action = {cal.high:.4g}<br>"
            f"Separability (Cohen's d) = {cal.separability:.2f} "
            f"<b style='color:{color}'>{cal.quality.upper()}</b>")

    def _abort_calibration(self) -> None:
        self._calib_plan = []
        self._calib_step_end = 0.0
        self.banner.hide()
        self.calib_progress.hide()

    def save_calibration(self) -> None:
        cal = self.pipe.mapper.calibration if self.pipe else None
        if cal is None:
            QMessageBox.information(self, "MindPilot", "Nothing to save - calibrate first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save calibration", f"calibration_{cal.decoder}.json",
                                              "JSON (*.json)")
        if path:
            cal.save(Path(path))

    def load_calibration(self) -> None:
        if self.pipe is None:
            QMessageBox.information(self, "MindPilot", "Start the stream first.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load calibration", "", "JSON (*.json)")
        if path:
            cal = Calibration.load(Path(path))
            if cal.decoder and cal.decoder != self.pipe.decoder.key:
                QMessageBox.warning(self, "MindPilot", f"This calibration is for '{cal.decoder}', "
                                    f"but the decoder is '{self.pipe.decoder.key}'.")
                return
            self.pipe.set_calibration(cal)
            self._show_calibration(cal)

    # ================================================================ mapper / outputs
    def _mapper_cfg(self) -> MapperConfig:
        return MapperConfig(smoothing_s=self.smooth_spin.value(), invert=self.invert_cb.isChecked(),
                            on_threshold=self.on_spin.value(), off_threshold=self.off_spin.value())

    def _apply_mapper_cfg(self) -> None:
        if self.off_spin.value() >= self.on_spin.value():
            self.off_spin.setValue(max(0.01, self.on_spin.value() - 0.1))
        self.meter.on_thr, self.meter.off_thr = self.on_spin.value(), self.off_spin.value()
        self.meter.update()
        if self.pipe is not None:
            self.pipe.mapper.cfg = self._mapper_cfg()

    def _port(self) -> str:
        return (self.port_combo.currentData() or self.port_combo.currentText()).strip()

    def _attach(self, act) -> bool:
        try:
            act.connect()
        except Exception as exc:
            QMessageBox.critical(self, "MindPilot", f"Could not open {act.describe()}:\n{exc}\n\n"
                                 "Is the Arduino Serial Monitor still open? Is it the right port?")
            return False
        if self.pipe is not None:
            self.pipe.actuators.append(act)
        self._log_event(f"connected {act.describe()}")
        return True

    def _detach(self, act) -> None:
        if act is None:
            return
        if self.pipe is not None and act in self.pipe.actuators:
            self.pipe.actuators.remove(act)
        act.close()

    def _toggle_servo(self, on: bool) -> None:
        if on:
            self.servo = ServoActuator(self._port(), mode=self.servo_mode.currentText())
            if not self._attach(self.servo):
                self.servo = None
        else:
            self._detach(self.servo)
            self.servo = None
        self._sync_output_buttons()

    def _toggle_stepper(self, on: bool) -> None:
        if on:
            self.stepper = StepperActuator(self._port())
            if not self._attach(self.stepper):
                self.stepper = None
        else:
            self._detach(self.stepper)
            self.stepper = None
        self._sync_output_buttons()

    def _toggle_lsl(self, on: bool) -> None:
        if on:
            self.lsl_out = LslOutletActuator()
            if not self._attach(self.lsl_out):
                self.lsl_out = None
        else:
            self._detach(self.lsl_out)
            self.lsl_out = None
        self._sync_output_buttons()

    def _sync_output_buttons(self) -> None:
        """Reflect reality (e.g. a serial port that died mid-run) in the buttons."""
        live = set(self.pipe.actuators) if self.pipe else {a for a in (self.servo, self.stepper, self.lsl_out) if a}
        if self.pipe is not None:
            for name in ("servo", "stepper", "lsl_out"):
                if getattr(self, name) is not None and getattr(self, name) not in live:
                    setattr(self, name, None)
        for btn, act, label in ((self.servo_btn, self.servo, "servo"), (self.stepper_btn, self.stepper, "stepper dial")):
            btn.blockSignals(True)
            btn.setChecked(act is not None)
            btn.setText(f"Disconnect {label}" if act is not None else f"Connect {label}")
            btn.blockSignals(False)
        self.servo_mode.setEnabled(self.servo is None)
        self.lsl_cb.blockSignals(True)
        self.lsl_cb.setChecked(self.lsl_out is not None)
        self.lsl_cb.blockSignals(False)

    # ================================================================ simulator controls
    def _sim(self) -> SimulatedSource | None:
        return self.source if isinstance(self.source, SimulatedSource) and self.pipe else None

    def _sim_blink(self, n: int) -> None:
        if self._sim():
            self._sim().trigger_blink(n)

    def _sim_clench(self, on: bool) -> None:
        if self._sim():
            self._sim().state.clench = on

    def _sim_set(self, attr: str, value: float) -> None:
        if self._sim():
            setattr(self._sim().state, attr, value)

    def keyPressEvent(self, e) -> None:  # noqa: N802 - hold SPACE = clench
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self._sim_clench(True)
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self._sim_clench(False)
        super().keyReleaseEvent(e)

    # ================================================================ CLI pre-config
    def _apply_args(self, args: argparse.Namespace) -> None:
        if args.source.startswith("sim"):
            idx = self.source_combo.findData(args.source if ":" in args.source else "sim:ganglion")
        else:
            idx = next((i for i in range(self.source_combo.count())
                        if args.source.lower() in self.source_combo.itemText(i).lower()), -1)
        if idx >= 0:
            self.source_combo.setCurrentIndex(idx)
        if args.decoder:
            self.decoder_combo.setCurrentIndex(self.decoder_combo.findData(args.decoder))
        if args.channels:
            wanted = {int(c) - 1 for c in args.channels.split(",") if c.strip()}
            for i, cb in enumerate(self.channel_checks):
                cb.setChecked(i in wanted)
        self.autopilot_cb.setChecked(bool(args.autopilot))
        self.smooth_spin.setValue(args.smoothing)
        self.invert_cb.setChecked(args.invert)
        self.studio_events_cb.setChecked(args.studio_events)
        self.record_cb.setChecked(args.log is not None)

    def closeEvent(self, e) -> None:  # noqa: N802
        self.stop()
        for act in (self.servo, self.stepper, self.lsl_out):
            if act is not None:
                act.close()
        super().closeEvent(e)


def run_gui(args: argparse.Namespace | None = None, auto_start: bool = False) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow(args)
    win.show()
    if auto_start or (args is not None and getattr(args, "autopilot", False)):
        win.start()
    return app.exec()
