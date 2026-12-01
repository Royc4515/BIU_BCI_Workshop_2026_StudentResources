"""Stage 3 Biofeedback Stimulus Visualizer (Bar, Pie Circle, or Animation over LSL).

Reads a continuous scalar channel (default: `BiofeedbackControl`, `[0, 1]`), maps it
from `[in_min, in_max]` -> `[out_min, out_max]` (default `[0, 1] -> [0, 1]`), applies
selectable response dynamics (`Direct (+/-)`, `Positive Only (Peak Hold)`, or
`Accumulating (Above Threshold)`), and renders a Filling Bar, Filling Circle (Pie),
or naturally sorted Image Sequence Animation. Optionally broadcasts `BiofeedbackStimulus`
over LSL so LabRecorder records the visual state on screen.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QColor,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def natural_sort_key(path: Path) -> list[tuple[int, Any]]:
    """Sort filenames naturally so 'frame_2.png' precedes 'frame_10.png'."""
    parts = re.split(r"(\d+)", path.stem.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts if p]


def compute_mapped_value(
    raw: float,
    in_min: float,
    in_max: float,
    out_min: float,
    out_max: float,
    invert: bool = False,
    smooth: float = 0.0,
    prev_ema: float | None = None,
) -> tuple[float, float, float]:
    """Map raw input through [in_min, in_max] -> [0, 1] -> [out_min, out_max].

    Returns `(mapped_value, visual_pos_01, updated_ema_01)`.
    """
    in_span = float(in_max) - float(in_min)
    if abs(in_span) < 1e-12:
        u = 0.5
    else:
        u = float(np.clip((float(raw) - float(in_min)) / in_span, 0.0, 1.0))

    if invert:
        u = 1.0 - u

    alpha = float(np.clip(smooth, 0.0, 0.95))
    if prev_ema is None or alpha <= 1e-6:
        ema_u = u
    else:
        ema_u = alpha * float(prev_ema) + (1.0 - alpha) * u
    ema_u = float(np.clip(ema_u, 0.0, 1.0))

    lo_o = float(out_min)
    hi_o = float(out_max)
    mapped = lo_o + ema_u * (hi_o - lo_o)

    min_o = min(lo_o, hi_o)
    max_o = max(lo_o, hi_o)
    if 0.0 <= min_o and max_o <= 1.0:
        vis_pos = float(np.clip(mapped, 0.0, 1.0))
    else:
        span_o = max_o - min_o
        if span_o < 1e-12:
            vis_pos = ema_u
        else:
            vis_pos = float(np.clip((mapped - min_o) / span_o, 0.0, 1.0))
    return float(mapped), float(vis_pos), float(ema_u)


@dataclass
class ResponseDynamics:
    """Biofeedback response curve state machine over normalized [0, 1] input."""

    behavior: str = "direct"  # "direct", "positive_only", or "accumulating"
    target_max: float = 1.0
    accum_threshold: float = 0.4
    accum_step: float = 0.1
    accum_interval_s: float = 1.0
    value: float = 0.0
    above_elapsed_s: float = 0.0

    def reset(self) -> None:
        self.value = 0.0
        self.above_elapsed_s = 0.0

    def update(self, input_val: float, dt_s: float) -> tuple[float, float, bool]:
        """Advance state using normalized `input_val` and return `(value, frac_01, target_reached)`."""
        target = max(1e-6, float(self.target_max))
        x = float(np.clip(input_val, 0.0, 1.0))

        if self.behavior == "direct":
            self.value = min(target, x)
            self.above_elapsed_s = 0.0
        elif self.behavior == "positive_only":
            self.value = min(target, max(self.value, x))
            self.above_elapsed_s = 0.0
        elif self.behavior == "accumulating":
            interval = max(0.05, float(self.accum_interval_s))
            step = max(0.001, float(self.accum_step))
            if x >= float(self.accum_threshold):
                self.above_elapsed_s += max(0.0, float(dt_s))
                while self.above_elapsed_s >= interval:
                    self.above_elapsed_s -= interval
                    self.value = min(target, self.value + step)
            else:
                self.above_elapsed_s = 0.0
        else:
            self.value = min(target, x)
            self.above_elapsed_s = 0.0

        frac = float(np.clip(self.value / target, 0.0, 1.0))
        reached = self.value >= target - 1e-9
        return float(self.value), frac, reached


def _lerp_gauge_color(frac: float, target_reached: bool) -> QColor:
    if target_reached:
        return QColor("#22c55e")
    f = float(np.clip(frac, 0.0, 1.0))
    if f < 0.55:
        t = f / 0.55
        c0, c1 = QColor("#2563eb"), QColor("#10b981")
    else:
        t = (f - 0.55) / 0.45
        c0, c1 = QColor("#10b981"), QColor("#f59e0b")
    return QColor(
        int(round(c0.red() + t * (c1.red() - c0.red()))),
        int(round(c0.green() + t * (c1.green() - c0.green()))),
        int(round(c0.blue() + t * (c1.blue() - c0.blue()))),
    )


class BiofeedbackBarWidget(QWidget):
    """High-contrast vertical filling bar stimulus widget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._vis_frac: float = 0.0
        self._disp_val: float = 0.0
        self._raw_val: float = 0.0
        self._subtitle: str = ""
        self._target_reached: bool = False
        self.setMinimumSize(260, 260)

    def set_values(
        self,
        vis_frac: float,
        disp_val: float,
        raw_val: float,
        subtitle: str = "",
        target_reached: bool = False,
    ) -> None:
        self._vis_frac = float(np.clip(vis_frac, 0.0, 1.0))
        self._disp_val = float(disp_val)
        self._raw_val = float(raw_val)
        self._subtitle = subtitle
        self._target_reached = bool(target_reached)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QColor("#111827"))

        bar_w = max(80, min(220, int(rect.width() * 0.28)))
        bar_h = max(140, int(rect.height() * 0.66))
        bar_x = (rect.width() - bar_w) // 2
        bar_y = max(24, (rect.height() - bar_h) // 2 - 22)

        border_col = QColor("#22c55e") if self._target_reached else QColor("#4b5563")
        painter.setPen(QPen(border_col, 3 if self._target_reached else 2))
        painter.setBrush(QColor("#1f2937"))
        painter.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 12, 12)

        fill_h = int(round(self._vis_frac * (bar_h - 6)))
        if fill_h > 0:
            if self._target_reached:
                painter.setBrush(QColor("#22c55e"))
            else:
                grad = QLinearGradient(bar_x, bar_y + bar_h, bar_x, bar_y)
                grad.setColorAt(0.0, QColor("#2563eb"))
                grad.setColorAt(0.55, QColor("#10b981"))
                grad.setColorAt(1.0, QColor("#f59e0b"))
                painter.setBrush(grad)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(
                bar_x + 3,
                bar_y + bar_h - 3 - fill_h,
                bar_w - 6,
                fill_h,
                9,
                9,
            )

        painter.setPen(QColor("#9ca3af"))
        for frac in (0.25, 0.5, 0.75):
            y_tk = int(round(bar_y + bar_h - frac * bar_h))
            painter.drawLine(bar_x - 8, y_tk, bar_x - 2, y_tk)
            painter.drawLine(bar_x + bar_w + 2, y_tk, bar_x + bar_w + 8, y_tk)

        painter.setPen(QColor("#f9fafb"))
        f = painter.font()
        f.setPointSize(20)
        f.setBold(True)
        painter.setFont(f)
        painter.drawText(
            0,
            bar_y + bar_h + 12,
            rect.width(),
            42,
            Qt.AlignmentFlag.AlignCenter,
            f"{self._disp_val:.3f}",
        )

        f2 = painter.font()
        f2.setPointSize(10)
        f2.setBold(False)
        painter.setFont(f2)
        painter.setPen(QColor("#34d399") if self._target_reached else QColor("#9ca3af"))
        sub = self._subtitle or f"Raw: {self._raw_val:.3f}  |  Fill: {self._vis_frac * 100:.0f}%"
        painter.drawText(0, bar_y + bar_h + 50, rect.width(), 24, Qt.AlignmentFlag.AlignCenter, sub)


class BiofeedbackCircleWidget(QWidget):
    """Gradual pie-chart filling circle stimulus widget (clockwise from 12 o'clock)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._vis_frac: float = 0.0
        self._disp_val: float = 0.0
        self._raw_val: float = 0.0
        self._subtitle: str = ""
        self._target_reached: bool = False
        self.setMinimumSize(260, 260)

    def set_values(
        self,
        vis_frac: float,
        disp_val: float,
        raw_val: float,
        subtitle: str = "",
        target_reached: bool = False,
    ) -> None:
        self._vis_frac = float(np.clip(vis_frac, 0.0, 1.0))
        self._disp_val = float(disp_val)
        self._raw_val = float(raw_val)
        self._subtitle = subtitle
        self._target_reached = bool(target_reached)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QColor("#111827"))

        diam = max(140, min(rect.width() - 80, rect.height() - 120))
        cx = rect.width() // 2
        cy = max(24 + diam // 2, (rect.height() - 60) // 2)
        circle_x = cx - diam // 2
        circle_y = cy - diam // 2

        border_col = QColor("#22c55e") if self._target_reached else QColor("#4b5563")
        painter.setPen(QPen(border_col, 3 if self._target_reached else 2))
        painter.setBrush(QColor("#1f2937"))
        painter.drawEllipse(circle_x, circle_y, diam, diam)

        span_16 = -int(round(self._vis_frac * 360.0 * 16.0))
        if span_16 != 0:
            fill_col = _lerp_gauge_color(self._vis_frac, self._target_reached)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill_col)
            pad = 4
            if abs(span_16) >= 360 * 16:
                painter.drawEllipse(circle_x + pad, circle_y + pad, diam - 2 * pad, diam - 2 * pad)
            else:
                painter.drawPie(
                    circle_x + pad,
                    circle_y + pad,
                    diam - 2 * pad,
                    diam - 2 * pad,
                    90 * 16,
                    span_16,
                )

        # Crisp cardinal ticks around circumference
        painter.setPen(QPen(QColor("#9ca3af"), 2))
        r_outer = diam // 2 + 8
        r_inner = diam // 2 + 2
        painter.drawLine(cx, cy - r_inner, cx, cy - r_outer)
        painter.drawLine(cx + r_inner, cy, cx + r_outer, cy)
        painter.drawLine(cx, cy + r_inner, cx, cy + r_outer)
        painter.drawLine(cx - r_inner, cy, cx - r_outer, cy)

        # Numeric readout below the circle
        text_y = circle_y + diam + 14
        painter.setPen(QColor("#f9fafb"))
        f = painter.font()
        f.setPointSize(20)
        f.setBold(True)
        painter.setFont(f)
        painter.drawText(
            0,
            text_y,
            rect.width(),
            40,
            Qt.AlignmentFlag.AlignCenter,
            f"{self._disp_val:.3f}  ({self._vis_frac * 100:.0f}%)",
        )

        f2 = painter.font()
        f2.setPointSize(10)
        f2.setBold(False)
        painter.setFont(f2)
        painter.setPen(QColor("#34d399") if self._target_reached else QColor("#9ca3af"))
        sub = self._subtitle or f"Raw: {self._raw_val:.3f}  |  Angle: {self._vis_frac * 360:.0f}°"
        painter.drawText(0, text_y + 38, rect.width(), 24, Qt.AlignmentFlag.AlignCenter, sub)


class AnimationSequenceWidget(QWidget):
    """Frame-scrubber stimulus displaying an ordered image sequence driven by [0, 1]."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frames: list[QPixmap] = []
        self._paths: list[Path] = []
        self._current_idx: int = 0
        self._vis_frac: float = 0.0
        self._disp_val: float = 0.0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        self.img_label = QLabel(
            "No animation frames loaded.\nClick 'Load Frames...' to pick a folder of PNG/JPG images."
        )
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("color: #d1d5db; background: #111827; font-size: 14px;")
        self.img_label.setMinimumSize(320, 260)
        lay.addWidget(self.img_label, 1)

        self.info_label = QLabel("Frame: — | Value: 0.000")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setStyleSheet("color: #9ca3af; font-size: 12px;")
        lay.addWidget(self.info_label)

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def current_frame_index(self) -> int:
        return self._current_idx

    def load_folder(self, folder: Path) -> int:
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f"Frames folder not found: {folder}")
        files = sorted(
            [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS],
            key=natural_sort_key,
        )
        loaded: list[QPixmap] = []
        valid_paths: list[Path] = []
        for p in files:
            pix = QPixmap(str(p))
            if not pix.isNull():
                loaded.append(pix)
                valid_paths.append(p)
        self._frames = loaded
        self._paths = valid_paths
        self._current_idx = 0
        self._refresh_pixmap()
        return len(self._frames)

    def set_values(self, vis_frac: float, disp_val: float, subtitle: str = "") -> int:
        self._vis_frac = float(np.clip(vis_frac, 0.0, 1.0))
        self._disp_val = float(disp_val)
        suffix = f"  |  {subtitle}" if subtitle else ""
        if self._frames:
            idx = int(round(self._vis_frac * (len(self._frames) - 1)))
            idx = max(0, min(len(self._frames) - 1, idx))
            if idx != self._current_idx or not self.img_label.pixmap():
                self._current_idx = idx
                self._refresh_pixmap()
            self.info_label.setText(
                f"Frame {self._current_idx + 1}/{len(self._frames)} "
                f"({self._paths[self._current_idx].name})  |  Value: {self._disp_val:.3f}{suffix}"
            )
        else:
            self._current_idx = 0
            self.info_label.setText(f"No frames loaded  |  Value: {self._disp_val:.3f}{suffix}")
        return self._current_idx

    def _refresh_pixmap(self) -> None:
        if not self._frames:
            self.img_label.setPixmap(QPixmap())
            self.img_label.setText(
                "No animation frames loaded.\nClick 'Load Frames...' to pick a folder of PNG/JPG images."
            )
            return
        pix = self._frames[self._current_idx]
        target_sz = self.img_label.size()
        if target_sz.width() > 10 and target_sz.height() > 10:
            scaled = pix.scaled(
                target_sz,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.img_label.setPixmap(scaled)
        else:
            self.img_label.setPixmap(pix)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._frames:
            self._refresh_pixmap()


class BiofeedbackVisualizerWindow(QMainWindow):
    """Standalone LSL-driven stimulus visualizer with gauge modes and response dynamics."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        stream_name: str | None = None,
        channel: int = 0,
        in_min: float = 0.0,
        in_max: float = 1.0,
        out_min: float = 0.0,
        out_max: float = 1.0,
        frames_dir: Path | None = None,
        mode: str | None = None,
        behavior: str = "direct",
        target_max: float = 1.0,
        accum_threshold: float = 0.4,
        accum_step: float = 0.1,
        accum_interval_s: float = 1.0,
        broadcast_lsl: bool = True,
        test_slider: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("BCI Workshop — Biofeedback Stimulus Visualizer")
        self.resize(1040, 720)

        self._discovered_streams: list[dict[str, Any]] = []
        self._inlet: Any = None
        self._stim_outlet: Any = None
        self._connected_name: str = ""
        self._ema_u: float | None = None
        self._last_raw: float = 0.0
        self._last_mapped: float = float(out_min)
        self._last_disp_val: float = 0.0
        self._last_vis_frac: float = 0.0
        self._last_frame_idx: int = 0
        self._last_step_wall: float | None = None
        self._last_stim_push_wall: float = 0.0
        self._clean_mode: bool = False

        self._dynamics = ResponseDynamics(
            behavior=behavior,
            target_max=target_max,
            accum_threshold=accum_threshold,
            accum_step=accum_step,
            accum_interval_s=accum_interval_s,
        )

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 Hz stimulus loop
        self._timer.timeout.connect(self._on_tick)

        self._build_ui(
            in_min=in_min,
            in_max=in_max,
            out_min=out_min,
            out_max=out_max,
            broadcast_lsl=broadcast_lsl,
            mode=mode or ("animation" if frames_dir is not None else "bar"),
            behavior=behavior,
            target_max=target_max,
            accum_threshold=accum_threshold,
            accum_step=accum_step,
            accum_interval_s=accum_interval_s,
        )
        self._refresh_streams(
            preferred_name=stream_name,
            wait_for_preferred_s=3.5 if (stream_name and not test_slider) else 0.0,
        )

        if 0 <= channel <= self.ch_combo.maximum():
            self.ch_combo.setValue(int(channel))

        if frames_dir is not None:
            self.load_frames_folder(frames_dir)

        QShortcut(QKeySequence("F11"), self, activated=self.toggle_clean_mode)
        QShortcut(QKeySequence("Escape"), self, activated=lambda: self.set_clean_mode(False))
        QShortcut(QKeySequence("R"), self, activated=self.reset_progress)

        if broadcast_lsl:
            self._ensure_stim_outlet()

        if test_slider:
            self.stream_combo.setCurrentIndex(0)
        elif stream_name:
            self.select_stream_by_name(stream_name)

        self._on_dynamics_changed()
        self._timer.start()

    def _build_ui(
        self,
        *,
        in_min: float,
        in_max: float,
        out_min: float,
        out_max: float,
        broadcast_lsl: bool,
        mode: str,
        behavior: str,
        target_max: float,
        accum_threshold: float,
        accum_step: float,
        accum_interval_s: float,
    ) -> None:
        central = QWidget(self)
        central.setStyleSheet("background-color: #111827;")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.control_bar = QFrame()
        self.control_bar.setObjectName("visControlBar")
        self.control_bar.setStyleSheet(
            "#visControlBar { background-color: #1f2937; border: 1px solid #374151; border-radius: 6px; }\n"
            "#visControlBar QLabel { color: #f3f4f6; background: transparent; }"
        )
        bar_lay = QVBoxLayout(self.control_bar)
        bar_lay.setContentsMargins(10, 8, 10, 8)
        bar_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("Stream:"))
        self.stream_combo = QComboBox()
        self.stream_combo.setMinimumWidth(210)
        self.stream_combo.currentIndexChanged.connect(self._on_stream_changed)
        row1.addWidget(self.stream_combo)

        self.refresh_btn = QPushButton("Refresh LSL")
        self.refresh_btn.clicked.connect(lambda: self._refresh_streams())
        row1.addWidget(self.refresh_btn)

        row1.addWidget(QLabel("Ch:"))
        self.ch_combo = QSpinBox()
        self.ch_combo.setRange(0, 63)
        row1.addWidget(self.ch_combo)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setStyleSheet(
            "background: #2563eb; color: #ffffff; font-weight: 600; padding: 4px 12px; border-radius: 4px;"
        )
        self.connect_btn.clicked.connect(self.toggle_connect)
        row1.addWidget(self.connect_btn)

        row1.addWidget(QLabel("Gauge:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Filling Bar", "bar")
        self.mode_combo.addItem("Filling Circle (Pie)", "circle")
        self.mode_combo.addItem("Animation Frames", "animation")
        m_idx = self.mode_combo.findData(mode)
        if m_idx >= 0:
            self.mode_combo.setCurrentIndex(m_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        row1.addWidget(self.mode_combo)

        self.load_frames_btn = QPushButton("Load Frames...")
        self.load_frames_btn.clicked.connect(self._on_load_frames_clicked)
        row1.addWidget(self.load_frames_btn)

        self.clean_btn = QPushButton("Clean View (F11)")
        self.clean_btn.clicked.connect(self.toggle_clean_mode)
        row1.addWidget(self.clean_btn)
        row1.addStretch(1)
        bar_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("In Min:"))
        self.spin_in_min = self._dspin(in_min, -1e6, 1e6, 0.1, 3)
        row2.addWidget(self.spin_in_min)

        row2.addWidget(QLabel("In Max:"))
        self.spin_in_max = self._dspin(in_max, -1e6, 1e6, 0.1, 3)
        row2.addWidget(self.spin_in_max)

        row2.addWidget(QLabel("Out Min:"))
        self.spin_out_min = self._dspin(out_min, -1e6, 1e6, 0.1, 3)
        row2.addWidget(self.spin_out_min)

        row2.addWidget(QLabel("Out Max:"))
        self.spin_out_max = self._dspin(out_max, -1e6, 1e6, 0.1, 3)
        row2.addWidget(self.spin_out_max)

        self.cb_invert = QCheckBox("Invert")
        self._style_dark_checkbox(self.cb_invert)
        row2.addWidget(self.cb_invert)

        row2.addWidget(QLabel("Smooth:"))
        self.spin_smooth = self._dspin(0.15, 0.0, 0.95, 0.05, 2)
        row2.addWidget(self.spin_smooth)

        self.cb_stim_lsl = QCheckBox("Broadcast Stimulus LSL")
        self.cb_stim_lsl.setChecked(bool(broadcast_lsl))
        self._style_dark_checkbox(self.cb_stim_lsl)
        self.cb_stim_lsl.toggled.connect(self._on_stim_lsl_toggled)
        row2.addWidget(self.cb_stim_lsl)
        row2.addStretch(1)
        bar_lay.addLayout(row2)

        # Row 3: Biofeedback response dynamics (Direct, Positive Only, Accumulating)
        row3 = QHBoxLayout()
        row3.setSpacing(8)
        row3.addWidget(QLabel("Behavior:"))
        self.behavior_combo = QComboBox()
        self.behavior_combo.addItem("Direct (+/-)", "direct")
        self.behavior_combo.addItem("Positive Only (Peak Hold)", "positive_only")
        self.behavior_combo.addItem("Accumulating (Above Threshold)", "accumulating")
        b_idx = self.behavior_combo.findData(behavior)
        if b_idx >= 0:
            self.behavior_combo.setCurrentIndex(b_idx)
        self.behavior_combo.currentIndexChanged.connect(self._on_dynamics_changed)
        row3.addWidget(self.behavior_combo)

        row3.addWidget(QLabel("Target:"))
        self.spin_target = self._dspin(target_max, 0.05, 1.0, 0.05, 2)
        self.spin_target.valueChanged.connect(self._on_dynamics_changed)
        row3.addWidget(self.spin_target)

        self.accum_params_widget = QWidget()
        ac_lay = QHBoxLayout(self.accum_params_widget)
        ac_lay.setContentsMargins(0, 0, 0, 0)
        ac_lay.setSpacing(6)
        ac_lay.addWidget(QLabel("Threshold:"))
        self.spin_accum_thresh = self._dspin(accum_threshold, 0.0, 1.0, 0.05, 2)
        self.spin_accum_thresh.valueChanged.connect(self._on_dynamics_changed)
        ac_lay.addWidget(self.spin_accum_thresh)

        ac_lay.addWidget(QLabel("Step:"))
        self.spin_accum_step = self._dspin(accum_step, 0.01, 1.0, 0.05, 2)
        self.spin_accum_step.valueChanged.connect(self._on_dynamics_changed)
        ac_lay.addWidget(self.spin_accum_step)

        ac_lay.addWidget(QLabel("Every (s):"))
        self.spin_accum_interval = self._dspin(accum_interval_s, 0.1, 30.0, 0.25, 2)
        self.spin_accum_interval.valueChanged.connect(self._on_dynamics_changed)
        ac_lay.addWidget(self.spin_accum_interval)
        row3.addWidget(self.accum_params_widget)

        self.reset_btn = QPushButton("Reset (R)")
        self.reset_btn.setToolTip("Reset held peak or accumulated progress back to 0.0.")
        self.reset_btn.clicked.connect(self.reset_progress)
        row3.addWidget(self.reset_btn)
        row3.addStretch(1)
        bar_lay.addLayout(row3)

        self.slider_row = QWidget()
        s_lay = QHBoxLayout(self.slider_row)
        s_lay.setContentsMargins(0, 0, 0, 0)
        s_lay.addWidget(QLabel("Test Slider:"))
        self.test_slider = QSlider(Qt.Orientation.Horizontal)
        self.test_slider.setRange(0, 1000)
        self.test_slider.setValue(500)
        s_lay.addWidget(self.test_slider, 1)
        self.lbl_slider = QLabel("0.500")
        s_lay.addWidget(self.lbl_slider)
        self.test_slider.valueChanged.connect(lambda v: self.lbl_slider.setText(f"{v / 1000.0:.3f}"))
        bar_lay.addWidget(self.slider_row)

        root.addWidget(self.control_bar)

        # Stimulus stage
        self.bar_widget = BiofeedbackBarWidget()
        self.circle_widget = BiofeedbackCircleWidget()
        self.anim_widget = AnimationSequenceWidget()
        root.addWidget(self.bar_widget, 1)
        root.addWidget(self.circle_widget, 1)
        root.addWidget(self.anim_widget, 1)

        self.status_lbl = QLabel("Ready — select BiofeedbackControl or use Test Slider.")
        self.status_lbl.setStyleSheet("color: #9ca3af;")
        self.statusBar().addWidget(self.status_lbl, 1)

        self._on_mode_changed()

    @staticmethod
    def _style_dark_checkbox(cb: QCheckBox) -> None:
        pal = QPalette(cb.palette())
        pal.setColor(QPalette.ColorRole.WindowText, QColor("#f3f4f6"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#f3f4f6"))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor("#f3f4f6"))
        pal.setColor(QPalette.ColorRole.Base, QColor("#111827"))
        pal.setColor(QPalette.ColorRole.Mid, QColor("#9ca3af"))
        cb.setPalette(pal)

    @staticmethod
    def _dspin(val: float, lo: float, hi: float, step: float, dec: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setMaximumWidth(86)
        s.setValue(float(val))
        return s

    def _ensure_stim_outlet(self) -> None:
        if self._stim_outlet is not None:
            return
        from pylsl import StreamInfo, StreamOutlet, cf_float32

        info = StreamInfo(
            name="BiofeedbackStimulus",
            type="BiofeedbackStimulus",
            channel_count=2,
            nominal_srate=30.0,
            channel_format=cf_float32,
            source_id="biu_bci_biofeedback_stimulus_2026",
        )
        chns = info.desc().append_child("channels")
        for lbl, unit in (("mapped_value", "arb"), ("frame_index", "index")):
            ch = chns.append_child("channel")
            ch.append_child_value("label", lbl)
            ch.append_child_value("unit", unit)
        self._stim_outlet = StreamOutlet(info)

    def _on_stim_lsl_toggled(self, checked: bool) -> None:
        if checked:
            self._ensure_stim_outlet()
        else:
            self._stim_outlet = None

    def _on_dynamics_changed(self) -> None:
        beh = str(self.behavior_combo.currentData() or "direct")
        self._dynamics.behavior = beh
        self._dynamics.target_max = float(self.spin_target.value())
        self._dynamics.accum_threshold = float(self.spin_accum_thresh.value())
        self._dynamics.accum_step = float(self.spin_accum_step.value())
        self._dynamics.accum_interval_s = float(self.spin_accum_interval.value())
        self.accum_params_widget.setVisible(beh == "accumulating")

    def reset_progress(self) -> None:
        """Reset held peak or accumulated visualization state back to 0.0."""
        self._dynamics.reset()
        self._last_step_wall = None
        self._last_disp_val = 0.0
        self._last_vis_frac = 0.0
        self._update_active_gauge(0.0, 0.0, self._last_raw, 0.0, False)

    def _refresh_streams(
        self,
        preferred_name: str | None = None,
        wait_for_preferred_s: float = 0.0,
    ) -> None:
        from pylsl import resolve_streams

        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        self.stream_combo.addItem("[Test Slider (Dry Run)]", -1)
        self._discovered_streams = []
        deadline = time.monotonic() + max(0.0, float(wait_for_preferred_s))
        try:
            while True:
                streams = resolve_streams(wait_time=0.8)
                found: list[dict[str, Any]] = []
                for info in streams:
                    name = str(info.name())
                    stype = str(info.type())
                    if name == "BiofeedbackStimulus" or stype.lower() in {"markers", "marker", "events", "event"}:
                        continue
                    found.append(
                        {
                            "name": name,
                            "type": stype,
                            "channel_count": int(info.channel_count()),
                            "nominal_srate": float(info.nominal_srate()),
                            "info": info,
                        }
                    )
                self._discovered_streams = found
                if not preferred_name or time.monotonic() >= deadline:
                    break
                if any(preferred_name.lower() in m["name"].lower() for m in found):
                    break
                time.sleep(0.15)
        except Exception as exc:
            self.status_lbl.setText(f"LSL discovery error: {exc}")

        for idx, meta in enumerate(self._discovered_streams):
            self.stream_combo.addItem(
                f"{meta['name']} ({meta['channel_count']} ch, {meta['nominal_srate']:.0f} Hz)",
                idx,
            )

        selected = 0
        if preferred_name:
            for idx, meta in enumerate(self._discovered_streams):
                if preferred_name.lower() in meta["name"].lower():
                    selected = self.stream_combo.findData(idx)
                    break
        else:
            for idx, meta in enumerate(self._discovered_streams):
                if meta["name"] == "BiofeedbackControl":
                    selected = self.stream_combo.findData(idx)
                    break
        if selected < 0:
            selected = 0
        self.stream_combo.setCurrentIndex(selected)
        self.stream_combo.blockSignals(False)
        self._on_stream_changed()

    def select_stream_by_name(self, name: str) -> bool:
        target = name.strip().lower()
        for idx, meta in enumerate(self._discovered_streams):
            if target in meta["name"].lower():
                combo_idx = self.stream_combo.findData(idx)
                if combo_idx >= 0:
                    self.stream_combo.setCurrentIndex(combo_idx)
                    return True
        return False

    def _on_stream_changed(self) -> None:
        data_idx = self.stream_combo.currentData()
        is_slider = data_idx is None or int(data_idx) < 0
        self.slider_row.setVisible(is_slider)
        if not is_slider:
            meta = self._discovered_streams[int(data_idx)]
            self.ch_combo.setMaximum(max(0, meta["channel_count"] - 1))
            if meta["name"] == "BiofeedbackFeatures":
                self.ch_combo.setValue(min(10, self.ch_combo.maximum()))
            elif meta["name"] == "BiofeedbackControl":
                self.ch_combo.setValue(0)

    def toggle_connect(self) -> None:
        if self._inlet is not None:
            self.disconnect_stream()
        else:
            self.connect_stream()

    def connect_stream(self) -> bool:
        data_idx = self.stream_combo.currentData()
        if data_idx is None or int(data_idx) < 0:
            self.disconnect_stream()
            self.status_lbl.setText("Dry Run active (Test Slider).")
            return True

        from pylsl import StreamInlet

        meta = self._discovered_streams[int(data_idx)]
        self.disconnect_stream()
        self._inlet = StreamInlet(meta["info"], max_buflen=10, recover=True)
        self._connected_name = meta["name"]
        self._ema_u = None
        self.connect_btn.setText("Disconnect")
        self.status_lbl.setText(f"Connected to {self._connected_name} (ch {self.ch_combo.value()})")
        return True

    def disconnect_stream(self) -> None:
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception:
                pass
            self._inlet = None
        self._connected_name = ""
        self.connect_btn.setText("Connect")

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData() or "bar")
        self.bar_widget.setVisible(mode == "bar")
        self.circle_widget.setVisible(mode == "circle")
        self.anim_widget.setVisible(mode == "animation")

    def load_frames_folder(self, folder: Path) -> int:
        count = self.anim_widget.load_folder(folder)
        idx = self.mode_combo.findData("animation")
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.status_lbl.setText(f"Loaded {count} frames from {Path(folder).name}")
        return count

    def _on_load_frames_clicked(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Animation Frames Folder")
        if not chosen:
            return
        try:
            count = self.load_frames_folder(Path(chosen))
            if count == 0:
                QMessageBox.warning(self, "No Images", "No PNG/JPG/BMP/WEBP images found in that folder.")
        except Exception as exc:
            QMessageBox.critical(self, "Error Loading Frames", str(exc))

    def set_clean_mode(self, enabled: bool) -> None:
        self._clean_mode = bool(enabled)
        self.control_bar.setVisible(not self._clean_mode)
        self.statusBar().setVisible(not self._clean_mode)
        if self._clean_mode:
            self.showFullScreen()
        else:
            self.showNormal()

    def toggle_clean_mode(self) -> None:
        self.set_clean_mode(not self._clean_mode)

    def _build_subtitle(self, input_val: float, disp_frac: float, reached: bool) -> str:
        beh = self._dynamics.behavior
        parts = [f"Input: {input_val:.2f}"]
        if beh == "positive_only":
            parts.append(f"Peak Hold (Target {self._dynamics.target_max:.2f})")
        elif beh == "accumulating":
            th = self._dynamics.accum_threshold
            op = ">=" if input_val >= th else "<"
            parts.append(f"{input_val:.2f} {op} Thresh {th:.2f}")
        parts.append(f"Fill: {disp_frac * 100:.0f}%")
        if reached:
            parts.append("Target reached!")
        return "  |  ".join(parts)

    def _update_active_gauge(
        self,
        vis_frac: float,
        disp_val: float,
        raw_val: float,
        input_val: float,
        reached: bool,
    ) -> None:
        subtitle = self._build_subtitle(input_val, vis_frac, reached)
        mode = str(self.mode_combo.currentData() or "bar")
        if mode == "animation":
            self._last_frame_idx = self.anim_widget.set_values(vis_frac, disp_val, subtitle=subtitle)
        elif mode == "circle":
            self._last_frame_idx = 0
            self.circle_widget.set_values(
                vis_frac, disp_val, raw_val, subtitle=subtitle, target_reached=reached
            )
        else:
            self._last_frame_idx = 0
            self.bar_widget.set_values(
                vis_frac, disp_val, raw_val, subtitle=subtitle, target_reached=reached
            )

    def _on_tick(self) -> None:
        self.step_once()

    def step_once(self, dt_s: float | None = None) -> float:
        """Pull newest LSL sample (or slider), apply mapping + dynamics, update gauge & LSL."""
        now = time.monotonic()
        if dt_s is None:
            dt = 0.033 if self._last_step_wall is None else min(0.25, max(0.0, now - self._last_step_wall))
        else:
            dt = max(0.0, float(dt_s))
        self._last_step_wall = now

        got_sample = False
        if self._inlet is not None:
            samples, _ = self._inlet.pull_chunk(timeout=0.0, max_samples=256)
            if samples:
                ch = min(self.ch_combo.value(), len(samples[-1]) - 1)
                val = float(samples[-1][max(0, ch)])
                if np.isfinite(val):
                    self._last_raw = val
                    got_sample = True
        else:
            data_idx = self.stream_combo.currentData()
            if data_idx is None or int(data_idx) < 0:
                self._last_raw = self.test_slider.value() / 1000.0
                got_sample = True

        mapped, vis_pos, self._ema_u = compute_mapped_value(
            raw=self._last_raw,
            in_min=self.spin_in_min.value(),
            in_max=self.spin_in_max.value(),
            out_min=self.spin_out_min.value(),
            out_max=self.spin_out_max.value(),
            invert=self.cb_invert.isChecked(),
            smooth=self.spin_smooth.value(),
            prev_ema=self._ema_u,
        )
        self._last_mapped = mapped

        disp_val, vis_frac, reached = self._dynamics.update(vis_pos, dt)
        self._last_disp_val = disp_val
        self._last_vis_frac = vis_frac

        self._update_active_gauge(vis_frac, disp_val, self._last_raw, vis_pos, reached)

        if self._stim_outlet is not None and got_sample:
            if now - self._last_stim_push_wall >= 0.03:
                from pylsl import local_clock

                self._stim_outlet.push_sample(
                    [float(disp_val), float(self._last_frame_idx)],
                    timestamp=float(local_clock()),
                )
                self._last_stim_push_wall = now

        return disp_val

    def closeEvent(self, event: Any) -> None:
        self._timer.stop()
        self.disconnect_stream()
        self._stim_outlet = None
        super().closeEvent(event)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 Biofeedback Stimulus Visualizer (Bar, Filling Circle, or Animation)."
    )
    parser.add_argument("--stream", default="BiofeedbackControl", help="LSL stream name to subscribe to.")
    parser.add_argument("--channel", type=int, default=0, help="0-based channel index (default: 0).")
    parser.add_argument("--in-min", type=float, default=0.0, help="Expected input minimum (default: 0.0).")
    parser.add_argument("--in-max", type=float, default=1.0, help="Expected input maximum (default: 1.0).")
    parser.add_argument("--out-min", type=float, default=0.0, help="Mapped output minimum (default: 0.0).")
    parser.add_argument("--out-max", type=float, default=1.0, help="Mapped output maximum (default: 1.0).")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Folder of animation PNG/JPG frames.")
    parser.add_argument(
        "--mode",
        choices=["bar", "circle", "animation"],
        default=None,
        help="Gauge mode (default: animation if --frames-dir is set, else bar).",
    )
    parser.add_argument(
        "--behavior",
        choices=["direct", "positive_only", "accumulating"],
        default="direct",
        help="Response dynamics: direct (+/-), positive_only (peak hold), or accumulating.",
    )
    parser.add_argument("--target", type=float, default=1.0, help="Target full-scale goal (default: 1.0).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Input threshold for accumulating mode (default: 0.4).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.1,
        help="Increment per interval in accumulating mode (default: 0.1).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds above threshold per increment in accumulating mode (default: 1.0).",
    )
    parser.add_argument("--no-lsl", action="store_true", help="Disable outgoing BiofeedbackStimulus LSL stream.")
    parser.add_argument("--fullscreen", action="store_true", help="Start in clean fullscreen participant view.")
    parser.add_argument("--test-slider", action="store_true", help="Use manual Test Slider instead of LSL input.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    win = BiofeedbackVisualizerWindow(
        stream_name=args.stream,
        channel=args.channel,
        in_min=args.in_min,
        in_max=args.in_max,
        out_min=args.out_min,
        out_max=args.out_max,
        frames_dir=args.frames_dir,
        mode=args.mode,
        behavior=args.behavior,
        target_max=args.target,
        accum_threshold=args.threshold,
        accum_step=args.step,
        accum_interval_s=args.interval,
        broadcast_lsl=not args.no_lsl,
        test_slider=args.test_slider,
    )
    if not args.test_slider and win.stream_combo.currentData() not in (None, -1):
        win.connect_stream()
    win.show()
    if args.fullscreen:
        win.set_clean_mode(True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
