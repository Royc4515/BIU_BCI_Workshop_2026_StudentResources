"""'Corridor Flight' - a feedback game that doubles as a BCI performance test.

* Continuous control: the ship's height = control value (0-1). Keep it inside the
  scrolling corridor. Score = % of time on target (a standard tracking metric).
* Discrete control: beacons appear every few seconds. Fire your trigger
  (DOUBLE_BLINK / clench ...) while one is lit -> HIT; fire with no beacon -> FALSE ALARM.
  Hit rate and false alarms/min are the numbers to put in your report.

The scoring logic (:class:`GameScore`, :class:`CorridorModel`) uses no Qt objects and is
unit-tested; :class:`CorridorGame` only draws it.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from .actuators import matches_trigger


@dataclass
class GameScore:
    on_target_s: float = 0.0
    total_s: float = 0.0
    hits: int = 0
    misses: int = 0
    false_alarms: int = 0

    @property
    def tracking_pct(self) -> float:
        return 100.0 * self.on_target_s / self.total_s if self.total_s > 0 else 0.0

    @property
    def hit_rate_pct(self) -> float:
        n = self.hits + self.misses
        return 100.0 * self.hits / n if n else 0.0

    @property
    def false_alarms_per_min(self) -> float:
        return 60.0 * self.false_alarms / self.total_s if self.total_s > 0 else 0.0


class CorridorModel:
    """Game state, advanced by :meth:`step` with the elapsed time and control input."""

    HISTORY_S = 6.0  # seconds of corridor visible on screen
    BEACON_WINDOW_S = 2.5

    def __init__(self, corridor_width: float = 0.3, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.width = corridor_width
        self.t = 0.0
        self.score = GameScore()
        self.ship_y = 0.0
        self.trail: deque[tuple[float, float]] = deque()  # (t, ship_y)
        self.beacon_until: float | None = None
        self.next_beacon_t = 4.0
        self.flash: tuple[str, float] | None = None  # ("HIT"/"MISS"/"FALSE", until)
        self._phase = [self.rng.uniform(0, 2 * math.pi) for _ in range(3)]

    def center(self, t: float) -> float:
        """Smooth pseudo-random corridor centre in [w/2, 1-w/2]."""
        p = self._phase
        s = 0.5 * math.sin(0.21 * t + p[0]) + 0.3 * math.sin(0.47 * t + p[1]) + 0.2 * math.sin(0.83 * t + p[2])
        half = self.width / 2
        return 0.5 + (0.5 - half) * s

    def in_corridor(self, y: float, t: float | None = None) -> bool:
        return abs(y - self.center(self.t if t is None else t)) <= self.width / 2

    def step(self, dt: float, control: float, events: list[str],
             triggers: tuple[str, ...] = ("DOUBLE_BLINK", "*_ON")) -> None:
        dt = max(0.0, min(dt, 0.5))
        self.t += dt
        self.ship_y = min(1.0, max(0.0, control))
        self.score.total_s += dt
        if self.in_corridor(self.ship_y):
            self.score.on_target_s += dt
        self.trail.append((self.t, self.ship_y))
        while self.trail and self.t - self.trail[0][0] > self.HISTORY_S:
            self.trail.popleft()

        # beacons
        if self.beacon_until is None and self.t >= self.next_beacon_t:
            self.beacon_until = self.t + self.BEACON_WINDOW_S
        if any(matches_trigger(e, triggers) for e in events):
            if self.beacon_until is not None:
                self.score.hits += 1
                self._end_beacon("HIT")
            else:
                self.score.false_alarms += 1
                self.flash = ("FALSE ALARM", self.t + 0.8)
        if self.beacon_until is not None and self.t > self.beacon_until:
            self.score.misses += 1
            self._end_beacon("MISS")

    def _end_beacon(self, label: str) -> None:
        self.beacon_until = None
        self.next_beacon_t = self.t + self.rng.uniform(3.0, 7.0)
        self.flash = (label, self.t + 0.8)

    def reset(self) -> None:
        self.__init__(self.width)


class CorridorGame(QWidget):
    """QPainter renderer for :class:`CorridorModel`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = CorridorModel()
        self.setMinimumSize(420, 300)

    def step(self, dt: float, control: float, events: list[str]) -> None:
        self.model.step(dt, control, events)
        self.update()

    def reset(self) -> None:
        self.model.reset()
        self.update()

    # -- drawing -------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        m = self.model
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        top, bottom = 50.0, h - 20.0
        span = bottom - top

        def y_px(v: float) -> float:
            return bottom - v * span

        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0, QColor("#0b1020"))
        bg.setColorAt(1, QColor("#16213e"))
        p.fillRect(self.rect(), QBrush(bg))

        ship_x = w * 0.3
        px_per_s = (w - ship_x) / (CorridorModel.HISTORY_S * 0.7)

        # corridor (past on the left of the ship, future on the right)
        upper, lower = QPainterPath(), QPainterPath()
        first = True
        x = 0.0
        while x <= w:
            t = m.t + (x - ship_x) / px_per_s
            c = m.center(t)
            pt_u, pt_l = QPointF(x, y_px(c + m.width / 2)), QPointF(x, y_px(c - m.width / 2))
            if first:
                upper.moveTo(pt_u)
                lower.moveTo(pt_l)
                first = False
            else:
                upper.lineTo(pt_u)
                lower.lineTo(pt_l)
            x += 6
        band = QPainterPath(upper)
        band.connectPath(lower.toReversed())
        band.closeSubpath()
        p.fillPath(band, QColor(80, 200, 255, 45))
        p.setPen(QPen(QColor("#4cc9f0"), 2))
        p.drawPath(upper)
        p.drawPath(lower)

        # ship trail
        p.setPen(QPen(QColor(255, 209, 102, 150), 2))
        prev = None
        for t, y in m.trail:
            pt = QPointF(ship_x + (t - m.t) * px_per_s, y_px(y))
            if prev is not None:
                p.drawLine(prev, pt)
            prev = pt

        # ship
        on = m.in_corridor(m.ship_y)
        sy = y_px(m.ship_y)
        ship = QPainterPath()
        ship.moveTo(ship_x + 16, sy)
        ship.lineTo(ship_x - 10, sy - 9)
        ship.lineTo(ship_x - 5, sy)
        ship.lineTo(ship_x - 10, sy + 9)
        ship.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#80ffb4") if on else QColor("#ff6b6b"))
        p.drawPath(ship)

        # beacon
        if m.beacon_until is not None:
            frac = max(0.0, (m.beacon_until - m.t) / CorridorModel.BEACON_WINDOW_S)
            r = 18 + 6 * math.sin(m.t * 10)
            cx, cy = w - 60, top + 30
            p.setBrush(QColor(255, 230, 80, int(120 + 135 * frac)))
            p.drawEllipse(QPointF(cx, cy), r, r)
            p.setPen(QPen(QColor("#fff3b0"), 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(QRectF(cx - 28, cy - 28, 56, 56), 90 * 16, int(-360 * 16 * frac))
            p.setPen(QColor("#fff3b0"))
            p.setFont(QFont("Sans", 10, QFont.Weight.Bold))
            p.drawText(QRectF(cx - 70, cy + 32, 140, 20), Qt.AlignmentFlag.AlignCenter, "FIRE!")

        # flash message
        if m.flash and m.t < m.flash[1]:
            colors = {"HIT": "#80ffb4", "MISS": "#ffd166", "FALSE ALARM": "#ff6b6b"}
            p.setPen(QColor(colors.get(m.flash[0], "#ffffff")))
            p.setFont(QFont("Sans", 22, QFont.Weight.Bold))
            p.drawText(QRectF(0, h / 2 - 20, w, 40), Qt.AlignmentFlag.AlignCenter, m.flash[0])

        # HUD
        s = m.score
        p.setPen(QColor("#e0e6f0"))
        p.setFont(QFont("Sans", 11, QFont.Weight.Bold))
        hud = (f"On target {s.tracking_pct:5.1f}%    Hits {s.hits}   Misses {s.misses}   "
               f"False alarms {s.false_alarms} ({s.false_alarms_per_min:.1f}/min)    t={s.total_s:5.0f}s")
        p.drawText(QRectF(12, 10, w - 24, 30), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, hud)
        p.end()
