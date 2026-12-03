"""Actuators: where the control signal goes. Each speaks the protocol of an
*existing* course sketch, so no new Arduino code is needed.

=====================  ===================================================  ==========================
Actuator               Upload this sketch                                   Protocol (115200 baud)
=====================  ===================================================  ==========================
ServoActuator          Scripts/Servo_From_Serial_Demo                       ``"0.50\\n"`` -> 0-180 deg, pin 3
StepperActuator        Scripts/Day_1_Assignment_StepMotor/                  ``GOTO:<deg>``, ``BLINK:G:<n>``
                       Day1_Arduino_Controller
LslOutletActuator      (none - publishes ``MindPilotControl`` + ``MindPilotEvents`` for LabRecorder / your code)
ConsoleActuator        (none - prints to the terminal)
=====================  ===================================================  ==========================

Serial ports accept pyserial URLs too, e.g. ``loop://`` to test without an Arduino.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from .control import ControlState

ARDUINO_BOOT_S = 2.0  # Uno auto-resets when the port opens; wait before writing


def list_serial_ports() -> list[tuple[str, str]]:
    """``[(device, description), ...]`` of serial ports (Arduino first)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    ports = [(p.device, p.description or "") for p in list_ports.comports()]
    ports.sort(key=lambda p: not any(k in p[1].lower() for k in ("arduino", "ch340", "usb serial", "ftdi")))
    return ports


def matches_trigger(event: str, triggers: tuple[str, ...]) -> bool:
    """``'*_ON'`` matches any threshold-crossing event (CLENCH_ON, RELAXED_ON...)."""
    return event in triggers or ("*_ON" in triggers and event.endswith("_ON"))


class Actuator(ABC):
    name: str = "actuator"

    def connect(self) -> None:  # noqa: B027
        pass

    def close(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def update(self, state: ControlState, events: list[str], now: float) -> None:
        """Called every pipeline tick with the latest control state and new events."""

    def describe(self) -> str:
        return self.name


class _SerialActuator(Actuator):
    def __init__(self, port: str, baud: int = 115200) -> None:
        self.port = port
        self.baud = baud
        self.ser: Any = None
        self._opened_at = 0.0
        self.sent: list[str] = []  # last commands (for the GUI log & tests)
        self._rx = ""

    def connect(self) -> None:
        import serial

        self.ser = serial.serial_for_url(self.port, baudrate=self.baud, timeout=0, write_timeout=0.2)
        self._opened_at = time.monotonic()

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    @property
    def ready(self) -> bool:
        if self.ser is None:
            return False
        is_real = not str(self.port).startswith(("loop://", "spy://", "socket://"))
        return not is_real or time.monotonic() - self._opened_at >= ARDUINO_BOOT_S

    def write_line(self, text: str) -> None:
        if not self.ready:
            return
        self.ser.write((text + "\n").encode("ascii"))
        self.sent.append(text)
        del self.sent[:-50]

    def read_lines(self) -> list[str]:
        if self.ser is None:
            return []
        try:
            raw = self.ser.read(self.ser.in_waiting or 0)
        except Exception:
            return []
        self._rx += raw.decode("ascii", errors="ignore")
        *lines, self._rx = self._rx.split("\n")
        return [ln.strip() for ln in lines if ln.strip()]


class ServoActuator(_SerialActuator):
    """SG90 servo through ``Servo_From_Serial_Demo.ino``.

    Modes
    -----
    ``continuous`` value 0-1 -> angle 0-180 (proportional control)
    ``toggle``     each trigger event flips between 0 and 180 deg (gripper open/close)
    ``pulse``      each trigger event moves to 180 deg for ``pulse_s`` then back (press a button)
    """

    MODES = ("continuous", "toggle", "pulse")

    def __init__(self, port: str, mode: str = "continuous", baud: int = 115200,
                 trigger_events: tuple[str, ...] = ("DOUBLE_BLINK", "*_ON"),
                 min_interval_s: float = 0.04, deadband: float = 0.01, pulse_s: float = 0.6) -> None:
        super().__init__(port, baud)
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode = mode
        self.trigger_events = trigger_events
        self.min_interval_s = min_interval_s
        self.deadband = deadband
        self.pulse_s = pulse_s
        self.name = f"Servo [{mode}] @ {port}"
        self._last_sent_value: float | None = None
        self._last_sent_t = 0.0
        self._toggle_state = 0.0
        self._pulse_until = 0.0

    def target(self, state: ControlState, events: list[str], now: float) -> float:
        triggered = any(matches_trigger(e, self.trigger_events) for e in events)
        if self.mode == "continuous":
            return state.value
        if self.mode == "toggle":
            if triggered:
                self._toggle_state = 1.0 - self._toggle_state
            return self._toggle_state
        if triggered:
            self._pulse_until = now + self.pulse_s
        return 1.0 if now < self._pulse_until else 0.0

    def update(self, state: ControlState, events: list[str], now: float) -> None:
        value = self.target(state, events, now)
        changed = self._last_sent_value is None or abs(value - self._last_sent_value) >= self.deadband
        if changed and now - self._last_sent_t >= self.min_interval_s and self.ready:
            self.write_line(f"{value:.2f}")
            self._last_sent_value = value
            self._last_sent_t = now
        self.read_lines()  # drain anything the board echoes


class StepperActuator(_SerialActuator):
    """28BYJ-48 stepper + LEDs through the Day-1 ``Day1_Arduino_Controller.ino``.

    The dial angle follows the control value (0-1 -> 0-``max_deg``). Each trigger
    event also blinks the green LED once. Sends a new GOTO only after the board
    replies ``OK:GOTO``, so commands never pile up.
    """

    def __init__(self, port: str, max_deg: float = 180.0, step_deg: float = 5.0, baud: int = 115200,
                 trigger_events: tuple[str, ...] = ("DOUBLE_BLINK", "*_ON")) -> None:
        super().__init__(port, baud)
        self.max_deg = max_deg
        self.step_deg = step_deg
        self.trigger_events = trigger_events
        self.name = f"Stepper dial @ {port}"
        self._busy_since: float | None = None
        self._last_deg: float | None = None

    def update(self, state: ControlState, events: list[str], now: float) -> None:
        for line in self.read_lines():
            if line.startswith(("OK:GOTO", "OK:HOME")):
                self._busy_since = None
        if self._busy_since is not None and now - self._busy_since > 5.0:
            self._busy_since = None  # lost reply - don't block forever
        if not self.ready:
            return
        if any(matches_trigger(e, self.trigger_events) for e in events):
            self.write_line("BLINK:G:1")
        deg = round(state.value * self.max_deg / self.step_deg) * self.step_deg
        if self._busy_since is None and (self._last_deg is None or abs(deg - self._last_deg) >= self.step_deg):
            self.write_line(f"GOTO:{deg:.1f}")
            self._last_deg = deg
            self._busy_since = now


class LslOutletActuator(Actuator):
    """Publish the control value + events to LSL (record with LabRecorder, or read from your own script)."""

    def __init__(self, rate_hz: float = 25.0) -> None:
        self.name = "LSL outlets: MindPilotControl + MindPilotEvents"
        self.rate_hz = rate_hz
        self._ctrl: Any = None
        self._ev: Any = None
        self._last = 0.0

    def connect(self) -> None:
        from pylsl import StreamInfo, StreamOutlet, cf_float32, cf_string

        info = StreamInfo("MindPilotControl", "Control", 2, self.rate_hz, cf_float32, "biu_bci_mindpilot_ctrl")
        chans = info.desc().append_child("channels")
        for label, unit in (("control_value", "0-1"), ("active", "bool")):
            ch = chans.append_child("channel")
            ch.append_child_value("label", label)
            ch.append_child_value("unit", unit)
        self._ctrl = StreamOutlet(info)
        self._ev = StreamOutlet(StreamInfo("MindPilotEvents", "Markers", 1, 0.0, cf_string, "biu_bci_mindpilot_ev"))

    def close(self) -> None:
        self._ctrl = self._ev = None

    def update(self, state: ControlState, events: list[str], now: float) -> None:
        if self._ctrl is None:
            return
        if now - self._last >= 1.0 / self.rate_hz:
            self._ctrl.push_sample([state.value, 1.0 if state.active else 0.0])
            self._last = now
        for e in events:
            self._ev.push_sample([e])


class ConsoleActuator(Actuator):
    name = "Console"

    def __init__(self, every_s: float = 0.5) -> None:
        self.every_s = every_s
        self._last = 0.0

    def update(self, state: ControlState, events: list[str], now: float) -> None:
        for e in events:
            print(f"  >> {e}")
        if now - self._last >= self.every_s:
            self._last = now
            bar = "#" * int(round(state.value * 30))
            feat = "   n/a" if state.feature is None else f"{state.feature:8.3f}"
            print(f"feature={feat} value={state.value:4.2f} |{bar:<30}| {'ACTIVE' if state.active else ''}")
