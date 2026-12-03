"""Command line: ``python mind_pilot.py`` (GUI) or ``python mind_pilot.py --headless ...``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .actuators import ConsoleActuator, LslOutletActuator, ServoActuator, StepperActuator, list_serial_ports
from .control import Calibration, CalibrationError, MapperConfig
from .decoders import DECODERS, RECOMMENDED, create_decoder
from .engine import BciPipeline, SessionLogger
from .sources import LslMarkerListener, LslSource, SignalSource, SimulatedSource, discover_streams


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="mind_pilot",
        description="MindPilot - BCI control hub for the BIU BCI Workshop hardware "
                    "(OpenBCI Ganglion, Arduino ECG/EMG, servo, stepper).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python mind_pilot.py                                   # GUI\n"
               "  python mind_pilot.py --headless --source sim:ganglion --decoder blink --autopilot\n"
               "  python mind_pilot.py --headless --source obci --channels 2,4 --decoder jaw_clench "
               "--calibrate --servo COM5 --servo-mode toggle\n"
               "  python mind_pilot.py --headless --source ArduinoBioSignals --decoder emg_envelope --servo COM7\n")
    p.add_argument("--headless", action="store_true", help="Run without the GUI (terminal output).")
    p.add_argument("--source", default="sim:ganglion",
                   help="'sim:ganglion' | 'sim:emg' | 'sim:ecg' | part of an LSL stream name (e.g. obci).")
    p.add_argument("--channels", default="", help="1-based channels as in OpenBCI GUI, e.g. '2,4'.")
    p.add_argument("--decoder", default="", choices=["", *DECODERS], help="Decoder (default: best for source).")
    p.add_argument("--autopilot", action="store_true", help="Simulator acts out blinks/clench/relax on a 30 s loop.")
    p.add_argument("--calibrate", action="store_true", help="Run the rest/active calibration first (headless).")
    p.add_argument("--calib-seconds", type=float, default=8.0, help="Seconds per calibration phase.")
    p.add_argument("--load-calibration", type=Path, help="Load a calibration JSON.")
    p.add_argument("--save-calibration", type=Path, help="Save the calibration JSON after calibrating.")
    p.add_argument("--smoothing", type=float, default=0.3, help="Smoothing time-constant in seconds.")
    p.add_argument("--invert", action="store_true", help="Invert the control value.")
    p.add_argument("--servo", default="", help="Serial port of Servo_From_Serial_Demo (e.g. COM5, /dev/ttyUSB0).")
    p.add_argument("--servo-mode", default="continuous", choices=ServoActuator.MODES)
    p.add_argument("--stepper", default="", help="Serial port of Day1_Arduino_Controller.")
    p.add_argument("--lsl-out", action="store_true", help="Publish MindPilotControl/MindPilotEvents to LSL.")
    p.add_argument("--studio-events", action="store_true", help="Also listen to Neuro/Biofeedback Studio events.")
    p.add_argument("--log", type=Path, help="Write a CSV session log.")
    p.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = until Ctrl+C).")
    p.add_argument("--list", action="store_true", help="List LSL streams and serial ports, then exit.")
    return p.parse_args(argv)


def make_source(spec: str, autopilot: bool = False, timeout_s: float = 2.0) -> SignalSource:
    if spec.startswith("sim"):
        profile = spec.split(":", 1)[1] if ":" in spec else "ganglion"
        return SimulatedSource(profile, autopilot=autopilot)
    streams = discover_streams(timeout_s)
    for meta in streams:
        if spec.lower() in meta.name.lower() or spec.lower() in meta.stype.lower():
            return LslSource(meta)
    names = ", ".join(m.name for m in streams) or "none found"
    raise SystemExit(f"No LSL stream matching '{spec}'. Streams on the network: {names}.\n"
                     "OpenBCI GUI: Networking -> LSL -> Stream 1 = TimeSeriesRaw -> Start LSL Stream.")


def recommended_decoder(source: SignalSource) -> str:
    if isinstance(source, SimulatedSource):
        return RECOMMENDED[source.profile]
    if source.n_channels == 1 and source.fs <= 60:
        return RECOMMENDED["control"]
    return RECOMMENDED["ganglion"] if source.n_channels >= 2 else RECOMMENDED["emg"]


def parse_channels(text: str, source: SignalSource) -> list[int]:
    if not text.strip():
        return list(source.default_channels)
    try:
        chans = [int(c) - 1 for c in text.replace(" ", "").split(",") if c]
    except ValueError as exc:
        raise SystemExit(f"--channels must look like '2,4' (got '{text}')") from exc
    if any(c < 0 or c >= source.n_channels for c in chans):
        raise SystemExit(f"--channels must be between 1 and {source.n_channels}")
    return chans


def _console_calibration(pipe: BciPipeline, seconds: float) -> None:
    dec = pipe.decoder
    for phase, prompt in (("rest", dec.rest_prompt), ("active", dec.active_prompt)):
        print(f"\n[CALIBRATION - {phase.upper()}] {prompt}")
        for k in (3, 2, 1):
            print(f"  starting in {k}...")
            _run_for(pipe, 1.0)
        pipe.begin_calibration_phase(phase)
        _run_for(pipe, seconds, quiet=True)
        pipe.end_calibration_phase()
    try:
        cal = pipe.finish_calibration()
        print(f"\nCalibration OK: rest={cal.low:.4g}, active={cal.high:.4g}, "
              f"Cohen's d={cal.separability:.2f} ({cal.quality})\n")
    except CalibrationError as exc:
        print(f"\nCalibration FAILED: {exc}\nFalling back to auto-range.\n")


def _run_for(pipe: BciPipeline, seconds: float, quiet: bool = False) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        res = pipe.tick()
        for err in res.errors:
            print(f"!! {err}")
        time.sleep(0.03)


def run_headless(args: argparse.Namespace) -> int:
    source = make_source(args.source, autopilot=args.autopilot)
    channels = parse_channels(args.channels, source)
    decoder = create_decoder(args.decoder or recommended_decoder(source))
    print(f"Source : {source.name}  ({source.n_channels} ch @ {source.fs:g} Hz)")
    print(f"Chans  : {[c + 1 for c in channels]}  ({', '.join(source.labels[c] for c in channels)})")
    print(f"Decoder: {decoder.title}")
    logger = SessionLogger(args.log) if args.log else None
    markers = None
    if args.studio_events:
        markers = LslMarkerListener()
        print(f"Studio event streams found: {markers.start()}")
    pipe = BciPipeline(source, channels, decoder, MapperConfig(smoothing_s=args.smoothing, invert=args.invert),
                       marker_listener=markers, logger=logger)
    pipe.start()
    if args.load_calibration:
        pipe.set_calibration(Calibration.load(args.load_calibration))
    if args.calibrate:
        _console_calibration(pipe, args.calib_seconds)
        if args.save_calibration and pipe.mapper.calibration is not None:
            pipe.mapper.calibration.save(args.save_calibration)
    pipe.add_actuator(ConsoleActuator())
    if args.servo:
        pipe.add_actuator(ServoActuator(args.servo, mode=args.servo_mode))
    if args.stepper:
        pipe.add_actuator(StepperActuator(args.stepper))
    if args.lsl_out:
        pipe.add_actuator(LslOutletActuator())
    for act in pipe.actuators:
        print(f"Output : {act.describe()}")
    print("Running - Ctrl+C to stop.\n")
    try:
        _run_for(pipe, args.duration if args.duration > 0 else float("inf"))
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        counts = ", ".join(f"{k}={v}" for k, v in sorted(pipe.event_counts.items())) or "none"
        print(f"\nStopped. Event counts: {counts}")
    return 0


def list_everything() -> int:
    print("LSL streams:")
    try:
        streams = discover_streams(2.0)
        for m in streams:
            print(f"  {m.display}   labels={m.labels}")
        if not streams:
            print("  (none) - start OpenBCI GUI LSL / serial_to_lsl.py / a Studio first")
    except Exception as exc:
        print(f"  LSL unavailable: {exc}")
    print("Serial ports:")
    for dev, desc in list_serial_ports() or [("(none)", "")]:
        print(f"  {dev}  {desc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        return list_everything()
    if args.headless:
        return run_headless(args)
    from .gui import run_gui

    return run_gui(args)


if __name__ == "__main__":
    sys.exit(main())
