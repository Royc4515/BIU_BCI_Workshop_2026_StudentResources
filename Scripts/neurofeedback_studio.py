"""Launcher for the Real-Time 2-Channel EEG Neurofeedback Studio (GUI or headless)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time 2-Channel EEG Neurofeedback Studio (OpenBCI GUI LSL or Simulator)."
    )
    parser.add_argument("--headless", action="store_true", help="Run spectral DSP + LSL broadcasting without Qt GUI.")
    parser.add_argument("--stream", default=None, help="Input LSL stream name (partial match) or 'synthetic'.")
    parser.add_argument("--ch1", type=int, default=0, help="0-based first EEG channel index (-1 for none; default: 0).")
    parser.add_argument("--ch2", type=int, default=1, help="0-based second EEG channel index (-1 for none; default: 1).")
    parser.add_argument(
        "--raw-input",
        action="store_true",
        help="Disable preprocessed pass-through and apply full causal 1-45 Hz + 50 Hz notch filters.",
    )
    parser.add_argument("--calibration", type=Path, default=None, help="Optional neurofeedback calibration JSON path.")
    parser.add_argument("--record", type=Path, default=None, help="Record raw, filtered, features, and events via separate LSL process.")
    parser.add_argument("--no-signals", action="store_true", help="Start GUI with EEG waveform traces hidden.")
    parser.add_argument("--no-features", action="store_true", help="Start GUI with PSD & band history graphs hidden.")
    parser.add_argument("--no-lsl", action="store_true", help="Disable outgoing Neurofeedback LSL outlets.")
    parser.add_argument("--auto-start", action="store_true", help="Automatically start streaming after GUI opens.")
    return parser.parse_args(argv)


def _resolve_headless_source(stream_name: str | None, preprocessed: bool) -> tuple[object, float, str]:
    from neurofeedback.lsl_io import LSLInputSource, SyntheticEEGSource, discover_eeg_lsl_streams

    target = (stream_name or "synthetic").strip()
    if target.lower() == "synthetic":
        return SyntheticEEGSource(fs=200.0, preprocessed=preprocessed), 200.0, "SyntheticEEGSignals"

    deadline = time.monotonic() + 3.0
    while True:
        for meta in discover_eeg_lsl_streams(timeout_s=0.8):
            if target.lower() in meta["name"].lower():
                fs = meta["nominal_srate"] if meta["nominal_srate"] > 0 else 200.0
                return LSLInputSource(meta["info"]), float(fs), str(meta["name"])
        if time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    raise RuntimeError(f"Could not find EEG LSL input stream matching {target!r}")


def _spawn_recorder(out_dir: Path, raw_stream_name: str) -> subprocess.Popen[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder_script = SCRIPT_DIR / "neurofeedback_recorder.py"
    return subprocess.Popen(
        [
            sys.executable, "-u", str(recorder_script),
            "--out-dir", str(out_dir),
            "--raw-stream", raw_stream_name,
            "--stdin-stop",
        ],
        stdin=subprocess.PIPE,
        text=True,
    )


def _stop_recorder(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.write("STOP\n")
            proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=5.0)
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def _run_headless(args: argparse.Namespace) -> int:
    from neurofeedback.engine import NeurofeedbackEngine
    from neurofeedback.models import NeuroPipelineConfig

    cfg = NeuroPipelineConfig(input_already_preprocessed=not args.raw_input, notch_50hz=bool(args.raw_input))
    engine = NeurofeedbackEngine(cfg)
    engine.set_display_recording(False, False)

    if args.calibration is not None:
        engine.load_calibration(args.calibration)

    try:
        source, fs, resolved_name = _resolve_headless_source(args.stream, preprocessed=not args.raw_input)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1

    broadcast = (not args.no_lsl) or (args.record is not None)
    engine.start(
        source,  # type: ignore[arg-type]
        fs=fs,
        ch1_idx=args.ch1,
        ch2_idx=args.ch2,
        broadcast_lsl=broadcast,
        start_thread=True,
    )
    rec_proc = _spawn_recorder(args.record, resolved_name) if args.record is not None else None
    print(
        f"Headless Neurofeedback Studio | stream={resolved_name} @ {fs:.0f} Hz | "
        f"mode={'Preprocessed' if cfg.input_already_preprocessed else 'Raw+Filters'} | LSL={'ON' if broadcast else 'OFF'}",
        flush=True,
    )
    try:
        while engine.running:
            time.sleep(2.0)
            snap, _, t_latest, _, _, _, _, n_samples = engine.get_feature_render_data()
            print(
                f"[t={t_latest:6.1f}s | n={n_samples}] "
                f"Alpha={100*snap.alpha_rel:4.1f}% | Beta={100*snap.beta_rel:4.1f}% | "
                f"Eng={snap.engagement_idx:4.2f} | Ctrl={snap.neurofeedback_norm:.2f} | Art={int(snap.artifact_flag)}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nStopping headless Neurofeedback Studio...", flush=True)
    finally:
        _stop_recorder(rec_proc)
        engine.stop()

    if engine.last_error:
        print(f"Engine error: {engine.last_error}", file=sys.stderr, flush=True)
        return 1
    return 0


def _run_gui(args: argparse.Namespace) -> int:
    from PyQt6.QtWidgets import QApplication

    from neurofeedback.main_window import NeurofeedbackWindow

    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    win = NeurofeedbackWindow(show_signals=not args.no_signals, show_features=not args.no_features)
    if args.raw_input:
        win.cb_preprocessed.setChecked(False)
    if args.no_lsl and args.record is None:
        win.lsl_out_cb.setChecked(False)
    if args.calibration is not None:
        win.load_calibration_from_path(args.calibration)
    if args.stream is not None:
        win.select_stream_by_name(args.stream, refresh=True)
    if args.ch1 != 0 or args.ch2 != 1:
        win.select_channels(args.ch1, args.ch2)
    if args.auto_start:
        win.start_stream()
        if args.record is not None:
            win.start_recording(args.record)

    win.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.headless:
        return _run_headless(args)
    return _run_gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
