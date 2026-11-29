"""
Mic-to-Arduino Controller (Volume or Pitch -> 0.0 to 1.0 over Serial)
---------------------------------------------------------------------
Reads raw audio from the laptop microphone (bypassing Windows AI noise
cancellation via WASAPI exclusive mode so sustained sounds aren't muted),
maps volume (dB) or pitch (Hz) to 0.0-1.0, and streams it over Serial.

Install dependencies:
    pip install sounddevice numpy pyserial
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import serial
import sounddevice as sd

# --- Settings ---
MODE = "volume"  # "volume" or "pitch"
SERIAL_PORT = "COM15"  # e.g. "COM15", or None to test without Arduino
BAUD_RATE = 115200

CHUNK = 2048  # ~43 ms per chunk (~23 updates/sec)
MIN_DB = -55  # Quiet threshold -> 0.0 (0 deg)
MAX_DB = -30  # Loud threshold  -> 1.0 (180 deg)
MIN_HZ = 150  # Lowest pitch    -> 0.0 (0 deg)
MAX_HZ = 1200  # Highest pitch   -> 1.0 (180 deg)
GATE_DB = -60  # Minimum loudness to update pitch
SMOOTHING = 0.1  # 0.0 = instant, 0.9 = very smooth
PRINT_EVERY = 4  # Print ~5 lines/sec (keeps IDLE fast)


def open_raw_mic() -> sd.InputStream:
    """Use WASAPI exclusive mode on Windows to bypass AI noise suppression."""
    try:
        api = next(a for a in sd.query_hostapis() if "WASAPI" in a["name"])
        idx = api["default_input_device"]
        info = sd.query_devices(idx)
        return sd.InputStream(
            device=idx,
            samplerate=int(info["default_samplerate"]),
            channels=info["max_input_channels"],
            blocksize=CHUNK,
            extra_settings=sd.WasapiSettings(exclusive=True),
        )
    except Exception:
        return sd.InputStream(channels=1, blocksize=CHUNK)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream microphone volume or pitch (0.0-1.0) over Serial to an Arduino."
    )
    parser.add_argument(
        "--port",
        default=SERIAL_PORT,
        help=f"Serial COM port, or 'none' to run without Arduino (default: {SERIAL_PORT}).",
    )
    parser.add_argument(
        "--mode",
        choices=["volume", "pitch"],
        default=MODE,
        help=f"Measurement mode: volume (dB) or pitch (Hz) (default: {MODE}).",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=BAUD_RATE,
        help=f"Serial baud rate (default: {BAUD_RATE}).",
    )
    return parser.parse_args(argv)


def _pause_if_frozen_tty() -> None:
    if getattr(sys, "frozen", False) and sys.stdin is not None and sys.stdin.isatty():
        try:
            input("Press Enter to exit...")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    mode = args.mode
    port_arg = args.port
    port = None if (port_arg is None or str(port_arg).strip().lower() in {"", "none"}) else str(port_arg).strip()
    baud = int(args.baud)

    ser = None
    try:
        if port:
            ser = serial.Serial(port, baud)
            time.sleep(2)  # Wait for Arduino auto-reset

        value = 0.0
        step = 0
        peak_hz = 0.0

        with open_raw_mic() as stream:
            freqs = np.fft.rfftfreq(CHUNK, 1 / stream.samplerate)
            pitch_band = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)
            port_label = port if port else "None (dry run)"
            print(
                f"Listening ({int(stream.samplerate)} Hz) | Mode: {mode} | Port: {port_label} | Ctrl+C to stop.",
                flush=True,
            )

            while True:
                audio, _ = stream.read(CHUNK)
                mono = audio[:, 0]
                db = float(20 * np.log10(np.sqrt(np.mean(mono**2)) + 1e-9))

                if mode == "volume":
                    raw = float(np.clip((db - MIN_DB) / (MAX_DB - MIN_DB), 0.0, 1.0))
                else:  # mode == "pitch"
                    if db < GATE_DB:
                        raw = value  # Hold last angle when quiet
                    else:
                        spectrum = np.abs(np.fft.rfft(mono * np.hanning(CHUNK)))
                        peak_hz = float(freqs[pitch_band][np.argmax(spectrum[pitch_band])])
                        raw = float(np.clip((peak_hz - MIN_HZ) / (MAX_HZ - MIN_HZ), 0.0, 1.0))

                value = SMOOTHING * value + (1 - SMOOTHING) * raw

                if ser:
                    ser.write(f"{value:.2f}\n".encode())

                step += 1
                if step % PRINT_EVERY == 0:
                    angle = int(value * 180)
                    reading = f"{db:5.1f} dB" if mode == "volume" else f"{peak_hz:6.0f} Hz"
                    bar = "#" * int(value * 30)
                    print(f"[{mode}] {reading} -> {angle:3d} deg ({value:.2f}) | {bar:<30}", flush=True)
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        _pause_if_frozen_tty()
        return 1
    finally:
        if ser:
            ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
