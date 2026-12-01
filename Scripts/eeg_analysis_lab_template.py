"""
Guided EEG Analysis Lab — Student Fill-in-the-Blanks Template
=============================================================

Run this script cell-by-cell (`# %%` in VS Code / Spyder) OR sequentially in Python.
Follow each **STUDENT TODO** block in order — we deliberately build every step from
raw arrays using NumPy, SciPy, and Matplotlib (before ever relying on black-box toolboxes)
so you understand the exact mathematics of EEG preprocessing, artifacts, ERPs, and
time-frequency analysis.

How to use with your dataset:
  1. Keep `RAW_DATA_PATH = None` to practice on the built-in 5-minute 4-channel synthetic
     dataset (includes eye blinks, jaw EMG bursts, 50 Hz hum, oddball ERPs, and ground truth).
  2. When ready for real recordings, set `RAW_DATA_PATH` and `GROUND_TRUTH_PREPROCESSED_PATH`
     inside `DATASET_CONFIG` below (supports `.csv`, `.txt`, folders of CSVs, `.mat`, `.npz`, `.xdf`).
"""

# %%
# =============================================================================
# PART 0 — Initialization & Package Setup
# =============================================================================
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# Set True if you need the script to automatically `pip install` missing packages.
AUTO_INSTALL_MISSING = False

REQUIRED_PACKAGES = ["numpy", "scipy", "matplotlib"]
OPTIONAL_PACKAGES = ["pandas", "pyxdf"]


def ensure_packages(required: list[str], optional: list[str], auto_install: bool = False) -> None:
    """Verify required Python packages are installed (and optionally install missing ones)."""
    import importlib.util

    missing_req = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    missing_opt = [pkg for pkg in optional if importlib.util.find_spec(pkg) is None]

    if missing_req:
        cmd_str = f"{sys.executable} -m pip install {' '.join(missing_req)}"
        if auto_install:
            print(f"[Part 0] Installing missing packages: {missing_req} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_req])
        else:
            raise SystemExit(
                f"[Part 0] Missing required packages: {missing_req}.\n"
                f"Run this command or set AUTO_INSTALL_MISSING = True:\n  {cmd_str}"
            )
    if missing_opt:
        print(
            f"[Part 0] Optional loaders not installed ({missing_opt}). "
            "Built-in/NPZ/MAT still work; install pandas/pyxdf if loading CSV/XDF."
        )
    else:
        print("[Part 0] All required & optional packages are ready.")


ensure_packages(REQUIRED_PACKAGES, OPTIONAL_PACKAGES, auto_install=AUTO_INSTALL_MISSING)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon
from scipy import signal, stats
from scipy.interpolate import RBFInterpolator

SAVE_FIG_DIR = Path(os.environ["EEG_LAB_SAVE_DIR"]).resolve() if os.environ.get("EEG_LAB_SAVE_DIR") else None
if SAVE_FIG_DIR is not None:
    SAVE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.ioff()


def finish_figure(fig: plt.Figure, filename: str) -> None:
    """Display interactive figure (or save to EEG_LAB_SAVE_DIR in headless mode)."""
    fig.tight_layout()
    if SAVE_FIG_DIR is not None:
        out_path = SAVE_FIG_DIR / filename
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Saved figure] {out_path.name}")
    else:
        plt.show()


def todo_ready(val: Any, task_label: str) -> bool:
    """Friendly helper so incomplete TODO sections print guidance instead of crashing."""
    if val is None:
        print(f"[TODO Pending] Complete '{task_label}' above to unlock this step.")
        return False
    return True


STANDARD_1020_COORDS: dict[str, tuple[float, float]] = {
    "Fp1": (-0.31, 0.85), "Fp2": (0.31, 0.85),
    "AF7": (-0.54, 0.72), "AF8": (0.54, 0.72),
    "F7": (-0.70, 0.48),  "F3": (-0.38, 0.48), "Fz": (0.00, 0.48), "F4": (0.38, 0.48), "F8": (0.70, 0.48),
    "FT7": (-0.82, 0.24), "FC3": (-0.42, 0.24), "FCz": (0.00, 0.24), "FC4": (0.42, 0.24), "FT8": (0.82, 0.24),
    "T7": (-0.88, 0.00),  "C3": (-0.45, 0.00), "Cz": (0.00, 0.00), "C4": (0.45, 0.00), "T8": (0.88, 0.00),
    "TP9": (-0.90, -0.26), "TP7": (-0.82, -0.26), "CP3": (-0.42, -0.26), "CPz": (0.00, -0.26),
    "CP4": (0.42, -0.26), "TP8": (0.82, -0.26), "TP10": (0.90, -0.26),
    "P7": (-0.70, -0.52), "P3": (-0.38, -0.52), "Pz": (0.00, -0.52), "P4": (0.38, -0.52), "P8": (0.70, -0.52),
    "O1": (-0.31, -0.85), "Oz": (0.00, -0.85), "O2": (0.31, -0.85),
}


# %%
# =============================================================================
# PART 1 — Dataset Configuration, Loading & Raw Observation
# =============================================================================
DATASET_CONFIG: dict[str, Any] = {
    "RAW_DATA_PATH": None,                   # Set path to CSV/TXT/folder/MAT/NPZ/XDF (None = built-in demo)
    "GROUND_TRUTH_PREPROCESSED_PATH": None,  # Optional path to already-preprocessed reference data
    "FS_HZ": 256.0,
    "CHANNEL_NAMES": None,
    "EVENT_COL": None,
    "SESSION_INDEX": 0,
    "TRIM_FROM_SAMPLE": None,
    "TRIM_TO_SAMPLE": None,
    "TARGET_CH_NAME": "AF7",                 # Electrode explored in Parts 2-4
    "ERP_CH_NAME": "TP9",                    # Electrode explored in Parts 5-7
}


def generate_synthetic_eeg_dataset(
    duration_s: float = 300.0,
    fs: float = 256.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a realistic 5-minute 4-channel EEG recording + artifacts + ground truth."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs))
    t = np.arange(n_samples, dtype=float) / fs
    ch_names = ["TP9", "AF7", "AF8", "TP10"]
    n_ch = len(ch_names)

    # 1. Pink 1/f background
    white = rng.normal(0.0, 1.0, size=(n_samples, n_ch))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    scale = 1.0 / np.maximum(freqs, 0.5) ** 0.85
    scale[0] = 0.0
    pink = np.fft.irfft(np.fft.rfft(white, axis=0) * scale[:, None], n=n_samples, axis=0)
    pink = pink / np.std(pink, axis=0, keepdims=True) * 11.5

    # 2. Time-varying Alpha & Beta states
    alpha_env = np.full(n_samples, 0.35)
    alpha_env[(t >= 55.0) & (t < 115.0)] = 1.45
    alpha_env[(t >= 195.0) & (t < 245.0)] = 1.55
    beta_env = np.full(n_samples, 0.30)
    beta_env[(t >= 120.0) & (t < 190.0)] = 0.95

    phase_a = 2.0 * np.pi * (10.2 * t + 0.15 * np.cumsum(rng.normal(0, 0.02, n_samples)))
    phase_b = 2.0 * np.pi * (18.5 * t)
    neural = pink.copy()
    neural += (alpha_env[:, None] * 11.0 * np.sin(phase_a)[:, None]) * np.array([1.25, 0.55, 0.50, 1.35])[None, :]
    neural += (beta_env[:, None] * 4.5 * np.sin(phase_b)[:, None]) * np.array([0.45, 0.90, 0.95, 0.45])[None, :]

    # 3. Oddball visual events (1 = Standard, 2 = Target) + N170 & P300 components
    markers = np.zeros(n_samples, dtype=int)
    event_samples = np.arange(int(8.0 * fs), int((duration_s - 4.0) * fs), int(3.15 * fs))
    target_flags = rng.random(len(event_samples)) < 0.24
    if np.sum(target_flags) < 16:
        target_flags[::5] = True

    erp_signal = np.zeros((n_samples, n_ch), dtype=float)
    erp_t = np.arange(0, int(0.8 * fs), dtype=float) / fs
    n170_tmpl = -8.5 * np.exp(-(((erp_t - 0.170) / 0.028) ** 2))
    p300_tmpl = 11.5 * np.exp(-(((erp_t - 0.330) / 0.065) ** 2))

    for ev_s, is_targ in zip(event_samples, target_flags):
        markers[ev_s] = 2 if is_targ else 1
        end_s = min(n_samples, ev_s + len(erp_t))
        k = end_s - ev_s
        amp_scale = 1.0 + rng.normal(0.0, 0.18)
        if is_targ:
            w_n170 = np.array([1.2, 0.35, 0.35, 1.25]) * amp_scale
            w_p300 = np.array([0.9, 0.75, 0.75, 1.0]) * amp_scale
        else:
            w_n170 = np.array([0.55, 0.2, 0.2, 0.55]) * amp_scale
            w_p300 = np.array([0.22, 0.18, 0.18, 0.22]) * amp_scale
        erp_signal[ev_s:end_s, :] += n170_tmpl[:k, None] * w_n170 + p300_tmpl[:k, None] * w_p300

    clean_brain = neural + erp_signal

    # 4. Realistic Raw Artifacts added on top of `clean_brain`:
    raw = clean_brain.copy()
    raw += (
        np.array([45.0, -35.0, 28.0, 60.0])[None, :]
        + 38.0 * np.sin(2.0 * np.pi * 0.045 * t)[:, None]
        + 22.0 * np.cos(2.0 * np.pi * 0.11 * t[:, None] + np.array([0.0, 0.8, 1.5, 2.2])[None, :])
    )
    raw += 26.0 * np.sin(2.0 * np.pi * 50.0 * t + 0.4)[:, None]
    raw += 4.0 * np.sin(2.0 * np.pi * 100.0 * t + 1.1)[:, None]

    blink_times = [22.4, 48.2, 74.6, 108.3, 141.0, 179.5, 212.8, 258.4, 283.1]
    blink_w = np.array([0.28, 1.0, 0.96, 0.25])
    for bt in blink_times:
        pulse = 175.0 * np.exp(-(((t - bt) / 0.13) ** 2)) - 40.0 * np.exp(-(((t - (bt + 0.25)) / 0.18) ** 2))
        raw += pulse[:, None] * blink_w[None, :]

    emg_sos = signal.butter(3, [28.0, 65.0], btype="bandpass", fs=fs, output="sos")
    emg_noise = signal.sosfiltfilt(emg_sos, rng.normal(0.0, 1.0, size=(n_samples, n_ch)), axis=0)
    emg_noise = emg_noise / np.std(emg_noise, axis=0, keepdims=True) * 42.0
    for j0, j1 in [(91.0, 94.5), (229.0, 232.8)]:
        win_mask = (t >= j0) & (t <= j1)
        envelope = np.zeros(n_samples)
        envelope[win_mask] = np.hanning(int(np.sum(win_mask)))
        raw += emg_noise * envelope[:, None] * np.array([0.85, 1.15, 1.10, 0.80])[None, :]

    sos_gt = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=fs, output="sos")
    b_n, a_n = signal.iirnotch(50.0, 30.0, fs=fs)
    gt_clean = signal.sosfiltfilt(sos_gt, signal.filtfilt(b_n, a_n, clean_brain, axis=0), axis=0)

    return {
        "raw": raw,
        "fs": float(fs),
        "t": t,
        "ch_names": ch_names,
        "markers": markers,
        "event_labels": {1: "Standard", 2: "Target"},
        "ground_truth": gt_clean,
        "ground_truth_note": "Simulated external pipeline: 1-40 Hz BP + 50 Hz notch on artifact-free neural+ERP.",
        "source_description": "Built-in Synthetic 4-Ch EEG (TP9/AF7/AF8/TP10, 256 Hz, 5 min)",
    }


def _read_tabular_eeg(
    path: Path,
    fs_hint: float,
    event_col: str | None = None,
    ch_names_hint: list[str] | None = None,
) -> tuple[np.ndarray, float, list[str], np.ndarray]:
    """Load CSV/TXT from EEG-ExPy, PhysioNet OpenBCI Ganglion, or generic CSV."""
    import pandas as pd

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    exg_cols = [c for c in df.columns if c.lower().startswith("exg channel")]
    if exg_cols:
        data = df[exg_cols[:4]].to_numpy(dtype=float)
        ch_names = ch_names_hint or (["T7", "F8", "Cz", "P4"][: data.shape[1]])
        fs = 200.0 if fs_hint == 256.0 and len(df.columns) >= 14 else float(fs_hint)
        if "Timestamp" in df.columns and len(df) > 10:
            dt = float(df["Timestamp"].iloc[-1] - df["Timestamp"].iloc[0])
            if dt > 1.0 and abs(((len(df) - 1) / dt) - 200.0) < 10.0:
                fs = 200.0
        return data, fs, ch_names, np.zeros(len(data), dtype=int)

    if all(c in df.columns for c in ("T7", "F8", "Cz", "P4")) and "timestamps" not in [c.lower() for c in df.columns]:
        ordered = ["T7", "F8", "Cz", "P4"]
        data = df[ordered].to_numpy(dtype=float)
        fs = 200.0 if fs_hint == 256.0 else float(fs_hint)
        return data, fs, ordered, np.zeros(len(data), dtype=int)

    muse_cols = [c for c in ("TP9", "AF7", "AF8", "TP10") if c in df.columns]
    fs = float(fs_hint)
    if "timestamps" in df.columns and len(df) > 10:
        dt = float(df["timestamps"].iloc[-1] - df["timestamps"].iloc[0])
        if dt > 1.0 and 50.0 < ((len(df) - 1) / dt) < 2000.0:
            fs = float(round((len(df) - 1) / dt))

    ignore = {"timestamps", "timestamp", "time", "time_s", "index", "unnamed: 0", "right aux", "marker", "marker0", "stim", "event"}
    ch_cols = muse_cols or [c for c in df.columns if c.lower() not in ignore]
    data = df[ch_cols].to_numpy(dtype=float)
    mk_col = event_col or next((c for c in ("Marker", "Marker0", "marker", "marker0", "stim", "event") if c in df.columns), None)
    markers = df[mk_col].fillna(0).to_numpy(dtype=int) if mk_col else np.zeros(len(data), dtype=int)
    return data, fs, (ch_names_hint or ch_cols), markers


def load_eeg_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load raw EEG (+ optional ground-truth preprocessed & markers) or synthetic demo."""
    raw_path = cfg.get("RAW_DATA_PATH")
    if raw_path is None:
        return generate_synthetic_eeg_dataset(duration_s=300.0, fs=float(cfg.get("FS_HZ", 256.0)))

    p = Path(raw_path)
    if p.is_dir():
        csvs = sorted(p.glob("*.csv")) + sorted(p.glob("*.txt"))
        parts_x, parts_m = [], []
        fs_val, ch_names = float(cfg.get("FS_HZ", 256.0)), cfg.get("CHANNEL_NAMES")
        for f in csvs:
            x, fs_val, ch_names, m = _read_tabular_eeg(f, fs_val, cfg.get("EVENT_COL"), ch_names)
            parts_x.append(x)
            parts_m.append(m)
        raw, markers = np.vstack(parts_x), np.concatenate(parts_m)
        desc = f"Folder ({len(csvs)} CSV/TXT files) from {p.name}"
        event_labels = {int(c): f"Code {int(c)}" for c in np.unique(markers) if c != 0}
    elif p.suffix.lower() == ".mat":
        from scipy.io import loadmat

        mat = loadmat(str(p), squeeze_me=True, struct_as_record=False)
        sessions = mat["data"] if isinstance(mat["data"], np.ndarray) else np.array([mat["data"]], dtype=object)
        s = sessions[int(cfg.get("SESSION_INDEX", 0))]
        x_full = np.asarray(s.X, dtype=float)
        raw = x_full[:, :3] if x_full.shape[1] >= 3 else x_full
        fs_val = float(getattr(s, "fs", cfg.get("FS_HZ", 250.0)))
        ch_names = cfg.get("CHANNEL_NAMES") or (["C3", "Cz", "C4"][: raw.shape[1]])
        markers = np.zeros(len(raw), dtype=int)
        for tr_s, y_code in zip(np.asarray(s.trial).ravel(), np.asarray(s.y).ravel()):
            if 0 <= int(tr_s) - 1 < len(markers):
                markers[int(tr_s) - 1] = int(y_code)
        event_labels = {1: "Left Hand MI", 2: "Right Hand MI"}
        desc = f"BNCI MAT {p.name}"
    elif p.suffix.lower() == ".npz":
        npz = np.load(p, allow_pickle=True)
        raw = np.asarray(npz["raw"], dtype=float)
        fs_val = float(npz["fs"]) if "fs" in npz else float(cfg.get("FS_HZ", 256.0))
        ch_names = list(npz["ch_names"]) if "ch_names" in npz else [f"Ch{i+1}" for i in range(raw.shape[1])]
        markers = np.asarray(npz["markers"], dtype=int) if "markers" in npz else np.zeros(len(raw), dtype=int)
        event_labels = {int(c): f"Code {int(c)}" for c in np.unique(markers) if c != 0}
        desc = f"NPZ archive {p.name}"
    elif p.suffix.lower() == ".xdf":
        import pyxdf

        streams, _ = pyxdf.load_xdf(str(p))
        eeg_s = max(streams, key=lambda st: len(st.get("time_series", [])))
        raw = np.asarray(eeg_s["time_series"], dtype=float)
        ts = np.asarray(eeg_s["time_stamps"], dtype=float)
        fs_val = float(round((len(ts) - 1) / (ts[-1] - ts[0]))) if len(ts) > 5 else float(cfg.get("FS_HZ", 256.0))
        ch_names = cfg.get("CHANNEL_NAMES") or [f"Ch{i+1}" for i in range(raw.shape[1])]
        markers, event_labels = np.zeros(len(raw), dtype=int), {}
        desc = f"XDF file {p.name}"
    else:
        raw, fs_val, ch_names, markers = _read_tabular_eeg(
            p, float(cfg.get("FS_HZ", 256.0)), cfg.get("EVENT_COL"), cfg.get("CHANNEL_NAMES")
        )
        desc = f"Tabular file {p.name}"
        event_labels = {int(c): f"Code {int(c)}" for c in np.unique(markers) if c != 0}

    if cfg.get("TRIM_FROM_SAMPLE") is not None or cfg.get("TRIM_TO_SAMPLE") is not None:
        i0, i1 = int(cfg.get("TRIM_FROM_SAMPLE") or 0), int(cfg.get("TRIM_TO_SAMPLE") or len(raw))
        raw, markers = raw[i0:i1], markers[i0:i1]

    t = np.arange(len(raw), dtype=float) / fs_val
    gt_clean, gt_note = None, "No external ground-truth file provided."
    if cfg.get("GROUND_TRUTH_PREPROCESSED_PATH") is not None:
        gp = Path(cfg["GROUND_TRUTH_PREPROCESSED_PATH"])
        gt_arr, _, gt_cols, _ = _read_tabular_eeg(gp, fs_val)
        if all(c in gt_cols for c in ch_names):
            gt_arr = gt_arr[:, [gt_cols.index(c) for c in ch_names]]
        n_c = min(len(gt_arr), len(raw))
        gt_clean, raw, markers, t = gt_arr[:n_c], raw[:n_c], markers[:n_c], t[:n_c]
        gt_note = f"Loaded external ground truth from {gp.name}"

    return {
        "raw": raw, "fs": float(fs_val), "t": t, "ch_names": list(ch_names),
        "markers": markers, "event_labels": event_labels,
        "ground_truth": gt_clean, "ground_truth_note": gt_note, "source_description": desc,
    }


dataset = load_eeg_dataset(DATASET_CONFIG)
raw_eeg = dataset["raw"]          # (n_samples, n_channels)
fs = dataset["fs"]                # sampling rate in Hz
time_s = dataset["t"]             # timestamps in seconds
ch_names = dataset["ch_names"]    # electrode names
markers = dataset["markers"]      # 0 = no event, >0 = stimulus marker
gt_eeg = dataset["ground_truth"]  # optional reference preprocessed array

focus_ch = ch_names.index(DATASET_CONFIG["TARGET_CH_NAME"]) if DATASET_CONFIG["TARGET_CH_NAME"] in ch_names else 0
erp_ch = ch_names.index(DATASET_CONFIG["ERP_CH_NAME"]) if DATASET_CONFIG["ERP_CH_NAME"] in ch_names else 0

print(f"\n[Part 1] Source      : {dataset['source_description']}")
print(f"[Part 1] Shape       : {raw_eeg.shape} (samples x channels)")
print(f"[Part 1] Sample Rate : {fs:.1f} Hz | Duration: {time_s[-1]:.1f} s ({time_s[-1]/60:.2f} min)")
print(f"[Part 1] Channels    : {ch_names}")
u_codes, u_counts = np.unique(markers[markers != 0], return_counts=True)
print(f"[Part 1] Events      : {dict(zip(u_codes.tolist(), u_counts.tolist()))}")

# -----------------------------------------------------------------------------
# STUDENT TODO 1 — Inspect & Visualize a 15-Second Raw EEG Window
# -----------------------------------------------------------------------------
# Goal:
#   1. Convert a time window [15.0, 30.0] seconds into sample indices [s0:s1].
#   2. Loop over each channel in `raw_eeg[s0:s1, ch]` and plot it vs `time_s[s0:s1]`.
#   3. Overlay vertical dashed lines (`ax.axvline(...)`) wherever `markers[s0:s1] != 0`.
# Questions to answer:
#   - Which channel has the largest DC offset / baseline drift?
#   - Can you spot a ~200 uV eye blink around t = 22.4 s on frontal channels (AF7/AF8)?
# HINT: s0, s1 = int(15.0 * fs), int(30.0 * fs)
# -----------------------------------------------------------------------------
s0, s1 = int(15.0 * fs), min(len(raw_eeg), int(30.0 * fs))
fig1, axes1 = plt.subplots(raw_eeg.shape[1], 1, figsize=(11, 2.0 * raw_eeg.shape[1]), sharex=True)
if raw_eeg.shape[1] == 1:
    axes1 = [axes1]
for idx, ax in enumerate(axes1):
    # TODO: Plot `raw_eeg[s0:s1, idx]` vs `time_s[s0:s1]` and mark non-zero `markers[s0:s1]`!
    pass
    ax.set_ylabel(f"{ch_names[idx]} (uV)")
    ax.grid(alpha=0.25)
axes1[0].set_title("Part 1 — Raw EEG Inspection (Complete TODO 1 to plot traces)")
axes1[-1].set_xlabel("Time (s)")
finish_figure(fig1, "part1_raw_inspection.png")


# %%
# =============================================================================
# PART 2 — Power Spectrum & Artifact Identification (Time & Frequency Domains)
# =============================================================================
sig_raw = raw_eeg[:, focus_ch]

# -----------------------------------------------------------------------------
# STUDENT TODO 2 — Compute Full-Recording FFT and Welch PSD
# -----------------------------------------------------------------------------
# Goal: Convert the 1D electrode signal `sig_raw` into a Power Spectral Density:
#   1. Raw FFT: subtract mean, call `np.fft.rfft(...)` and `np.fft.rfftfreq(len(sig_raw), d=1.0/fs)`,
#      compute power `(np.abs(fft_vals)**2) / (fs * len(sig_raw))`.
#   2. Welch PSD: call `signal.welch(sig_raw, fs=fs, window="hann", nperseg=int(4*fs), noverlap=int(2*fs))`.
#   3. Convert both to dB (`10 * np.log10(power + 1e-12)`) and plot from 0 to 85 Hz.
#
# ARTIFACT SCAVENGER HUNT CHECKLIST (Time vs Frequency Domain!):
#   [ ] DC / Sweat Drift (< 0.5 Hz)  -> huge power at left edge of PSD + slow wave in time
#   [ ] 50 Hz Mains Hum (or 60 Hz US)-> razor-sharp spike at 50 Hz in PSD (frequency domain!)
#   [ ] Eye Blinks (EOG)             -> big slow 150-200 uV pulse in TIME around t=22.4 s
#                                       (sparse transients barely stand out in long-avg PSD!)
#   [ ] Jaw Clench (EMG, 28-65 Hz)   -> thick fuzzy bursts in TIME around t=91-94 s AND
#                                       broad raised shelf across 25-65 Hz in PSD
#   [ ] Neural 1/f + Alpha Rhythm    -> smooth downward 1/f slope + ~10 Hz bump
# -----------------------------------------------------------------------------
fft_freqs, fft_pow = None, None   # TODO: Replace with np.fft.rfftfreq / rfft power
psd_freqs, psd_welch = None, None  # TODO: Replace with signal.welch(sig_raw, fs=fs, ...)

if todo_ready(psd_welch, "Part 2 (FFT & Welch PSD)"):
    fig2, ax2 = plt.subplots(figsize=(10, 4.3))
    ax2.plot(psd_freqs[psd_freqs <= 85], 10 * np.log10(psd_welch[psd_freqs <= 85] + 1e-12), lw=1.8, color="#1d4ed8")
    ax2.axvline(50.0, color="#dc2626", ls="--", label="50 Hz Mains")
    ax2.set_title(f"Part 2 — Welch Power Spectrum ({ch_names[focus_ch]})")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("PSD (dB)")
    ax2.legend()
    ax2.grid(alpha=0.25)
    finish_figure(fig2, "part2_psd.png")


# %%
# =============================================================================
# PART 3 — Filtering, Cutting Artifacts & Spectral Consequences
# =============================================================================
# Why zero-phase filtering (`sosfiltfilt` / `filtfilt`) offline?
#   Forward + backward pass cancels phase shift (0 ms delay!), whereas causal
#   real-time studio filters (`sosfilt`) delay waves slightly because they cannot look ahead!

# -----------------------------------------------------------------------------
# STUDENT TODO 3A — Design & Apply Offline Filters (Notch + Bandpass)
# -----------------------------------------------------------------------------
# Fill in:
#   1. 50 Hz Notch: `b_n, a_n = signal.iirnotch(50.0, Q=30.0, fs=fs)` then `signal.filtfilt(b_n, a_n, raw_eeg, axis=0)`.
#   2. Bandpass 1-40 Hz: `sos = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=fs, output="sos")`,
#      then `eeg_filtered = signal.sosfiltfilt(sos, eeg_notched, axis=0)`.
# -----------------------------------------------------------------------------
eeg_notched = None   # TODO: Apply 50 Hz notch with signal.iirnotch + signal.filtfilt
eeg_filtered = None  # TODO: Apply 1-40 Hz 4th-order Butterworth bandpass with signal.sosfiltfilt

# -----------------------------------------------------------------------------
# STUDENT TODO 3B — Detect & Cut Artifact Segments (`clean_mask`)
# -----------------------------------------------------------------------------
# Fill in a boolean array `clean_mask` (shape: (len(raw_eeg),), True = clean sample):
#   - Slide a 0.5 s window across `eeg_filtered` (plus high-freq EMG band 28-65 Hz on `eeg_notched`).
#   - Mark windows where peak-to-peak > 135 uV OR EMG RMS > 12 uV (padded by +/- 0.5 s) as False.
#   - Extract `clean_segments = [(start_idx, end_idx), ...]` for contiguous clean runs >= 2.0 s.
# HINT: See `np.ptp(seg, axis=0)` for peak-to-peak amplitude!
# -----------------------------------------------------------------------------
clean_mask = None       # TODO: Boolean array of clean samples
clean_segments = None   # TODO: List of (start, end) tuples for contiguous clean segments

# -----------------------------------------------------------------------------
# PEDAGOGICAL DEMO 3C — What Cutting Artifacts Does to the Spectrum
# -----------------------------------------------------------------------------
# Why does cutting out bad epochs change spectral analysis?
#   1. Shorter Segment Length T_i -> coarser frequency resolution (delta_f >= 1 / T_i)
#      and inability to estimate ultra-low frequencies (< 2 / T_i) reliably.
#   2. Naive Splicing Mistake: Concatenating clean chunks end-to-end creates sharp step
#      discontinuities at every cut boundary, injecting artificial broadband energy!
#   -> Always compute Hann-windowed Welch PSD INSIDE each clean segment separately and average!
if todo_ready(eeg_filtered, "Part 3A (Filtering)") and todo_ready(clean_segments, "Part 3B (Artifact Masking)"):
    sig_filt_focus = eeg_filtered[:, focus_ch]
    clean_chunks = [sig_filt_focus[a:b] for a, b in clean_segments]
    raw_chunks = [raw_eeg[a:b, focus_ch] for a, b in clean_segments]
    spliced_raw = np.concatenate(raw_chunks)
    f_sp, psd_sp = signal.welch(spliced_raw, fs=fs, nperseg=min(int(4 * fs), len(spliced_raw)))
    nper_seg = min(int(4 * fs), *(len(c) for c in clean_chunks))
    psd_seg_w = np.zeros(nper_seg // 2 + 1)
    w_tot = 0.0
    for c_filt in clean_chunks:
        if len(c_filt) >= nper_seg:
            f_sg, p_sg = signal.welch(c_filt, fs=fs, window="hann", nperseg=nper_seg, noverlap=nper_seg // 2)
            psd_seg_w += len(c_filt) * p_sg
            w_tot += len(c_filt)
    psd_segwise = psd_seg_w / max(w_tot, 1.0)
    print(f"[Part 3C] {len(clean_segments)} clean segments kept; shortest={(min(b-a for a,b in clean_segments)/fs):.1f}s")
else:
    psd_segwise = None
    f_sg = None


# %%
# =============================================================================
# PART 4 — Before/After Comparison & Ground-Truth Preprocessed Validation
# =============================================================================
# -----------------------------------------------------------------------------
# STUDENT TODO 4 — Visually Compare Raw vs Your Clean EEG vs Ground Truth
# -----------------------------------------------------------------------------
# Goal:
#   1. Plot a 12-second time-domain overlay of `raw_eeg` (centered), `eeg_filtered`,
#      and `gt_eeg` (when not None).
#   2. Plot a PSD overlay comparing Raw PSD, Student Clean PSD, and Ground-Truth PSD.
#   3. Compute Pearson correlation `np.corrcoef(...)` and RMS error between your
#      filtered signal and `gt_eeg` on clean samples, then reflect:
#      - Did you use different filter order, cutoff, or notch width than Ground Truth?
# -----------------------------------------------------------------------------
if todo_ready(eeg_filtered, "Part 3A") and todo_ready(psd_segwise, "Part 3C"):
    # TODO: Plot time-domain & PSD before/after/ground-truth comparisons here!
    pass


# %%
# =============================================================================
# PART 5 — Event-Related Potential (ERP) Analysis with Shaded 95% CIs
# =============================================================================
# IMPORTANT NOTE ON UNITS (Microvolts uV vs Z-Score):
#   In ERP analysis, we perform **baseline subtraction** (subtracting the mean of the
#   pre-stimulus window [-200 ms, 0 ms] from every timepoint in each trial) and KEEP
#   amplitudes in physical **microvolts (uV)** rather than z-scoring! Why?
#   -> Dividing by pre-stimulus SD distorts noisy trials and erases physical voltage
#      comparability (e.g. N170 ~ -8 uV vs P300 ~ +10 uV).

# -----------------------------------------------------------------------------
# STUDENT TODO 5 — Epoch, Baseline-Correct, Average & Plot 95% Confidence Intervals
# -----------------------------------------------------------------------------
# Goal:
#   1. Slice `[-0.20, +0.80] s` epochs around non-zero `markers` on `eeg_filtered[:, erp_ch]`.
#   2. Drop any epoch where `not np.all(clean_mask[a:b])`.
#   3. Subtract pre-stimulus baseline mean (`t < 0`) per trial (in uV!).
#   4. Across N clean trials for each condition (e.g. Standard vs Target):
#        mean_erp = np.mean(epochs, axis=0)
#        sem      = np.std(epochs, axis=0, ddof=1) / np.sqrt(N)
#        ci95     = stats.t.ppf(0.975, df=N - 1) * sem
#   5. Plot `mean_erp` with `plt.fill_between(t_ms, mean_erp - ci95, mean_erp + ci95, alpha=0.22)`.
# -----------------------------------------------------------------------------
erp_results = None  # TODO: Implement epoching, baseline subtraction, and 95% CI plotting!
todo_ready(erp_results, "Part 5 (ERP with 95% CIs)")


# %%
# =============================================================================
# PART 6 — Time-Frequency Analysis (Rolling Window / STFT Spectrogram)
# =============================================================================
# How to read a time-frequency heatmap:
#   - X-axis = Time (s), Y-axis = Frequency (Hz), Color = Power (dB or dB vs baseline).
#   - Horizontal stripes = sustained rhythms (e.g. Alpha 10 Hz band during eyes-closed).
#   - Vertical columns = brief broadband events (blinks/EMG/transient clicks).
#   - Window trade-off: longer STFT window -> finer frequency detail (smaller delta_f)
#     but blurrier timing (larger delta_t)!

# -----------------------------------------------------------------------------
# STUDENT TODO 6 — Compute Rolling Spectrogram & Plot Power Heatmap
# -----------------------------------------------------------------------------
# Goal:
#   1. Call `f_tf, t_tf, sxx = signal.spectrogram(eeg_filtered[:, erp_ch], fs=fs, window="hann", nperseg=int(2*fs), noverlap=int(1.8*fs))`.
#   2. Convert `sxx` to dB (`10 * np.log10(sxx + 1e-12)`) and normalize each frequency bin
#      by its session median so 1/f slope does not hide Alpha/Beta changes.
#   3. Plot with `plt.pcolormesh(t_tf, f_tf, pow_rel_db, shading="gouraud", cmap="RdBu_r")` + colorbar!
# -----------------------------------------------------------------------------
sxx = None  # TODO: Compute signal.spectrogram(...) and plot 2D heatmap!
todo_ready(sxx, "Part 6 (STFT Spectrogram)")


# %%
# =============================================================================
# PART 7 (Optional / Stretch) — Band Power Evolution & Frequency Ratios
# =============================================================================
# -----------------------------------------------------------------------------
# STUDENT TODO 7 — Track Canonical Bands & Ratios (Alpha/Beta, Theta/Beta, Engagement)
# -----------------------------------------------------------------------------
# Goal: Sum spectrogram power `sxx` within Delta (1-4), Theta (4-8), Alpha (8-13),
#   Beta (13-30), and Gamma (30-42 Hz) over time, divide by total power for Relative %,
#   and plot `Alpha / Beta`, `Theta / Beta`, and `Beta / (Alpha + Theta)` over `t_tf`!
# -----------------------------------------------------------------------------
band_ratios = None  # TODO: Compute & plot time-varying band power ratios when sxx is ready!
todo_ready(band_ratios, "Part 7 (Band Power Ratios)")


# %%
# =============================================================================
# PART 8 — Common EEG Caveats, Volume Conduction & 2D Scalp Topography Demo
# =============================================================================
# Important EEG caveats to keep in mind before interpreting results:
#   1. Filter Ringing & Edge Distortion: Sharp cutoffs on step edges cause oscillatory ripples.
#   2. Reference Dependence: Earlobe vs Cz vs Average Reference alters spatial amplitudes.
#   3. VOLUME CONDUCTION: Skull and scalp tissue spread current from one brain region
#      across many scalp sensors — seeing 10 Hz power at multiple electrodes does NOT prove
#      separate local brain generators under every electrode!
#
# Below is a working pure-SciPy `plot_eeg_topomap(...)` demo showing how a 19-channel
# 10-20 occipital Alpha generator blurs smoothly across neighboring electrodes via volume conduction.


def plot_eeg_topomap(
    values: np.ndarray,
    sensor_names: list[str],
    ax: plt.Axes,
    title: str = "2D Scalp Topomap",
    cmap: str = "YlOrRd",
) -> None:
    """Schematic 2D head topography using thin-plate-spline interpolation (pure SciPy)."""
    pts = np.array([STANDARD_1020_COORDS[n] for n in sensor_names if n in STANDARD_1020_COORDS], dtype=float)
    vals = np.array([v for n, v in zip(sensor_names, values) if n in STANDARD_1020_COORDS], dtype=float)
    valid_names = [n for n in sensor_names if n in STANDARD_1020_COORDS]
    if len(pts) < 3:
        ax.text(0.5, 0.5, f"Need >=3 known 10-20 coords ({valid_names})", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    grid_n = 120
    gx = np.linspace(-1.02, 1.02, grid_n)
    gxx, gyy = np.meshgrid(gx, gx)
    gz = RBFInterpolator(pts, vals, kernel="thin_plate_spline", smoothing=0.02)(
        np.column_stack([gxx.ravel(), gyy.ravel()])
    ).reshape(grid_n, grid_n)
    gz_masked = np.where((gxx**2 + gyy**2) <= 1.0, gz, np.nan)

    vmax = float(np.nanmax(np.abs(gz_masked))) or 1.0
    im = ax.imshow(gz_masked, extent=(-1.02, 1.02, -1.02, 1.02), origin="lower", cmap=cmap, vmin=0.0, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, ec="#111827", lw=2.0))
    ax.add_patch(Polygon([[-0.12, 0.99], [0.0, 1.13], [0.12, 0.99]], closed=True, fill=False, ec="#111827", lw=2.0))
    ax.add_patch(Ellipse((-1.03, 0.0), 0.10, 0.34, fill=False, ec="#111827", lw=1.6))
    ax.add_patch(Ellipse((1.03, 0.0), 0.10, 0.34, fill=False, ec="#111827", lw=1.6))
    ax.scatter(pts[:, 0], pts[:, 1], c="#111827", s=34, zorder=5)
    for (px, py), lbl in zip(pts, valid_names):
        ax.text(px, py + 0.06, lbl, fontsize=7.5, ha="center", va="bottom", fontweight="bold", zorder=6)
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.15, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


demo_1020 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
demo_alpha = np.array([2.0 + 18.0 * np.exp(-np.sum((np.array(STANDARD_1020_COORDS[n]) - np.array([0.35, -0.78])) ** 2) / 0.28) for n in demo_1020])
fig8, ax8 = plt.subplots(figsize=(5.6, 5.0))
plot_eeg_topomap(demo_alpha, demo_1020, ax8, title="Part 8 — Volume Conduction Demo (19-Ch 10-20 Alpha Map)")
finish_figure(fig8, "part8_volume_conduction_topomap_demo.png")


# %%
# =============================================================================
# PART 9 (Bonus / Outlook) — Source Localization, Generative Forward Models & AI
# =============================================================================
# Once you understand Parts 1-8 from first principles, real high-density studies (32-128+ ch)
# often go one step further to ask: *Which cortical regions generated the scalp pattern?*
#
#   * FORWARD MODEL (`Scalp = Leadfield @ Sources + noise`): Well-posed physics computed
#     from a 3-layer Boundary Element Model (BEM: brain, skull, scalp geometry).
#   * INVERSE PROBLEM (`Sources = ? from Scalp`): Underdetermined (thousands of brain sources,
#     dozens of sensors — impossible with just 2-4 workshop electrodes!). Solved via priors
#     (dSPM / sLORETA) or neural networks trained on simulated forward data.
#   * WHERE TO FIND PRETRAINED FORWARD & AI MODELS ONLINE:
#       - MNE-Python (`pip install mne`): built-in `fsaverage` BEM forward model + inverse solvers.
#       - `esinet` / `ConvDip` (GitHub / PyPI): neural inverse solvers trained via generative forward models.
#       - EEG Foundation Models (`LaBraM`, `BIOT`): large pretrained transformer encoders for decoding.
print("[Part 9] Template check complete! Fill in TODOs 1 through 7 step by step.")
