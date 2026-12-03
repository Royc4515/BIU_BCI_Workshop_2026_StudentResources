"""Extract per-window, per-channel band powers for the tug-of-war CI formula. Usage: python ci_formula_extract.py <raw_dir> <out.pkl>"""
import sys, glob, os
import numpy as np, pandas as pd
from scipy import signal
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["UNIVERSE_RAW_DIR"] = sys.argv[1]
import build_focus_reference_levels_universe as U
FS = 256.0; W = 512; STEP = 128   # 2 s windows, 0.5 s step
CONDS = ["relaxation_video", "n_back_easy", "n_back_hard", "stroop_easy", "stroop_hard", "arithmetix_hard", "sudoku_hard"]
sos_bp = signal.butter(4, [1, 45], "bandpass", fs=FS, output="sos")
sos_n = signal.butter(4, [48, 52], "bandstop", fs=FS, output="sos")
sos_hp = signal.butter(2, 0.5, "highpass", fs=FS, output="sos")
def bandp(f, p, lo, hi):
    m = (f >= lo) & (f < hi); return np.trapezoid(p[..., m], f[m], axis=-1)
rows = []
pids = sorted({os.path.basename(p).split("__")[1] for p in glob.glob(sys.argv[1] + "/*AF7_RAW.pickle")})
for pid in pids:
    for lab in ("Lab1", "Lab2"):
        for cond in CONDS:
            a7 = U.load_signal(pid, lab, cond, "AF7_RAW"); a8 = U.load_signal(pid, lab, cond, "AF8_RAW")
            if a7 is None or a8 is None: continue
            n = min(len(a7), len(a8)); x = np.vstack([a7[:n], a8[:n]]); x = np.nan_to_num(x - np.nanmean(x, axis=1, keepdims=True))
            xf = signal.sosfilt(sos_n, signal.sosfilt(sos_bp, x, axis=1), axis=1)    # causal, as in a live system
            xh = signal.sosfilt(sos_hp, x, axis=1)
            starts = np.arange(int(3 * FS), x.shape[1] - W, STEP)
            seg = np.stack([xf[:, s:s + W] for s in starts], axis=1)        # (2, n, W)
            segh = np.stack([xh[:, s:s + W] for s in starts], axis=1)
            f, p = signal.welch(seg, fs=FS, nperseg=W // 2, axis=-1)
            fh, ph = signal.welch(segh, fs=FS, nperseg=W // 2, axis=-1)
            d = {"participant": pid, "lab": lab, "condition": cond, "t": starts / FS,
                 "ptp": np.ptp(seg, axis=-1).max(axis=0)}
            for ch, nm in ((0, "AF7"), (1, "AF8")):
                for b, lo, hi in (("th", 4, 8), ("al", 8, 13), ("b25", 13, 25), ("b20", 13, 20), ("emg", 30, 45)):
                    d[f"{b}_{nm}"] = np.log10(bandp(f, p[ch], lo, hi) + 1e-12)
                d[f"hf_{nm}"] = np.log10(bandp(fh, ph[ch], 70, 110) / 40 + 1e-12)
            # spec v1: PSD averaged across channels, then bands
            pm = p.mean(axis=0)
            for b, lo, hi in (("th", 4, 8), ("al", 8, 13), ("b25", 13, 25)):
                d[f"{b}_mean"] = np.log10(bandp(f, pm, lo, hi) + 1e-12)
            rows.append(pd.DataFrame(d))
    print(pid, flush=True)
pd.concat(rows, ignore_index=True).to_pickle(sys.argv[2])
