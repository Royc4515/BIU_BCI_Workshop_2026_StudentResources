"""
Focus / cognitive-load reference levels for Muse AF7/AF8 from the UNIVERSE dataset.
===================================================================================

Data (CC-BY-4.0, downloaded on demand, NOT stored in this repo):
    Anders C, Moontaha S, Real S, Arnrich B (2024). Unobtrusive measurement of cognitive load and
    physiological signals in uncontrolled environments. Scientific Data 11, 1000.
    https://doi.org/10.1038/s41597-024-03738-7  |  Zenodo: https://doi.org/10.5281/zenodo.10371068

    24 participants, Muse S headband (TP9/AF7/AF8/TP10, 256 Hz), two lab sessions each.
    Per session: relaxation video (always first) -> eyes-closed -> 8 x 10-min tasks in RANDOM order:
    mental arithmetic, N-back (1 vs 2), Stroop (5.5 s vs 1.5 s deadline), Sudoku; each easy & hard.
    NASA-TLX after every task.

What this script does:
    1. Reads ONLY the AF7 / AF8 / ACC_MAG task files out of the two 10 GB Zenodo zips using HTTP
       range requests (~800 MB total), caching them in ./raw/ (git-ignored).
       The files are pandas pickles: they are opened with an allow-list unpickler (no code execution).
    2. AF7 -> Ch1, AF8 -> Ch2 through the Neurofeedback Studio DSP (Scripts/neurofeedback/dsp_eeg.py),
       2 s windows, 2 s hop.
    3. Artifact gates: peak-to-peak > 150 uV, Studio EMG ratio, 70-110 Hz muscle power (un-band-passed),
       head motion (Muse accelerometer).
    4. Statistics at the PARTICIPANT level (median per condition, sessions averaged):
         - hard vs easy for each task (the cleanest contrast: same task, randomized order)
         - each task vs the participant's own relaxation-video baseline (z-scores = Studio calibration units)
         - eyes-closed vs relaxation video (alpha sanity check of the data + pipeline)
         - NASA-TLX manipulation check, and an EMG confound check for every contrast.
    5. Writes universe_focus_reference_levels.json / _participant_levels.csv / .png

Run:
    python Prerecorded_Data/04_UNIVERSE_Muse_S_Cognitive_Load/build_focus_reference_levels_universe.py
"""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import re
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "Scripts"))

from neurofeedback.dsp_eeg import CausalEEGPreprocessor, RollingSpectralAnalyzer  # noqa: E402
from neurofeedback.models import NeuroPipelineConfig, default_eeg_filters  # noqa: E402

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
ZIP_URLS = {
    "a": "https://zenodo.org/records/10371068/files/UNIVERSE_UN_101_to_UN_112.zip?download=1",
    "b": "https://zenodo.org/records/10371068/files/UNIVERSE_UN_113_to_UN_124.zip?download=1",
}
RAW_DIR = Path(os.environ.get("UNIVERSE_RAW_DIR", HERE / "raw"))

TASKS = ("arithmetix", "n_back", "stroop", "sudoku")
CONDITIONS = ("relaxation_video", "eye_closing") + tuple(f"{t}_{d}" for t in TASKS for d in ("easy", "hard"))
NASA_NAME = {"relaxation_video": "video_baseline"}

FS = 256.0
WIN_S = 2.0
HOP_S = 2.0
ARTIFACT_PTP_UV = 150.0
ARTIFACT_EMG_RATIO = 0.45
HF_EMG_BAND_HZ = (70.0, 110.0)
HF_EMG_REST_PERCENTILE = 95.0     # threshold = p95 of pooled relaxation + eyes-closed windows
ACC_REST_PERCENTILE = 99.0        # head-motion threshold on ACC_MAG std per window
MIN_CLEAN_FRAC = 0.30             # recordings with less clean data are dropped (bad contact)

FEATURES = (
    "delta_rel", "theta_rel", "alpha_rel", "beta_rel", "gamma_rel",
    "alpha_beta_ratio", "theta_beta_ratio", "engagement_idx", "alpha_asymmetry",
    "log_alpha_abs", "log_beta_abs", "log_theta_abs",
)
KEY = ("engagement_idx", "theta_beta_ratio", "alpha_beta_ratio", "beta_rel", "alpha_rel", "theta_rel",
       "log_theta_abs", "log_alpha_abs", "log_beta_abs")


# -----------------------------------------------------------------------------
# Remote zip access (HTTP range requests) + safe unpickling
# -----------------------------------------------------------------------------
class _HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:  # type: ignore[override]
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(url), buffer_size=1 << 20))


_WANTED = re.compile(r"UNIVERSE/UN_\d+/Lab[12]/(Labeled/([^/]+)/muse_(AF7_RAW|AF8_RAW|ACC_MAG)\.pickle|Task_Labels\.csv)$")


def download_raw() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key, url in ZIP_URLS.items():
        listing = RAW_DIR / f"_listing_{key}.txt"
        if listing.exists():
            names = listing.read_text().split()
        else:
            print(f"  reading zip directory {key} (range requests) ...")
            names = [i.filename for i in _open_remote_zip(url).infolist()]
            listing.write_text("\n".join(names))
        for n in names:
            m = _WANTED.match(n)
            if m and (m.group(2) is None or m.group(2) in CONDITIONS):
                if not (RAW_DIR / n.replace("/", "__")).exists():
                    jobs.append((key, n))
    if not jobs:
        return
    print(f"  downloading {len(jobs)} files (~0.8 GB transfer, ~4.5 GB on disk) ...")
    local = threading.local()

    def fetch(job):
        key, name = job
        if not hasattr(local, "zips"):
            local.zips = {}
        for attempt in range(4):
            try:
                if key not in local.zips:
                    local.zips[key] = _open_remote_zip(ZIP_URLS[key])
                data = local.zips[key].read(name)
                break
            except Exception as exc:  # network hiccup: reopen and retry
                local.zips.pop(key, None)
                if attempt == 3:
                    print(f"  FAILED {name}: {exc}")
                    return
        dst = RAW_DIR / name.replace("/", "__")
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dst)

    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(fetch, jobs)):
            if i % 200 == 0:
                print(f"    {i}/{len(jobs)}")


def _np_frombuffer():
    try:
        from numpy._core.numeric import _frombuffer
    except ImportError:  # numpy < 2
        from numpy.core.numeric import _frombuffer
    return _frombuffer


_ALLOWED_GLOBALS = {
    ("numpy.core.numeric", "_frombuffer"): _np_frombuffer,
    ("numpy._core.numeric", "_frombuffer"): _np_frombuffer,
    ("numpy", "dtype"): lambda: np.dtype,
    ("pandas.core.series", "Series"): lambda: pd.Series,
    ("pandas.core.internals.managers", "SingleBlockManager"):
        lambda: __import__("pandas.core.internals.managers", fromlist=["x"]).SingleBlockManager,
    ("pandas.core.indexes.base", "_new_Index"):
        lambda: __import__("pandas.core.indexes.base", fromlist=["x"])._new_Index,
    ("pandas.core.indexes.base", "Index"): lambda: pd.Index,
    ("pandas.core.indexes.numeric", "Int64Index"): lambda: pd.Index,
    ("pandas.core.indexes.numeric", "Float64Index"): lambda: pd.Index,
    ("pandas.core.indexes.range", "RangeIndex"): lambda: pd.RangeIndex,
    ("builtins", "slice"): lambda: slice,
}


class _SafeUnpickler(pickle.Unpickler):
    """Only reconstructs pandas Series / numpy arrays; refuses any other global (no code execution)."""

    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return _ALLOWED_GLOBALS[(module, name)]()


def load_signal(pid: str, lab: str, cond: str, sensor: str) -> np.ndarray | None:
    path = RAW_DIR / f"UNIVERSE__{pid}__{lab}__Labeled__{cond}__muse_{sensor}.pickle"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        series = _SafeUnpickler(fh).load()
    return np.asarray(series, dtype=float)


def load_nasa(pid: str, lab: str) -> dict[str, float]:
    path = RAW_DIR / f"UNIVERSE__{pid}__{lab}__Task_Labels.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                out[row["Task"]] = float(row["Weighted Nasa Score"])
            except (KeyError, ValueError):
                pass
    return out


# -----------------------------------------------------------------------------
# Feature extraction (Neurofeedback Studio DSP)
# -----------------------------------------------------------------------------
def _cfg(raw_mode: bool) -> NeuroPipelineConfig:
    cfg = NeuroPipelineConfig()
    cfg.input_already_preprocessed = not raw_mode
    cfg.remove_dc_offset = True
    cfg.notch_50hz = True                      # Germany, 50 Hz mains
    cfg.eeg_filters = default_eeg_filters(1.0, 45.0, include_notch=False)
    cfg.channel_combine_mode = "mean"
    cfg.psd_window_s = WIN_S
    return cfg


def extract_windows(af7: np.ndarray, af8: np.ndarray, acc: np.ndarray | None) -> pd.DataFrame:
    n = min(len(af7), len(af8))
    af7, af8 = af7[:n], af8[:n]
    for arr in (af7, af8):  # rare NaNs (BT drop-outs) -> hold last value; such windows fail the gates
        if np.isnan(arr).any():
            arr[:] = pd.Series(arr).ffill().bfill().fillna(0.0).to_numpy()
    x1 = CausalEEGPreprocessor(FS, _cfg(True)).process_chunk(af7)
    x2 = CausalEEGPreprocessor(FS, _cfg(True)).process_chunk(af8)
    h1 = CausalEEGPreprocessor(FS, _cfg(False)).process_chunk(af7)   # DC removal only (for EMG band)
    h2 = CausalEEGPreprocessor(FS, _cfg(False)).process_chunk(af8)

    win, hop = int(WIN_S * FS), int(HOP_S * FS)
    rows = []
    for start in range(int(3 * FS), n - win + 1, hop):        # skip 3 s of filter settling
        s1, s2 = x1[start:start + win], x2[start:start + win]
        spec = RollingSpectralAnalyzer(FS, psd_window_s=WIN_S)
        spec.append_chunk(s1, s2)
        res = spec.compute(has_ch1=True, has_ch2=True, combine_mode="mean",
                           artifact_ptp_uv=1e9, artifact_emg_ratio=ARTIFACT_EMG_RATIO)
        if not res["ready"]:
            continue
        f_hf, p_hf = sp_signal.welch(np.vstack([h1[start:start + win], h2[start:start + win]]),
                                     fs=FS, window="hann", nperseg=win)
        m_hf = (f_hf >= HF_EMG_BAND_HZ[0]) & (f_hf <= HF_EMG_BAND_HZ[1])
        ba = res["band_abs"]
        row = {
            "t_s": start / FS,
            "ptp_uv": float(max(np.ptp(s1), np.ptp(s2))),
            "emg_ratio": float(res["emg_ratio"]),
            "studio_emg_flag": bool(res["artifact"]),
            "hf_emg_log": float(np.max(np.log10(np.mean(p_hf[:, m_hf], axis=1) + 1e-12))),
            "acc_std": float(np.std(acc[start:start + win])) if acc is not None and len(acc) >= start + win else np.nan,
            "alpha_beta_ratio": float(res["alpha_beta_ratio"]),
            "theta_beta_ratio": float(res["theta_beta_ratio"]),
            "engagement_idx": float(res["engagement_idx"]),
            "alpha_asymmetry": float(res["alpha_asymmetry"]),
            "log_alpha_abs": float(np.log10(max(ba["alpha"], 1e-9))),
            "log_beta_abs": float(np.log10(max(ba["beta"], 1e-9))),
            "log_theta_abs": float(np.log10(max(ba["theta"], 1e-9))),
        }
        for band, val in res["band_rel"].items():
            row[f"{band}_rel"] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)


def build_window_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    pids = sorted({p.name.split("__")[1] for p in RAW_DIR.glob("UNIVERSE__UN_*__Lab*__Labeled__*AF7_RAW.pickle")})
    frames, nasa_rows = [], []
    for pid in pids:
        for lab in ("Lab1", "Lab2"):
            nasa = load_nasa(pid, lab)
            for cond in CONDITIONS:
                af7 = load_signal(pid, lab, cond, "AF7_RAW")
                af8 = load_signal(pid, lab, cond, "AF8_RAW")
                if af7 is None or af8 is None or len(af7) < 30 * FS:
                    continue
                acc = load_signal(pid, lab, cond, "ACC_MAG")
                w = extract_windows(af7, af8, acc)
                if w.empty:
                    continue
                w.insert(0, "condition", cond)
                w.insert(0, "lab", lab)
                w.insert(0, "participant", pid)
                frames.append(w)
                nasa_key = NASA_NAME.get(cond, cond)
                if nasa_key in nasa:
                    nasa_rows.append({"participant": pid, "lab": lab, "condition": cond, "nasa_tlx": nasa[nasa_key]})
        print(f"   {pid}: done")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(nasa_rows)


# -----------------------------------------------------------------------------
# Gating + statistics
# -----------------------------------------------------------------------------
def apply_gates(df: pd.DataFrame) -> dict:
    rest = df[df["condition"].isin(["relaxation_video", "eye_closing"]) & (df["ptp_uv"] <= ARTIFACT_PTP_UV)]
    hf_thr = float(np.percentile(rest["hf_emg_log"], HF_EMG_REST_PERCENTILE))
    acc_vals = rest["acc_std"].dropna()
    acc_thr = float(np.percentile(acc_vals, ACC_REST_PERCENTILE)) if len(acc_vals) else np.inf
    reason = np.full(len(df), "", dtype=object)
    reason[(df["acc_std"] > acc_thr).to_numpy()] = "motion"
    reason[(df["studio_emg_flag"]).to_numpy() & (reason == "")] = "studio_emg"
    reason[(df["hf_emg_log"] > hf_thr).to_numpy() & (reason == "")] = "emg_70_110Hz"
    reason[(df["ptp_uv"] > ARTIFACT_PTP_UV).to_numpy()] = "ptp"
    df["reject"] = reason

    # drop whole recordings with too little clean data (bad electrode contact)
    frac = df.groupby(["participant", "lab", "condition"])["reject"].apply(lambda r: float((r == "").mean()))
    bad = frac[frac < MIN_CLEAN_FRAC].index
    bad_set = set(bad)
    key = list(zip(df["participant"], df["lab"], df["condition"]))
    df["recording_dropped"] = [k in bad_set for k in key]
    return {"hf_emg_log_threshold": hf_thr, "acc_std_threshold": acc_thr,
            "recordings_total": int(len(frac)), "recordings_dropped": int(len(bad))}


def participant_levels(df: pd.DataFrame) -> pd.DataFrame:
    clean = df[(df["reject"] == "") & (~df["recording_dropped"])]
    rec = clean.groupby(["participant", "lab", "condition"])[list(FEATURES) + ["hf_emg_log"]].median()
    rec["n_clean"] = clean.groupby(["participant", "lab", "condition"]).size()
    return rec.groupby(["participant", "condition"]).mean().reset_index()   # average Lab1/Lab2


def paired_contrast(lv: pd.DataFrame, cond_a: str, cond_b: str, feats) -> dict:
    """A minus B, participant-paired. Returns mean diff, Cohen's dz, Wilcoxon p, direction count."""
    a = lv[lv["condition"] == cond_a].set_index("participant")
    b = lv[lv["condition"] == cond_b].set_index("participant")
    common = a.index.intersection(b.index)
    out = {"n_participants": int(len(common))}
    for f in feats:
        d = (a.loc[common, f] - b.loc[common, f]).to_numpy(dtype=float)
        if len(d) < 5:
            out[f] = {"note": "too few participants"}
            continue
        sd = float(np.std(d, ddof=1))
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        out[f] = {
            "mean_diff": float(np.mean(d)),
            "median_diff": float(np.median(d)),
            "cohens_dz": float(np.mean(d) / sd) if sd > 0 else float("nan"),
            "wilcoxon_p": p,
            "n_positive": int(np.sum(d > 0)),
            "n": int(len(d)),
        }
    return out


def z_vs_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Per participant & session: (median task value - mean rest) / sd rest, rest = relaxation video windows."""
    clean = df[(df["reject"] == "") & (~df["recording_dropped"])]
    rows = []
    for (pid, lab), g in clean.groupby(["participant", "lab"]):
        base = g[g["condition"] == "relaxation_video"]
        if len(base) < 20:
            continue
        mu, sd = base[list(KEY)].mean(), base[list(KEY)].std(ddof=1)
        for cond, gc in g.groupby("condition"):
            if cond == "relaxation_video":
                continue
            z = (gc[list(KEY)].median() - mu) / sd
            rows.append({"participant": pid, "lab": lab, "condition": cond, **z.to_dict()})
    zdf = pd.DataFrame(rows)
    return zdf.groupby(["participant", "condition"])[list(KEY)].mean().reset_index()


def describe(v) -> dict:
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            **{f"p{p}": float(np.percentile(v, p)) for p in (10, 25, 50, 75, 90)}}


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
def plot(zlv: pd.DataFrame, lv: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (skipping plot: {exc})")
        return
    conds = ["eye_closing"] + [f"{t}_{d}" for t in TASKS for d in ("easy", "hard")]
    feats = ("engagement_idx", "theta_beta_ratio", "alpha_rel", "theta_rel", "log_beta_abs", "hf_emg_log")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    rng = np.random.default_rng(0)
    for ax, f in zip(axes.ravel(), feats):
        src = zlv if f in zlv.columns else None
        for i, c in enumerate(conds):
            if src is not None:
                v = src.loc[src["condition"] == c, f].dropna().to_numpy()
            else:  # hf_emg_log: difference vs relaxation in log10 units
                a = lv[lv["condition"] == c].set_index("participant")[f]
                b = lv[lv["condition"] == "relaxation_video"].set_index("participant")[f]
                v = (a - b).dropna().to_numpy()
            color = "#6b7280" if c == "eye_closing" else ("#2563eb" if c.endswith("easy") else "#dc2626")
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=color, alpha=0.6)
            if len(v):
                ax.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=2)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([c.replace("arithmetix", "arith").replace("_", "\n", 1) for c in conds], fontsize=7)
        ax.set_title(f + (" (z vs own relaxation)" if src is not None else " (log10 diff vs relaxation)"), fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle("UNIVERSE (Muse S, AF7/AF8) — per-participant shift from personal relaxation-video baseline\n"
                 "blue = easy, red = hard, grey = eyes closed; black bar = median across participants", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    print("1) Fetching AF7/AF8/ACC task files from Zenodo (cached in ./raw) ...")
    download_raw()

    print("2) Extracting 2 s windows with the Neurofeedback Studio DSP ...")
    cache = RAW_DIR / "_windows_cache.parquet"
    if cache.exists():
        df, nasa = pd.read_parquet(cache), pd.read_parquet(RAW_DIR / "_nasa_cache.parquet")
    else:
        df, nasa = build_window_table()
        try:
            df.to_parquet(cache)
            nasa.to_parquet(RAW_DIR / "_nasa_cache.parquet")
        except Exception:
            pass

    print("3) Artifact gating ...")
    gate_info = apply_gates(df)
    rej = (df.assign(clean=(df["reject"] == "") & ~df["recording_dropped"])
           .groupby("condition").agg(windows=("clean", "size"), clean_frac=("clean", "mean")))
    rej_reasons = df[df["reject"] != ""].groupby(["condition", "reject"]).size().unstack(fill_value=0)

    lv = participant_levels(df)
    zlv = z_vs_rest(df)
    lv.to_csv(HERE / "universe_participant_levels.csv", index=False, float_format="%.6g")

    contrasts = {}
    for t in TASKS:
        contrasts[f"{t}_hard_vs_easy"] = paired_contrast(lv, f"{t}_hard", f"{t}_easy", list(FEATURES) + ["hf_emg_log"])
        for d in ("easy", "hard"):
            contrasts[f"{t}_{d}_vs_relaxation"] = paired_contrast(lv, f"{t}_{d}", "relaxation_video", list(FEATURES) + ["hf_emg_log"])
    contrasts["eye_closing_vs_relaxation"] = paired_contrast(lv, "eye_closing", "relaxation_video", list(FEATURES) + ["hf_emg_log"])

    # NASA-TLX manipulation check (participant mean over sessions)
    nasa_p = nasa.groupby(["participant", "condition"])["nasa_tlx"].mean().reset_index()
    nasa_check = {t: paired_contrast(nasa_p.rename(columns={"nasa_tlx": "tlx"}), f"{t}_hard", f"{t}_easy", ["tlx"])["tlx"]
                  for t in TASKS}

    # EMG confound: does the within-participant engagement shift track the 70-110 Hz shift?
    emg_conf = {}
    for t in TASKS:
        for d in ("easy", "hard"):
            a = lv[lv["condition"] == f"{t}_{d}"].set_index("participant")
            b = lv[lv["condition"] == "relaxation_video"].set_index("participant")
            c = a.index.intersection(b.index)
            if len(c) >= 6:
                de = (a.loc[c, "engagement_idx"] - b.loc[c, "engagement_idx"]).to_numpy()
                dh = (a.loc[c, "hf_emg_log"] - b.loc[c, "hf_emg_log"]).to_numpy()
                r, p = stats.spearmanr(de, dh)
                emg_conf[f"{t}_{d}"] = {"spearman_r_engagement_vs_hfEMG": float(r), "p": float(p), "n": int(len(c))}

    ref = {
        "dataset": {
            "citation": "Anders C, Moontaha S, Real S, Arnrich B (2024). Unobtrusive measurement of cognitive load and "
                        "physiological signals in uncontrolled environments. Scientific Data 11:1000. doi:10.1038/s41597-024-03738-7",
            "data_doi": "10.5281/zenodo.10371068",
            "license": "CC-BY-4.0",
            "device": "Muse S, TP9/AF7/AF8/TP10, 256 Hz; this analysis uses AF7 (Ch1) + AF8 (Ch2), mean-combined",
            "n_participants_with_data": int(df["participant"].nunique()),
        },
        "pipeline": {
            "dsp": "Scripts/neurofeedback/dsp_eeg.py: DC HP 0.35 Hz + BP 1-45 Hz + 50 Hz notch, Welch on 2 s windows",
            "window_s": WIN_S, "hop_s": HOP_S,
            "gates": {"ptp_uv": ARTIFACT_PTP_UV, "studio_emg_ratio": ARTIFACT_EMG_RATIO,
                      "hf_emg_band_hz": HF_EMG_BAND_HZ, "hf_emg_rest_percentile": HF_EMG_REST_PERCENTILE,
                      "acc_rest_percentile": ACC_REST_PERCENTILE, "min_clean_frac_per_recording": MIN_CLEAN_FRAC,
                      **gate_info},
            "unit_of_analysis": "participant (median of clean windows per recording, Lab1/Lab2 averaged)",
        },
        "clean_fraction_by_condition": {c: {"windows": int(r.windows), "clean_frac": float(r.clean_frac)} for c, r in rej.iterrows()},
        "reject_reasons_by_condition": {c: {k: int(v) for k, v in r.items()} for c, r in rej_reasons.iterrows()},
        "participant_level_distributions": {
            c: {f: describe(lv.loc[lv["condition"] == c, f]) for f in KEY} for c in CONDITIONS
        },
        "z_vs_personal_relaxation": {
            c: {f: describe(zlv.loc[zlv["condition"] == c, f]) for f in KEY}
            for c in CONDITIONS if c != "relaxation_video"
        },
        "contrasts_participant_paired": contrasts,
        "nasa_tlx_hard_minus_easy": nasa_check,
        "emg_confound_check": emg_conf,
    }
    with open(HERE / "universe_focus_reference_levels.json", "w", encoding="utf-8") as fh:
        json.dump(ref, fh, indent=2)
    plot(zlv, lv, HERE / "universe_focus_reference_levels.png")

    # ---------------- console summary ----------------
    print("\nGates:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in gate_info.items()})
    print("\nClean fraction by condition:")
    for c, r in rej.iterrows():
        print(f"   {c:20s} {100 * r.clean_frac:5.1f}% of {int(r.windows)}")
    print("\nNASA-TLX hard - easy (participants):")
    for t, v in nasa_check.items():
        print(f"   {t:11s} mean {v['mean_diff']:+6.1f}  dz {v['cohens_dz']:+.2f}  p={v['wilcoxon_p']:.3g}  {v['n_positive']}/{v['n']} rated hard harder")
    show = ("engagement_idx", "theta_beta_ratio", "alpha_rel", "theta_rel", "log_theta_abs", "log_alpha_abs", "log_beta_abs", "hf_emg_log")
    for name, res in contrasts.items():
        print(f"\n{name}  (n={res['n_participants']})")
        for f in show:
            v = res.get(f, {})
            if "mean_diff" in v:
                print(f"   {f:17s} diff {v['mean_diff']:+.4f}  dz {v['cohens_dz']:+.2f}  p={v['wilcoxon_p']:.3g}  {v['n_positive']}/{v['n']} up")
    print("\nEMG confound (Spearman r of engagement shift vs 70-110 Hz shift, task - relaxation):")
    for k, v in emg_conf.items():
        print(f"   {k:18s} r={v['spearman_r_engagement_vs_hfEMG']:+.2f} p={v['p']:.3g} n={v['n']}")
    print(f"\nWrote universe_focus_reference_levels.json / universe_participant_levels.csv / .png in {HERE}")


if __name__ == "__main__":
    main()
