"""
Build reference levels for focus / engagement neurofeedback from REAL Muse AF7/AF8 trials.
=========================================================================================

Data source (downloaded on first run, not stored in this repo):
    Bird, Manso, Ribeiro, Ekart & Faria (2018), "A Study on Mental State Classification
    using EEG-based Brain-Machine Interface", IEEE Intelligent Systems (IS) 2018.
    Raw Muse (TP9, AF7, AF8, TP10 @ 256 Hz) CSVs from
    https://github.com/jordan-bird/eeg-feature-generation  (dataset/original_data/)
    4 subjects (a-d) x 3 states (concentrating / neutral / relaxed) x 2 sessions, ~60 s each.

What this script does:
    1. Downloads the 24 raw CSVs into ./raw/ (git-ignored).
    2. Runs AF7 -> Ch1, AF8 -> Ch2 through the SAME DSP classes the Neurofeedback Studio
       uses live (CausalEEGPreprocessor + RollingSpectralAnalyzer from Scripts/neurofeedback),
       so every number here is directly comparable to what the Studio shows on screen.
    3. Rejects artifact windows (peak-to-peak and EMG-ratio gates).
    4. Writes:
         - focus_reference_windows.csv  : one row per clean 2 s window (all features)
         - focus_reference_levels.json  : per-state distributions, per-subject z-scores
                                           vs. personal neutral baseline, separability (AUC)
         - focus_reference_levels.png   : distribution plot of the key focus features

Run from the repo root (or anywhere):
    python Prerecorded_Data/03_Muse_Mental_State_Focus/build_focus_reference_levels.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "Scripts"))

from neurofeedback.dsp_eeg import CausalEEGPreprocessor, RollingSpectralAnalyzer  # noqa: E402
from neurofeedback.models import NeuroPipelineConfig, default_eeg_filters  # noqa: E402

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/jordan-bird/eeg-feature-generation/master/dataset/original_data"
SUBJECTS = ("a", "b", "c", "d")
STATES = ("concentrating", "neutral", "relaxed")
SESSIONS = (1, 2)
RAW_DIR = HERE / "raw"

FS = 256.0
CH1, CH2 = "AF7", "AF8"
PSD_WINDOW_S = 2.0          # Studio default (NeuroPipelineConfig.psd_window_s)
HOP_S = 0.5                 # feature step; Studio updates faster, but 0.5 s is plenty offline
WARMUP_S = 3.0              # discard causal-filter settling at the start of each file
MIN_CLEAN_WINDOWS = 5       # sessions with fewer clean windows are dropped

ARTIFACT_PTP_UV = 150.0     # Studio default (NeuroPipelineConfig.artifact_ptp_uv)
ARTIFACT_EMG_RATIO = 0.45   # Studio default (BlinkDetectorConfig.emg_ratio_threshold)
# Extra muscle gate (NOT in the Studio): mean PSD 70-110 Hz on the un-band-passed signal.
# The Studio's EMG ratio is computed after the 1-45 Hz band-pass, so it barely sees EMG.
# Threshold = this percentile of the pooled REST (neutral + relaxed) windows.
HF_EMG_BAND_HZ = (70.0, 110.0)
HF_EMG_REST_PERCENTILE = 95.0

FEATURES = (
    "delta_rel", "theta_rel", "alpha_rel", "smr_rel", "beta_rel", "gamma_rel",
    "alpha_beta_ratio", "theta_beta_ratio", "engagement_idx",
    "alpha_asymmetry", "peak_alpha_hz", "alpha_abs", "beta_abs",
)
KEY_FOCUS_FEATURES = ("engagement_idx", "theta_beta_ratio", "alpha_beta_ratio", "beta_rel", "alpha_rel", "theta_rel")
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


# -----------------------------------------------------------------------------
# Data download / loading
# -----------------------------------------------------------------------------
def download_raw() -> None:
    """Fetch the 24 raw Muse CSVs once; skip files that already exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s in SUBJECTS:
        for st in STATES:
            for n in SESSIONS:
                name = f"subject{s}-{st}-{n}.csv"
                dst = RAW_DIR / name
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                print(f"  downloading {name}")
                urllib.request.urlretrieve(f"{BASE_URL}/{name}", dst)


def load_session(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {CH1, CH2} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return df


# -----------------------------------------------------------------------------
# Feature extraction with the Studio's own DSP
# -----------------------------------------------------------------------------
def make_pipeline_config() -> NeuroPipelineConfig:
    """Raw Muse data -> Studio 'Raw Custom Filters' mode: DC removal + 1-45 Hz BP + 50 Hz notch (UK mains)."""
    cfg = NeuroPipelineConfig()
    cfg.input_already_preprocessed = False
    cfg.remove_dc_offset = True
    cfg.notch_50hz = True
    cfg.eeg_filters = default_eeg_filters(1.0, 45.0, include_notch=False)
    cfg.channel_combine_mode = "mean"
    cfg.psd_window_s = PSD_WINDOW_S
    return cfg


def extract_session_windows(df: pd.DataFrame) -> list[dict]:
    cfg = make_pipeline_config()
    pre1 = CausalEEGPreprocessor(FS, cfg)
    pre2 = CausalEEGPreprocessor(FS, cfg)
    x1 = pre1.process_chunk(df[CH1].to_numpy(dtype=float))
    x2 = pre2.process_chunk(df[CH2].to_numpy(dtype=float))
    # DC-removed only (no 1-45 Hz band-pass) copy for the high-frequency EMG measure
    raw_cfg = make_pipeline_config()
    raw_cfg.input_already_preprocessed = True
    h1 = CausalEEGPreprocessor(FS, raw_cfg).process_chunk(df[CH1].to_numpy(dtype=float))
    h2 = CausalEEGPreprocessor(FS, raw_cfg).process_chunk(df[CH2].to_numpy(dtype=float))

    win = int(round(PSD_WINDOW_S * FS))
    hop = int(round(HOP_S * FS))
    start0 = int(round(WARMUP_S * FS))
    rows: list[dict] = []
    for start in range(start0, len(x1) - win + 1, hop):
        seg1 = x1[start:start + win]
        seg2 = x2[start:start + win]
        spec = RollingSpectralAnalyzer(FS, psd_window_s=PSD_WINDOW_S)
        spec.append_chunk(seg1, seg2)
        res = spec.compute(
            has_ch1=True,
            has_ch2=True,
            combine_mode=cfg.channel_combine_mode,
            artifact_ptp_uv=1e9,          # PTP judged on the full window below, not just the 0.5 s tail
            artifact_emg_ratio=ARTIFACT_EMG_RATIO,
        )
        if not res["ready"]:
            continue
        ptp = float(max(np.ptp(seg1), np.ptp(seg2)))
        reject = ""
        if ptp > ARTIFACT_PTP_UV:
            reject = "ptp"
        elif res["artifact"]:
            reject = res["artifact_kind"] or "emg"
        f_hf, p_hf = sp_signal.welch(np.vstack([h1[start:start + win], h2[start:start + win]]),
                                     fs=FS, window="hann", nperseg=win)
        m_hf = (f_hf >= HF_EMG_BAND_HZ[0]) & (f_hf <= HF_EMG_BAND_HZ[1])
        hf_log = float(np.max(np.log10(np.mean(p_hf[:, m_hf], axis=1) + 1e-12)))
        row = {
            "t_start_s": start / FS,
            "ptp_uv": ptp,
            "hf_emg_log_psd": hf_log,
            "emg_ratio": float(res["emg_ratio"]),
            "reject": reject,
            "alpha_beta_ratio": float(res["alpha_beta_ratio"]),
            "theta_beta_ratio": float(res["theta_beta_ratio"]),
            "engagement_idx": float(res["engagement_idx"]),
            "alpha_asymmetry": float(res["alpha_asymmetry"]),
            "peak_alpha_hz": float(res["peak_alpha_hz"]),
            "alpha_abs": float(res["band_abs"]["alpha"]),
            "beta_abs": float(res["band_abs"]["beta"]),
        }
        for band, val in res["band_rel"].items():
            row[f"{band}_rel"] = float(val)
        rows.append(row)
    return rows


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC = P(feature_pos > feature_neg). 0.5 = no separation."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def describe(vals: np.ndarray) -> dict:
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return {"n": 0, "note": "no clean windows survived artifact rejection"}
    out = {"n": int(len(vals)), "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    for p in PERCENTILES:
        out[f"p{p}"] = float(np.percentile(vals, p))
    return out


def build_reference(df: pd.DataFrame) -> dict:
    clean = df[df["reject"] == ""]

    # Session-level medians: the honest unit of analysis (windows inside one 60 s file are autocorrelated)
    sess = clean.groupby(["subject", "state", "session"])[list(FEATURES)].median().reset_index()

    out: dict = {
        "dataset": {
            "citation": "Bird JJ, Manso LJ, Ribeiro EP, Ekart A, Faria DR (2018). A Study on Mental State "
                        "Classification using EEG-based Brain-Machine Interface. IEEE IS 2018, pp. 795-800.",
            "source_url": BASE_URL,
            "device": "Muse 2016 headband, dry electrodes, TP9/AF7/AF8/TP10, 256 Hz",
            "channels_used": {"ch1": CH1, "ch2": CH2, "combine_mode": "mean"},
            "n_subjects": len(SUBJECTS),
            "states": list(STATES),
        },
        "pipeline": {
            "preprocessing": "causal DC high-pass 0.35 Hz + Butterworth BP 1-45 Hz (order 4) + 50 Hz notch",
            "psd_window_s": PSD_WINDOW_S,
            "hop_s": HOP_S,
            "artifact_ptp_uv": ARTIFACT_PTP_UV,
            "artifact_emg_ratio": ARTIFACT_EMG_RATIO,
            "hf_emg_gate": f"reject if max-channel log10 mean PSD {HF_EMG_BAND_HZ[0]:.0f}-{HF_EMG_BAND_HZ[1]:.0f} Hz "
                           f"> rest p{HF_EMG_REST_PERCENTILE:.0f}",
            "code": "Scripts/neurofeedback/dsp_eeg.py (RollingSpectralAnalyzer.compute)",
        },
        "artifact_rejection": {},
        "pooled_window_levels": {},
        "session_median_levels": {},
        "per_subject": {},
        "z_vs_personal_neutral": {},
        "separability_auc": {},
    }

    for st in STATES:
        all_st = df[df["state"] == st]
        out["artifact_rejection"][st] = {
            "windows_total": int(len(all_st)),
            "windows_clean": int((all_st["reject"] == "").sum()),
            "rejected_frac": float((all_st["reject"] != "").mean()) if len(all_st) else float("nan"),
            "by_reason": {k: int(v) for k, v in all_st.loc[all_st["reject"] != "", "reject"].value_counts().items()},
        }

    for st in STATES:
        cs = clean[clean["state"] == st]
        ss = sess[sess["state"] == st]
        out["pooled_window_levels"][st] = {f: describe(cs[f].to_numpy()) for f in FEATURES}
        out["session_median_levels"][st] = {f: describe(ss[f].to_numpy()) for f in FEATURES}

    for s in SUBJECTS:
        sub = clean[clean["subject"] == s]
        out["per_subject"][s] = {
            st: {f: describe(sub.loc[sub["state"] == st, f].to_numpy()) for f in KEY_FOCUS_FEATURES}
            for st in STATES if (sub["state"] == st).sum() > 1
        }

    # z-score of each state relative to the SAME subject's neutral (resting) baseline.
    # This mirrors the Studio's calibration: control = (x - mu_cal) / sd_cal, mapped through mu +/- 2 sd.
    z_rows = []
    for s in SUBJECTS:
        sub = clean[clean["subject"] == s]
        base = sub[sub["state"] == "neutral"]
        if len(base) < 2:
            continue
        for st in STATES:
            cur = sub[sub["state"] == st]
            if len(cur) < 2:
                continue
            row = {"subject": s, "state": st}
            for f in KEY_FOCUS_FEATURES:
                mu, sd = base[f].mean(), base[f].std(ddof=1)
                row[f] = float((cur[f].median() - mu) / sd) if sd > 1e-12 else float("nan")
            z_rows.append(row)
    z_df = pd.DataFrame(z_rows)
    for st in STATES:
        zs = z_df[z_df["state"] == st] if not z_df.empty else z_df
        if zs.empty:
            out["z_vs_personal_neutral"][st] = {"note": "no clean windows survived artifact rejection"}
            continue
        out["z_vs_personal_neutral"][st] = {
            f: {"per_subject": {r["subject"]: r[f] for _, r in zs.iterrows()},
                "mean": float(zs[f].mean()), "min": float(zs[f].min()), "max": float(zs[f].max())}
            for f in KEY_FOCUS_FEATURES
        }

    # Separability: AUC per subject (window level), concentrating vs each other state
    for other in ("neutral", "relaxed"):
        key = f"concentrating_vs_{other}"
        out["separability_auc"][key] = {}
        for f in FEATURES:
            per_sub = {}
            for s in SUBJECTS:
                sub = clean[clean["subject"] == s]
                a = auc(sub.loc[sub["state"] == "concentrating", f].to_numpy(),
                        sub.loc[sub["state"] == other, f].to_numpy())
                if not np.isnan(a):
                    per_sub[s] = a
            vals = np.array(list(per_sub.values()))
            out["separability_auc"][key][f] = {
                "per_subject": per_sub,
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "n_subjects_same_direction_as_mean": int(np.sum((vals > 0.5) == (np.mean(vals) > 0.5))) if len(vals) else 0,
            }
    return out


def suggest_rest_ranges(ref: dict) -> dict:
    """Population REST reference ranges (neutral + relaxed pooled p10-p90).

    Use these to sanity-check a new user's calibration baseline: if their resting value
    falls far outside, suspect electrode contact / artifacts before trusting the feedback.
    They are NOT focus thresholds: this dataset has no muscle-free focus windows.
    """
    out = {}
    for f in KEY_FOCUS_FEATURES:
        out[f] = {st: [round(ref["pooled_window_levels"][st][f].get("p10", float("nan")), 4),
                       round(ref["pooled_window_levels"][st][f].get("p90", float("nan")), 4)]
                  for st in ("neutral", "relaxed")}
    return out


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
def plot(df: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (skipping plot: {exc})")
        return
    clean = df[df["reject"] == ""]
    colors = {"concentrating": "#dc2626", "neutral": "#6b7280", "relaxed": "#059669"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, f in zip(axes.ravel(), KEY_FOCUS_FEATURES):
        data, labels = [], []
        for s in SUBJECTS:
            for st in STATES:
                v = clean.loc[(clean["subject"] == s) & (clean["state"] == st), f].to_numpy()
                data.append(v if len(v) else np.array([np.nan]))
                labels.append(f"{s}-{st[:3]}")
        bp = ax.boxplot(data, showfliers=False, patch_artist=True)
        for patch, lab in zip(bp["boxes"], labels):
            st = next(k for k in STATES if k.startswith(lab.split("-")[1]))
            patch.set_facecolor(colors[st])
            patch.set_alpha(0.55)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_title(f)
        ax.grid(alpha=0.3)
    fig.suptitle("Muse AF7/AF8 — clean 2 s windows per subject × state (Bird et al. 2018)\n"
                 "red = concentrating, grey = neutral, green = relaxed", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    print("1) Downloading raw Muse CSVs (first run only) ...")
    download_raw()

    print("2) Extracting features with the Neurofeedback Studio DSP ...")
    all_rows = []
    for s in SUBJECTS:
        for st in STATES:
            for n in SESSIONS:
                path = RAW_DIR / f"subject{s}-{st}-{n}.csv"
                rows = extract_session_windows(load_session(path))
                n_clean = sum(r["reject"] == "" for r in rows)
                tag = "" if n_clean >= MIN_CLEAN_WINDOWS else "  -> dropped (too short / too noisy)"
                print(f"   {path.name:32s} windows={len(rows):4d} clean={n_clean:4d}{tag}")
                if n_clean < MIN_CLEAN_WINDOWS:
                    continue
                for r in rows:
                    r.update(subject=s, state=st, session=n)
                all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    rest_clean = df[(df["reject"] == "") & (df["state"] != "concentrating")]
    hf_thr = float(np.percentile(rest_clean["hf_emg_log_psd"], HF_EMG_REST_PERCENTILE))
    hf_bad = (df["reject"] == "") & (df["hf_emg_log_psd"] > hf_thr)
    df.loc[hf_bad, "reject"] = "emg_hf"
    print(f"   70-110 Hz EMG gate: log10 PSD > {hf_thr:.3f} -> rejected {int(hf_bad.sum())} more windows")
    first = ["subject", "state", "session", "t_start_s", "reject", "ptp_uv", "emg_ratio"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(HERE / "focus_reference_windows.csv", index=False, float_format="%.6g")

    print("3) Computing reference levels ...")
    ref = build_reference(df)
    ref["rest_reference_ranges_p10_p90"] = suggest_rest_ranges(ref)
    ref["warning"] = ("In this dataset the 'concentrating' state is dominated by forehead EMG / eye movement: "
                      "after the 70-110 Hz gate no concentrating windows remain. Use only the neutral/relaxed "
                      "levels as resting references; do NOT derive focus thresholds from this dataset.")
    with open(HERE / "focus_reference_levels.json", "w", encoding="utf-8") as fh:
        json.dump(ref, fh, indent=2)
    plot(df, HERE / "focus_reference_levels.png")

    # Console summary
    print("\nArtifact rejection:")
    for st, v in ref["artifact_rejection"].items():
        print(f"   {st:14s} clean {v['windows_clean']:4d}/{v['windows_total']:4d}  rejected {100*v['rejected_frac']:.0f}%  {v['by_reason']}")
    print("\nPooled clean-window medians [p25 - p75]:")
    for f in KEY_FOCUS_FEATURES:
        cells = []
        for st in STATES:
            d = ref["pooled_window_levels"][st][f]
            if d["n"] == 0:
                cells.append(f"{st[:4]} (none)")
                continue
            cells.append(f"{st[:4]} {d['p50']:.3f} [{d['p25']:.3f}-{d['p75']:.3f}]")
        print(f"   {f:18s} " + " | ".join(cells))
    print("\nWithin-subject AUC (concentrating > other), mean over subjects  [per-subject]:")
    for f in KEY_FOCUS_FEATURES:
        parts = []
        for k, v in ref["separability_auc"].items():
            per = " ".join(f"{s}:{a:.2f}" for s, a in v[f]["per_subject"].items())
            parts.append(f"{k.split('_vs_')[1][:4]} {v[f]['mean']:.2f} [{per}]")
        print(f"   {f:18s} " + " | ".join(parts))
    print("\nz-score of concentrating vs personal neutral baseline (median window):")
    for f in KEY_FOCUS_FEATURES:
        z = ref["z_vs_personal_neutral"]["concentrating"].get(f, {}).get("per_subject", {})
        print(f"   {f:18s} " + "  ".join(f"{s}:{v:+.2f}" for s, v in z.items()))
    print(f"\nWrote focus_reference_windows.csv, focus_reference_levels.json, focus_reference_levels.png in {HERE}")


if __name__ == "__main__":
    main()
