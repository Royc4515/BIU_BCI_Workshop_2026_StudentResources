# Muse AF7/AF8 — Rest Reference Levels (and why this dataset can't give focus levels)

Real Muse recordings (TP9/AF7/AF8/TP10, 256 Hz, dry electrodes) from
Bird, Manso, Ribeiro, Ekárt & Faria (2018), *A Study on Mental State Classification using
EEG-based Brain-Machine Interface*, IEEE IS 2018. 4 subjects × {concentrating, neutral, relaxed} × 2 sessions × ~60 s.
Raw CSVs: <https://github.com/jordan-bird/eeg-feature-generation/tree/master/dataset/original_data>.
The source repo has no license file, so the raw files are **not** stored here. The script downloads them to `raw/`, which is git-ignored.

## Run
```bash
python Prerecorded_Data/03_Muse_Mental_State_Focus/build_focus_reference_levels.py
```
AF7 is fed in as Ch1 and AF8 as Ch2, through the **same DSP the Neurofeedback Studio uses live**
(`Scripts/neurofeedback/dsp_eeg.py`: causal DC removal + 1–45 Hz band-pass + 50 Hz notch, 2 s Welch PSD, mean of both channels).
That makes every number directly comparable to what the Studio shows.

Outputs:
- `focus_reference_levels.json`: per-state distributions (percentiles), per-subject stats, artifact report, rest reference ranges
- `focus_reference_windows.csv`: one row per 2 s window, with every feature and its reject reason
- `focus_reference_levels.png`: box plots per subject × state

## ⚠️ Key finding: "concentrating" here is muscle, not brain
| | concentrating | neutral | relaxed |
|---|---|---|---|
| windows rejected (PTP > 150 µV) | 77 % | 15 % | 1 % |
| 70–110 Hz power vs rest | ~30–100× higher | — | — |

- Before the extra gate, the engagement index separated concentrating from rest almost perfectly (AUC ≈ 0.97).
  But the spectrum of every surviving concentrating window flattens above 20 Hz and is 1.5–2 log units higher at 55–125 Hz.
  That is forehead EMG plus eye movement (the task was visually tracking a ball under cups). Below 13 Hz the three states are nearly identical.
- After a 70–110 Hz EMG gate (threshold = rest p95), **0 concentrating windows remain**.
- Subjects b and d have no usable concentrating data even before that gate.

**Use this dataset only for resting baselines. Do not derive focus thresholds from it.**

## Rest reference levels (pooled clean windows, median [p25–p75])
| feature | neutral | relaxed |
|---|---|---|
| engagement_idx = β/(α+θ) | 0.40 [0.31–0.52] | 0.42 [0.32–0.55] |
| theta_beta_ratio | 1.62 [1.16–2.25] | 1.50 [1.08–2.20] |
| alpha_beta_ratio | 0.78 [0.61–1.01] | 0.80 [0.59–1.06] |
| beta_rel | 0.13 [0.09–0.17] | 0.15 [0.11–0.19] |
| alpha_rel | 0.10 [0.07–0.14] | 0.12 [0.09–0.15] |
| theta_rel | 0.21 [0.16–0.27] | 0.23 [0.18–0.29] |

Use: if a new user's calibration baseline falls far outside these ranges, check electrode contact and artifacts before trusting the feedback.

## Caveats
- n = 4 subjects. Windows inside one 60 s recording are autocorrelated, so the effective sample size is the number of sessions, not the number of windows.
- State labels are instructions only; there is no behavioural measure of attention.
- **Studio implication:** the Studio's EMG ratio (35–65 Hz / 1–45 Hz) is computed *after* the 1–45 Hz band-pass, so it barely sees EMG.
  The contaminated concentrating windows scored 0.11–0.18 and passed the 0.45 gate.
  As a result, a focus feedback loop built on β/(α+θ) can be "won" by tensing the forehead.
