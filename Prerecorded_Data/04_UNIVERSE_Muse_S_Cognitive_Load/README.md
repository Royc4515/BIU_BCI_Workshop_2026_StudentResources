# UNIVERSE (Muse S) — Do AF7/AF8 "focus" indices track cognitive load?

**Data:** Anders, Moontaha, Real & Arnrich (2024). *Unobtrusive measurement of cognitive load and physiological signals in uncontrolled environments.*
Scientific Data 11:1000. [doi:10.1038/s41597-024-03738-7](https://doi.org/10.1038/s41597-024-03738-7).
Data on [Zenodo](https://doi.org/10.5281/zenodo.10371068) under **CC-BY-4.0**.

- 24 adults, Muse S headband (TP9/AF7/AF8/TP10, 256 Hz), 2 lab sessions each.
- Each session: relaxation video (always first), then eyes closed, then 8 × 10-min tasks in **random order**.
- The tasks: mental arithmetic, N-back (1 vs 2), Stroop (5.5 s vs 1.5 s response deadline), and Sudoku, each at easy and hard. NASA-TLX after every task.

## Run
```bash
python Prerecorded_Data/04_UNIVERSE_Muse_S_Cognitive_Load/build_focus_reference_levels_universe.py
```
- Pulls only the AF7/AF8/accelerometer task files out of the two 10 GB zips, using HTTP range requests (~0.8 GB download, ~4.5 GB on disk in `raw/`, git-ignored).
- The files are pandas pickles. They are opened with an **allow-list unpickler**, so no arbitrary code can run.
- Features come from the **Neurofeedback Studio DSP** (`Scripts/neurofeedback/dsp_eeg.py`), with AF7 → Ch1, AF8 → Ch2, and 2 s windows.
- Artifact gates:
  - peak-to-peak > 150 µV
  - the Studio EMG ratio
  - 70–110 Hz muscle power above the rest p95
  - head motion above the rest p99
- Recordings with < 30 % clean windows are dropped.
- Statistics are computed **per participant**: the median of clean windows, averaged over both sessions, with a Wilcoxon signed-rank test per contrast.

Outputs:
- `universe_focus_reference_levels.json`: distributions, z-scores against each participant's own relaxation baseline, all contrasts, NASA-TLX check, EMG confound check
- `universe_participant_levels.csv`: one row per participant × condition
- `universe_focus_reference_levels.png`: per-participant shifts from their own baseline

## Results (24 participants)

**1. The data is valid.**
- Clean windows: 80–96 % per condition; 27 of 456 recordings were dropped for poor contact.
- Sanity check: eyes closed vs. video raises relative alpha in **23/24** participants (dz = 1.26, p < 10⁻⁶), even at the forehead.

**2. Only two of the four difficulty manipulations worked** (NASA-TLX, hard − easy):

| task | rated hard as harder | p |
|---|---|---|
| N-back | 21/24 | 5·10⁻⁶ |
| Stroop | 22/24 | 1·10⁻⁴ |
| Arithmetic | 12/24 | 1.0 |
| Sudoku | 14/24 | 0.38 |

→ Arithmetic and Sudoku *easy vs. hard* are **not** valid workload contrasts.

**3. Within the valid contrasts, effects are small and inconsistent:**

| hard − easy | engagement β/(α+θ) | θ/β | relative θ |
|---|---|---|---|
| N-back | n.s. (9/23 up) | n.s. | **↑** 17/23, dz 0.46, p = 0.02 |
| Stroop | n.s. (16/24 up) | **↓** 16/24, dz −0.48, p = 0.02 | n.s. |

- N-back raises frontal theta; Stroop lowers θ/β. There is no single marker that moves the same way across both tasks.
- About 100 tests were run, so individual p ≈ 0.02 results are weak evidence.

**4. The engagement index is largely a muscle index on AF7/AF8.**
- Across participants, the shift in β/(α+θ) from rest to task correlates with the shift in 70–110 Hz power at **r = 0.52–0.79** in all 8 task conditions.
- This holds even after the EMG gate.

**5. Task vs. rest is confounded:**
- The relaxation video always came first, so it is confounded with time on the headset.
- The tasks also bring different visual input, typing and eye movement.
- The directions also disagree between tasks. For example, arithmetic: engagement ↓ and θ ↑; hard Stroop: engagement ↑ and θ ↓.

**6. Population levels do not transfer between setups:**

| rest | engagement | relative β |
|---|---|---|
| UNIVERSE (Muse S, relaxation video) | 1.28 | 0.33 |
| Bird 2018 (Muse 2016, neutral) — `../03_*` | 0.41 | 0.14 |

That is a 3× difference for "rest" on the same electrode sites.

## What this means for a focus model
- Do **not** use fixed population thresholds for "focus" from AF7/AF8 band ratios. Calibrate against each user's own rest baseline. The Studio's mean ± 2 SD calibration is the right idea.
- Gate on high-frequency muscle power (70–110 Hz, *before* the 1–45 Hz band-pass) and show it to the user. Otherwise users can raise "focus" by tensing the forehead.
- On this data, the most defensible weak marker of working-memory load is **relative theta** (N-back).
- For a real focus detector, train **per user** with behavioural labels such as reaction time and errors, rather than relying on a generic band-ratio index.

## Testing the tug-of-war focus formula (CI) and its calibration
`ci_formula_extract.py` and `ci_formula_evaluate.py` test the Composite Index from the Focus Tug-of-War spec on all 24 participants:
`CI = 0.45·z(log β/α) + 0.35·z(log β/(α+θ)) + 0.20·z(−log θ/β)`, with β = 13–25 Hz and each term z-scored against the participant's own REST.
Full output is in `ci_formula_results.txt`.

**1. The three components are close to the same measure.**
- Median within-session correlations: r(f2, f3) = 0.97 and r(CI, Pope) = 0.97.
- In practice, CI is the Pope index alone.

**2. CI does not separate load.**

| contrast | participants with CI higher in the harder condition |
|---|---|
| N-back hard vs easy | 10/24 |
| Stroop hard vs easy | 14/24 |

- Against rest, CI goes **up** in Stroop and **down** in arithmetic. It follows the task type, not focus.

**3. CI still tracks muscle activity after the relative EMG gate (z > 2.5).**
Within a session, its correlation with 70–110 Hz and with 30–45 Hz power is r ≈ 0.39 for both.

**4. Calibration does not transfer across days.**
- With a threshold at the median CI of a FOCUS block in session 1, session 2 spends 45 % of N-back-hard time above it, versus 46 % of rest time.
- Calibrate on session 1, test N-back hard vs easy on session 2 (median AUC per participant):

| model | median AUC |
|---|---|
| fixed CI | 0.51 (chance) |
| per-user L2 logistic on z(β13–20, α, θ) per channel, trained REST vs FOCUS | 0.60 (> 0.6 in 10/20 participants) |
| same model, trained easy vs hard | 0.55 |

→ Calibrate **every session**, learn per-user weights instead of fixed ones, and accept the model only when it passes a held-out-block check.
