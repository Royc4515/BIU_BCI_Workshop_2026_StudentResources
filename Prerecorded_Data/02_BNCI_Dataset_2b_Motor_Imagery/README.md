# B01T (BNCI Dataset 2b — Motor Imagery) — Python-Ready CSVs

Converted from `B01T.mat` (Subject B01, training sessions 1–3, `fs = 250 Hz`, female, age 20).

## Files
- `B01T_session{1,2,3}_eeg.csv` — Continuous EEG + EOG recordings (`µV`), 250 Hz:
  - `sample_idx`: 0-based sample index
  - `time_sec`: Timestamp in seconds (`sample_idx / 250.0`)
  - `C3`, `Cz`, `C4`: Bipolar EEG channels (`µV`)
  - `EOG1`, `EOG2`, `EOG3`: Monopolar EOG channels (`µV`)
- `B01T_session{1,2,3}_trials.csv` — Trial onset table for each session:
  - `session`: Session number (`1`, `2`, `3`)
  - `trial_num`: 1-based trial number within the session
  - `onset_sample`: **0-based** Python sample index matching `sample_idx` in the EEG CSV (converted from MATLAB 1-based indexing)
  - `onset_sec`: Trial onset time in seconds (`onset_sample / 250.0`)
  - `label_id`: `1` (`left_hand`) or `2` (`right_hand`)
  - `label`: `"left_hand"` or `"right_hand"`
  - `artifact`: `0` = clean trial, `1` = artifact-flagged trial
- `B01T_all_trials.csv` — All 400 trials combined across sessions 1–3.

## Quick Python Example (`pandas`)
```python
import pandas as pd

eeg = pd.read_csv("B01T_session1_eeg.csv")
trials = pd.read_csv("B01T_session1_trials.csv")

fs = 250
clean_trials = trials[trials["artifact"] == 0]

# Example: extract a 4-second motor imagery epoch (t = +3s to +7s after trial onset)
row = clean_trials.iloc[0]
start = int(row["onset_sample"]) + 3 * fs
end = start + 4 * fs
epoch = eeg.iloc[start:end][["C3", "Cz", "C4"]]
print(row["label"], epoch.shape)
```
