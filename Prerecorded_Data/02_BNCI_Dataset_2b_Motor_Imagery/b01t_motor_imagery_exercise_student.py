"""
Motor Imagery EEG Analysis — Student Exercise (BNCI Dataset 2b, Subject B01)
============================================================================
Goal:
    Work step-by-step through a real Motor Imagery EEG dataset (Left Hand vs.
    Right Hand) recorded from electrodes C3 (left motor cortex) and C4 (right
    motor cortex):
      - Step 1: Set paths & parameters
      - Step 2: Load CSVs and slice clean 7-second trials
      - Step 3: Visualize Mu-band (8-13 Hz) power over time (Time Domain)
      - Step 4: Visualize Time-Frequency Spectrograms (4-35 Hz)
      - Step 5: Build a simple accumulating single-trial classifier

Instructions:
    TODOs 1-4 are pre-filled from yesterday's class. Start at TODO 5!
    Search for each remaining 'TODO' block below and fill in the missing lines.
    Run the script after each step to check your printed outputs and plots!
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, spectrogram


# =============================================================================
# STEP 1: Settings & File Paths
# =============================================================================
# Automatically look in the same folder as this script for B01T_session*.csv
DATA_DIR = Path(__file__).resolve().parent

SESSIONS = [1, 2, 3]          # All 3 training sessions (400 trials total)
FS = 250                      # Sampling rate in Hz (250 samples per second)

EPOCH_DURATION_SEC = 7.0      # Each trial window: 0.0 s to 7.0 s after trial onset
CUE_TIME_SEC = 3.0            # Visual arrow cue appears at t = 3.0 s
BASELINE_START_SEC = 0.5      # Quiet pre-cue baseline starts at 0.5 s
BASELINE_END_SEC = 2.5        # Quiet pre-cue baseline ends at 2.5 s

MU_LOW_HZ = 8.0               # Mu rhythm lower cutoff (Hz)
MU_HIGH_HZ = 13.0             # Mu rhythm upper cutoff (Hz)
SMOOTH_WINDOW_SEC = 0.4       # Moving-average window for smooth time-domain curves

EPOCH_SAMPLES = int(EPOCH_DURATION_SEC * FS)   # 7.0 * 250 = 1750 samples per trial
TIME_AXIS = np.arange(EPOCH_SAMPLES) / FS      # [0.000, 0.004, ..., 6.996] seconds


# =============================================================================
# STEP 2: Load CSVs and Cut Out Clean Trials (Epochs)
# =============================================================================
left_c3 = []
left_c4 = []
right_c3 = []
right_c4 = []

for sess_num in SESSIONS:
    eeg_file = DATA_DIR / f"B01T_session{sess_num}_eeg.csv"
    trials_file = DATA_DIR / f"B01T_session{sess_num}_trials.csv"

    eeg_table = pd.read_csv(eeg_file)
    trials_table = pd.read_csv(trials_file)

    # Plain 1D NumPy arrays (no more pandas needed!)
    c3_signal = eeg_table["C3"].to_numpy()
    c4_signal = eeg_table["C4"].to_numpy()

    onsets = trials_table["onset_sample"].to_numpy()
    labels = trials_table["label"].to_numpy()
    artifacts = trials_table["artifact"].to_numpy()

    for i in range(len(onsets)):
        # [Pre-filled from yesterday] TODO 1: Skip trials marked as artifact (when artifacts[i] == 1)
        if artifacts[i] == 1:
            continue

        # [Pre-filled from yesterday] TODO 2: Compute `start` and `end` sample indices for this 7-second trial
        start = int(onsets[i])
        end = start + EPOCH_SAMPLES

        if end > len(c3_signal):
            continue

        epoch_c3 = c3_signal[start:end]
        epoch_c4 = c4_signal[start:end]

        # [Pre-filled from yesterday] TODO 3: Sort trials into left_hand vs. right_hand lists
        if labels[i] == "left_hand":
            left_c3.append(epoch_c3)
            left_c4.append(epoch_c4)
        elif labels[i] == "right_hand":
            right_c3.append(epoch_c3)
            right_c4.append(epoch_c4)

left_c3 = np.array(left_c3)
left_c4 = np.array(left_c4)
right_c3 = np.array(right_c3)
right_c4 = np.array(right_c4)

print(f"Loaded clean trials -> Left hand: {len(left_c3)} | Right hand: {len(right_c3)}")
print(f"Each array shape (trials, samples): {left_c3.shape}")


# =============================================================================
# STEP 3: Time-Domain Analysis — Mu-Band (8-13 Hz) Power Over Time (ERD)
# =============================================================================
b_mu, a_mu = butter(4, [MU_LOW_HZ, MU_HIGH_HZ], btype="bandpass", fs=FS)
baseline_mask = (TIME_AXIS >= BASELINE_START_SEC) & (TIME_AXIS <= BASELINE_END_SEC)

smooth_samples = int(SMOOTH_WINDOW_SEC * FS)
smooth_kernel = np.ones(smooth_samples) / smooth_samples


def compute_mu_erd_percent(epochs_2d):
    """Return average Mu-band power time course (% change from baseline)."""
    all_powers = []

    for trial in epochs_2d:
        # [Pre-filled from yesterday] TODO 4: Bandpass-filter `trial` to 8-13 Hz using filtfilt(b_mu, a_mu, trial)
        filtered = filtfilt(b_mu, a_mu, trial)

        # TODO 5: Compute instantaneous power by squaring `filtered`
        power = None     # <-- replace None

        all_powers.append(power)

    mean_power = np.mean(all_powers, axis=0)
    smooth_power = np.convolve(mean_power, smooth_kernel, mode="same")

    # TODO 6: Compute `baseline_value` (mean of smooth_power during baseline_mask)
    # and convert `smooth_power` to % change: ((smooth_power - baseline_value) / baseline_value) * 100.0
    baseline_value = None  # <-- replace None
    erd_percent = None     # <-- replace None
    return erd_percent


erd_left_c3 = compute_mu_erd_percent(left_c3)
erd_right_c3 = compute_mu_erd_percent(right_c3)
erd_left_c4 = compute_mu_erd_percent(left_c4)
erd_right_c4 = compute_mu_erd_percent(right_c4)


# --- Plot 1: Time Domain (Mu-Band Power % Change) ---
fig1, axes1 = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
fig1.suptitle("Time Domain: Mu-Band (8-13 Hz) Power — Left vs. Right Hand Imagery", fontsize=13)

axes1[0].plot(TIME_AXIS, erd_left_c3, label="Left Hand", color="#2563eb", linewidth=2)
axes1[0].plot(TIME_AXIS, erd_right_c3, label="Right Hand", color="#ea580c", linewidth=2)
axes1[0].axvline(CUE_TIME_SEC, color="black", linestyle="--", label="Cue (3.0 s)")
axes1[0].axhline(0, color="gray", linestyle=":", linewidth=1)
axes1[0].axvspan(BASELINE_START_SEC, BASELINE_END_SEC, color="gray", alpha=0.12, label="Baseline")
axes1[0].set_title("Electrode C3 (Left Hemisphere)")
axes1[0].set_xlabel("Time from Trial Onset (s)")
axes1[0].set_ylabel("Mu Power Change vs. Baseline (%)")
axes1[0].set_xlim(0.3, 6.7)
axes1[0].grid(True, alpha=0.3)
axes1[0].legend(loc="lower left")

axes1[1].plot(TIME_AXIS, erd_left_c4, label="Left Hand", color="#2563eb", linewidth=2)
axes1[1].plot(TIME_AXIS, erd_right_c4, label="Right Hand", color="#ea580c", linewidth=2)
axes1[1].axvline(CUE_TIME_SEC, color="black", linestyle="--", label="Cue (3.0 s)")
axes1[1].axhline(0, color="gray", linestyle=":", linewidth=1)
axes1[1].axvspan(BASELINE_START_SEC, BASELINE_END_SEC, color="gray", alpha=0.12, label="Baseline")
axes1[1].set_title("Electrode C4 (Right Hemisphere)")
axes1[1].set_xlabel("Time from Trial Onset (s)")
axes1[1].set_xlim(0.3, 6.7)
axes1[1].grid(True, alpha=0.3)
axes1[1].legend(loc="lower left")

plt.tight_layout()


# =============================================================================
# STEP 4: Time-Frequency Analysis — Average Spectrograms (4-35 Hz)
# =============================================================================
def compute_mean_spectrogram_db(epochs_2d):
    """Return (freqs, times, spec_db) averaged over trials and baseline-normalized in dB."""
    spec_list = []

    for trial in epochs_2d:
        # TODO 7: Call scipy's spectrogram(trial, fs=FS, nperseg=250, noverlap=225)
        freqs, times, Sxx = None, None, None  # <-- replace this line
        spec_list.append(Sxx)

    mean_Sxx = np.mean(spec_list, axis=0)

    # TODO 8: Normalize each frequency row to dB relative to its 0.5-2.5 s baseline
    # Hint:
    #   base_time_mask = (times >= BASELINE_START_SEC) & (times <= BASELINE_END_SEC)
    #   baseline_per_freq = np.mean(mean_Sxx[:, base_time_mask], axis=1, keepdims=True)
    #   spec_db = 10.0 * np.log10(mean_Sxx / baseline_per_freq)
    spec_db = None  # <-- replace None

    freq_mask = (freqs >= 4.0) & (freqs <= 35.0)
    return freqs[freq_mask], times, spec_db[freq_mask, :]


freqs, times, spec_left_c3 = compute_mean_spectrogram_db(left_c3)
_, _, spec_right_c3 = compute_mean_spectrogram_db(right_c3)
_, _, spec_left_c4 = compute_mean_spectrogram_db(left_c4)
_, _, spec_right_c4 = compute_mean_spectrogram_db(right_c4)

# TODO 9: Compute the condition difference maps (Left Hand minus Right Hand)
diff_c3 = None  # <-- replace None
diff_c4 = None  # <-- replace None


# --- Plot 2: Spectrograms (Left, Right, and Difference) ---
fig2, axes2 = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
fig2.suptitle("Spectrograms (dB vs. Baseline): Left Hand, Right Hand & Difference", fontsize=13)

panels = [
    (0, 0, spec_left_c3,  "C3 — Left Hand",           3.5),
    (0, 1, spec_right_c3, "C3 — Right Hand",          3.5),
    (0, 2, diff_c3,       "C3 — Diff (Left − Right)", 2.5),
    (1, 0, spec_left_c4,  "C4 — Left Hand",           3.5),
    (1, 1, spec_right_c4, "C4 — Right Hand",          3.5),
    (1, 2, diff_c4,       "C4 — Diff (Left − Right)", 2.5),
]

for row, col, data_2d, title, vlim in panels:
    ax = axes2[row, col]
    im = ax.pcolormesh(
        times, freqs, data_2d,
        shading="gouraud", cmap="RdBu_r", vmin=-vlim, vmax=vlim,
    )
    ax.axvline(CUE_TIME_SEC, color="black", linestyle="--", linewidth=1.2)
    ax.set_title(title)
    if col == 0:
        ax.set_ylabel("Frequency (Hz)")
    if row == 1:
        ax.set_xlabel("Time from Trial Onset (s)")
    cbar = fig2.colorbar(im, ax=ax)
    cbar.set_label("dB")

plt.tight_layout()


# =============================================================================
# STEP 5: Simple Accumulating Single-Trial Classifier (Online Learning Demo)
# =============================================================================
IMAGERY_START_SEC = 3.5
IMAGERY_END_SEC = 6.5
MIN_TRIALS_PER_CLASS = 5

imagery_mask = (TIME_AXIS >= IMAGERY_START_SEC) & (TIME_AXIS <= IMAGERY_END_SEC)


def single_trial_score(epoch_c3, epoch_c4):
    """Compute one direct Mu hemispheric asymmetry score 10*log10(C3/C4) [dB] for a single trial."""
    pow_c3 = filtfilt(b_mu, a_mu, epoch_c3) ** 2
    pow_c4 = filtfilt(b_mu, a_mu, epoch_c4) ** 2

    # TODO 10: Compare C3 vs. C4 Mu power directly during imagery_mask in dB:
    # 10.0 * np.log10(mean_c3 / mean_c4). Why direct comparison instead of
    # dividing by a 2-s baseline? Single-trial baselines are noisy, whereas C3 vs. C4
    # cancels shared background fluctuations while keeping the Step 4 dB math!
    # Hint:
    #   mean_c3 = np.mean(pow_c3[imagery_mask])
    #   mean_c4 = np.mean(pow_c4[imagery_mask])
    #   return 10.0 * np.log10(mean_c3 / mean_c4)
    raise NotImplementedError("Complete TODO 10: compute 10*log10(mean_c3 / mean_c4) asymmetry score")


# Interleave Left and Right trials so events accumulate evenly
all_c3 = []
all_c4 = []
all_labels = []
n_pairs = min(len(left_c3), len(right_c3))
for i in range(n_pairs):
    all_c3.append(left_c3[i])
    all_c4.append(left_c4[i])
    all_labels.append("left_hand")

    all_c3.append(right_c3[i])
    all_c4.append(right_c4[i])
    all_labels.append("right_hand")

seen_left_scores = []
seen_right_scores = []

trial_numbers = []
running_accuracy = []
threshold_history = []
correct_so_far = 0
total_tested = 0

for i in range(len(all_labels)):
    score = single_trial_score(all_c3[i], all_c4[i])
    true_label = all_labels[i]

    if len(seen_left_scores) >= MIN_TRIALS_PER_CLASS and len(seen_right_scores) >= MIN_TRIALS_PER_CLASS:
        mean_left = np.mean(seen_left_scores)
        mean_right = np.mean(seen_right_scores)

        # TODO 11: Set `threshold` halfway between mean_left and mean_right,
        # then predict "left_hand" vs. "right_hand" based on which side `score` falls on.
        threshold = None   # <-- replace None
        predicted = None   # <-- replace None

        total_tested += 1
        if predicted == true_label:
            correct_so_far += 1

        trial_numbers.append(i + 1)
        running_accuracy.append(100.0 * correct_so_far / total_tested)
        threshold_history.append(threshold)

    # Accumulate this trial into our history for future predictions
    if true_label == "left_hand":
        seen_left_scores.append(score)
    else:
        seen_right_scores.append(score)

print(
    f"Accumulating single-trial accuracy: {running_accuracy[-1]:.1f}% "
    f"({correct_so_far}/{total_tested} trials correct; chance = 50.0%)"
)


# --- Plot 3: Accumulating Single-Trial Classifier ---
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4.5))
fig3.suptitle("Step 5: Simple Accumulating Single-Trial Classifier (C3 vs. C4 Mu Asymmetry)", fontsize=13)

axes3[0].plot(trial_numbers, running_accuracy, color="#16a34a", linewidth=2, label="Cumulative Accuracy")
axes3[0].axhline(50.0, color="gray", linestyle="--", label="Chance (50%)")
axes3[0].set_title(f"Running Accuracy (Final: {running_accuracy[-1]:.1f}%)")
axes3[0].set_xlabel("Accumulated Trials Seen")
axes3[0].set_ylabel("Accuracy (%)")
axes3[0].set_ylim(30, 100)
axes3[0].grid(True, alpha=0.3)
axes3[0].legend(loc="lower right")

bins = np.linspace(-10, 6, 33)
axes3[1].hist(seen_left_scores, bins=bins, alpha=0.55, color="#2563eb", label="Left Hand trials")
axes3[1].hist(seen_right_scores, bins=bins, alpha=0.55, color="#ea580c", label="Right Hand trials")
axes3[1].axvline(threshold_history[-1], color="black", linestyle="--", linewidth=2, label="Final Threshold")
axes3[1].set_title("Single-Trial Scores: 10·log10(C3 / C4) [dB]")
axes3[1].set_xlabel("Mu Hemispheric Asymmetry (dB)")
axes3[1].set_ylabel("Number of Trials")
axes3[1].grid(True, alpha=0.3)
axes3[1].legend(loc="upper right")

plt.tight_layout()
plt.show()
