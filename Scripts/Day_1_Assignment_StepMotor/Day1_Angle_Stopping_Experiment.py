"""
Day 1 Angle-Stopping Experiment (Milestone 6) — Bare-Bones Python Script

Before running:
  1. Upload Day1_Arduino_Controller.ino to your Arduino.
  2. CLOSE Arduino IDE's Serial Monitor.
  3. Point the 3D-printed dial straight up (0 degrees).
  4. Set PORT below to match your Arduino COM port.
"""

import csv
import random
import time
import tkinter as tk
import serial

# ==============================================================================
# SECTION 1: Settings
# ==============================================================================
PORT = "COM3"          # <-- Change to your Arduino COM port
BAUD = 115200
NUM_TRIALS = 5
BIN_SIZE_DEG = 3.0     # Each LED blink = 3 degrees of error
MAX_BLINKS = 10        # Never blink more than 10 times
CSV_FILE = "angle_stopping_results.csv"

# Only pick target angles that are multiples of 10 or 45 inside [30, 330]
TARGET_ANGLES = sorted(set(range(45, 331, 45)) | set(range(30, 331, 10)))

# ==============================================================================
# SECTION 2: Talking to Arduino
# ==============================================================================
print(f"Connecting to {PORT}...")
ser = serial.Serial(PORT, BAUD, timeout=8)
time.sleep(2.0)  # Wait for Arduino UNO auto-reset after Serial opens
ser.reset_input_buffer()


def send(cmd):
    """Send one command line to Arduino and return its reply line."""
    ser.write(f"{cmd}\n".encode("ascii"))
    ser.flush()
    return ser.readline().decode("utf-8", errors="ignore").strip()


# Set the starting dial position to 0 degrees
send("ZERO")

# Create the CSV header once at the start
with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(
        ["trial", "target_deg", "stopped_deg", "error_deg", "blinks", "reaction_time_s"]
    )

# Experiment state variables
trial_num = 0
trial_active = False
counting_down = False
trial_busy = False
target_deg = 0.0
start_time = 0.0
errors = []


def play_beep():
    """Play a short cue sound when the trial starts."""
    try:
        import winsound

        winsound.Beep(880, 140)
    except Exception:
        window.bell()


# ==============================================================================
# SECTION 3: Starting a Trial (with 3... 2... 1... Countdown)
# ==============================================================================
def run_countdown(seconds_left):
    """Show a 3... 2... 1... countdown so the user can picture the target angle."""
    global counting_down, trial_active, start_time

    if seconds_left > 0:
        status_label.config(text=f"Get ready... {seconds_left}...")
        window.after(1000, run_countdown, seconds_left - 1)
        return

    counting_down = False
    status_label.config(text="GO! Press SPACEBAR when the pointer reaches the target!")
    window.update()

    play_beep()
    send("START")
    start_time = time.time()
    trial_active = True


def start_trial():
    global trial_num, counting_down, target_deg
    if trial_active or counting_down or trial_busy or trial_num >= NUM_TRIALS:
        return

    trial_num += 1
    target_deg = float(random.choice(TARGET_ANGLES))

    title_label.config(text=f"Trial {trial_num} / {NUM_TRIALS}")
    target_label.config(text=f"Target: {target_deg:.0f}°")
    result_label.config(text="")
    start_button.config(state=tk.DISABLED)

    counting_down = True
    run_countdown(3)


# ==============================================================================
# SECTION 4: Spacebar Start/Stop, Error Calculation & Physical Feedback
# ==============================================================================
def on_spacebar(event):
    global trial_active, trial_busy
    if counting_down or trial_busy:
        return

    # If waiting between trials, Spacebar starts the next trial
    if not trial_active:
        if trial_num < NUM_TRIALS:
            start_trial()
        return

    trial_active = False
    trial_busy = True

    try:
        rt = time.time() - start_time
        reply = send("STOP")  # Arduino replies "ANGLE:<deg>"
        stopped_deg = float(reply.split(":")[1]) if reply.startswith("ANGLE:") else 0.0

        # Wrap-around error in [-180, +180]: negative = early, positive = late
        error_deg = stopped_deg - target_deg
        if error_deg > 180.0:
            error_deg -= 360.0
        elif error_deg < -180.0:
            error_deg += 360.0

        errors.append(abs(error_deg))

        # Green = stopped early (< 0), Red = stopped late (> 0)
        color = "G" if error_deg < 0 else "R"
        side_text = "EARLY (Green)" if error_deg < 0 else "LATE (Red)"
        blinks = min(MAX_BLINKS, int(abs(error_deg) // BIN_SIZE_DEG))

        result_label.config(
            text=f"Stopped: {stopped_deg:.1f}° | Error: {error_deg:+.1f}° ({side_text}, {blinks} blinks)"
        )
        status_label.config(text="Showing LED feedback and moving to true target...")
        window.update()

        if blinks > 0:
            send(f"BLINK:{color}:{blinks}")
            time.sleep(0.35 * blinks)

        send(f"GOTO:{target_deg:.1f}")  # Reveal the true target angle
        time.sleep(1.0)
        send("HOME")                   # Return dial to 0 degrees for next trial

        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [trial_num, f"{target_deg:.1f}", f"{stopped_deg:.1f}", f"{error_deg:.1f}", blinks, f"{rt:.2f}"]
            )

        if trial_num >= NUM_TRIALS:
            mean_abs_err = sum(errors) / len(errors)
            status_label.config(
                text=f"All {NUM_TRIALS} trials done! Mean |error|: {mean_abs_err:.1f}°\nSaved to {CSV_FILE}"
            )
        else:
            status_label.config(
                text="Returned to 0°. Click 'Start Trial' or press SPACEBAR for the next trial."
            )
            start_button.config(state=tk.NORMAL)
    finally:
        trial_busy = False


def on_close():
    try:
        send("HOME")
    except Exception:
        pass
    ser.close()
    window.destroy()


# ==============================================================================
# SECTION 5: Minimal Window
# ==============================================================================
window = tk.Tk()
window.title("Day 1 — Angle-Stopping Experiment")
window.geometry("540x330")

title_label = tk.Label(window, text=f"Ready ({NUM_TRIALS} trials)", font=("Segoe UI", 12))
title_label.pack(pady=(16, 4))

target_label = tk.Label(window, text="Target: ---°", font=("Segoe UI", 28, "bold"))
target_label.pack(pady=10)

status_label = tk.Label(
    window,
    text="1. Make sure dial points straight up (0°).\n2. Click 'Start Trial' or press SPACEBAR to begin.",
    font=("Segoe UI", 11),
)
status_label.pack(pady=8)

start_button = tk.Button(window, text="Start Trial", font=("Segoe UI", 12, "bold"), command=start_trial)
start_button.pack(pady=10)

result_label = tk.Label(window, text="", font=("Consolas", 10))
result_label.pack(pady=8)

window.bind("<space>", on_spacebar)
window.protocol("WM_DELETE_WINDOW", on_close)
window.mainloop()
