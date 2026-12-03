# MindPilot — BCI Control Hub

A modular brain/body–computer interface that plugs straight into the **BCI Workshop 2026** hardware and scripts:

```
 SOURCE                         DECODER                  CONTROL                  OUTPUTS
 ─────────────────────────      ────────────────────     ───────────────────      ───────────────────────────
 OpenBCI Ganglion (LSL)   ─┐    blink / double-blink     calibrate (rest/action)  Servo  (Servo_From_Serial_Demo)
 Arduino ECG/EMG (LSL)    ─┼──► jaw clench (EMG)    ──►  normalise 0..1     ──►   Stepper (Day1_Arduino_Controller)
 Neuro/Biofeedback Studio ─┤    alpha relaxation         smooth + hysteresis      LSL  (MindPilotControl/Events)
 Built-in simulator       ─┘    engagement, EMG, HR      ON/OFF events            Corridor Flight game + CSV log
```

No new Arduino code is needed — the outputs speak the exact serial protocol of sketches already in `Scripts/`.

---

## Quick start (no hardware)

```bash
cd Scripts
python mind_pilot.py
```

Pick **Simulator: Ganglion EEG**, press **Start**, then press `B` (blink), `D` (double blink) or hold `SPACE` (jaw clench). Open the **Corridor Flight** tab and fly.

Or in the terminal, with the simulator acting out a 30-second demo by itself:

```bash
python mind_pilot.py --headless --source sim:ganglion --decoder blink --autopilot
```

Dependencies are the workshop ones (`install_workshop_packages.py`): `numpy scipy PyQt6 pyqtgraph pylsl pyserial`.

---

## With the real hardware

### A. OpenBCI Ganglion (EEG, forehead)
1. Follow the course Ganglion manual: electrodes on the forehead (purple → `+2`, red → `+4`), REF/GND on the earlobes, check the FFT (50 Hz peak + 1/f slope).
2. OpenBCI GUI → **Networking** → **LSL** → Stream 1 = `TimeSeriesRaw` → **Start LSL Stream**.
3. In MindPilot: **Refresh** → choose the `obci_eeg…` stream. Channels **2 & 4** are pre-selected (course wiring).
4. Choose a decoder → **Calibrate** → connect an output.

```bash
python mind_pilot.py --headless --source obci --channels 2,4 --decoder jaw_clench --calibrate --servo COM5 --servo-mode toggle
```

### B. Arduino + AD8232 / Olimex (ECG or EMG)
1. Upload `ECG_AD8232_250Hz` or `Olimex_EKG_EMG_LSL` (250 Hz, 115200 baud).
2. Run `serial_to_lsl.py` (or `serial_to_lsl.exe`) → stream `ArduinoBioSignals`.
3. MindPilot → choose that stream → decoder **heart_rate** (ECG) or **emg_envelope** (EMG on the forearm).

> One USB port can't be read by two programs. Use **one Arduino for sensing** and a **second Arduino for the servo/stepper**.

### C. Drive things from the Studios
Run `neurofeedback_studio.py` or `biofeedback_studio.py`, then in MindPilot pick the `NeurofeedbackControl` / `BiofeedbackControl` stream with decoder **direct**. Tick *“Also listen to … Studio events”* to forward their blink/EMG artifact events.

---

## Decoders — what actually works from the course montage

| Decoder | Hardware | User action | Output | Reliability |
|---|---|---|---|---|
| `jaw_clench` | Ganglion (forehead) | clench teeth | ON/OFF + 0–1 | ★★★ the most reliable switch |
| `blink` | Ganglion (forehead) | double-blink | `DOUBLE_BLINK` “click” | ★★★ (single blinks: many false positives) |
| `alpha_relax` | Ganglion (forehead) | close eyes, relax | 0–1 | ★★ slow (≈2 s), needs calibration |
| `engagement` | Ganglion (forehead) | mental arithmetic | 0–1 | ★ noisy (EMG leaks into beta) |
| `emg_envelope` | Arduino + Olimex | squeeze fist | proportional 0–1 | ★★★ |
| `heart_rate` | Arduino + AD8232 | breathe / exercise | BPM, `HEARTBEAT` | ★★★ (slow control) |
| `direct` | Studio control stream | — | passes 0–1 through | depends on Studio |

**Honest limitation:** two forehead electrodes can't see the motor cortex. Mu-suppression / motor imagery (C3/C4) is *not* possible live with this montage — use the prerecorded BNCI 2b dataset for that. Blinks and jaw clench are EOG/EMG (“hybrid BCI”), not cortical signals. Say so in your report; it's the correct framing.

---

## Calibration
**Calibrate** records 8 s of *rest* and 8 s of *action* (on-screen prompts), then sets
`0 = median(rest)` and `1 = median(action)` and reports **Cohen's d** between the two:

| d | Quality | Meaning |
|---|---|---|
| ≥ 2 | excellent | clean on/off control |
| 1–2 | good | usable, tune thresholds |
| 0.5–1 | weak | check electrodes, exaggerate the action |
| < 0.5 | poor | the calibration is rejected |

Outputs are frozen during calibration and for 1 s afterwards, so a servo doesn't twitch. Save/Load keeps the calibration between sessions.
Before calibration: heart rate uses 60–100 BPM, `direct` uses 0–1, and everything else uses a conservative adaptive range. That range needs about 2 s of baseline and resists noise, so it won't flicker, but it reacts less than a calibrated range.

## Outputs
| Output | Arduino sketch | Behaviour |
|---|---|---|
| Servo `continuous` | `Servo_From_Serial_Demo` | angle follows the 0–1 value |
| Servo `toggle` | same | each trigger flips 0°↔180° (gripper) |
| Servo `pulse` | same | each trigger → 180° for 0.6 s (press a button) |
| Stepper dial | `Day1_Arduino_Controller` | `GOTO:<0–180°>` + green LED blink per trigger |
| LSL | — | `MindPilotControl` (value, active) + `MindPilotEvents` markers → LabRecorder / your code |

**Trigger events** = `DOUBLE_BLINK` or any `*_ON` (e.g. `CLENCH_ON`). Port `loop://` tests the protocol without an Arduino.

## Corridor Flight (game = evaluation)
The ship's height = your control value. The game measures:
- **On-target %** — continuous tracking accuracy
- **Hits / misses** — trigger within 2.5 s of a beacon
- **False alarms / min** — triggers when nothing was asked (the Midas-touch problem)

Run it for 3 minutes with each decoder, and those numbers become your results table.

## Project layout
```
mind_pilot.py            launcher (GUI / --headless)
mind_pilot/
  sources.py             LSL + simulator (+ Studio marker listener)
  dsp.py                 causal streaming filters, ring buffer, Welch band power
  decoders.py            Blink, JawClench, AlphaRelax, Engagement, EmgEnvelope, HeartRate, Direct
  control.py             calibration (Cohen's d), normalisation, smoothing, hysteresis
  actuators.py           Servo, Stepper, LSL outlet, Console
  engine.py              BciPipeline (UI-agnostic loop) + CSV SessionLogger
  game.py                Corridor Flight
  gui.py                 PyQt6 / pyqtgraph window
  tests/                 pytest suite (no hardware needed)
```

**Add your own decoder:** subclass `Decoder`, implement `process(chunk) -> DecoderOutput(feature, events)`, and add it to `DECODERS`. The GUI, calibration, actuators and game pick it up automatically.

```bash
python -m pytest mind_pilot/tests -q      # run from Scripts/
```

---

## בעברית — התחלה מהירה

**MindPilot** הוא ממשק מוח/גוף–מחשב שמתחבר ישירות לציוד ולסקריפטים של הסדנה.

1. **בלי ציוד:** `python mind_pilot.py` ← בוחרים *Simulator: Ganglion* ← Start. מקש `B` = מצמוץ, `D` = מצמוץ כפול, החזקת רווח = כיווץ לסת.
2. **עם Ganglion:** OpenBCI GUI ← Networking ← LSL ← `TimeSeriesRaw` ← Start LSL Stream. ב-MindPilot לוחצים Refresh ובוחרים את `obci_eeg`. ערוצים 2 ו-4 מסומנים אוטומטית לפי החיווט של הקורס.
3. **כיול:** כפתור *Calibrate*: 8 שניות מנוחה ו-8 שניות פעולה. מתקבל מדד הפרדה (Cohen's d). מתחת ל-0.5 הכיול נדחה. בודקים את האלקטרודות ומנסים שוב.
4. **סרוו:** מעלים לארדואינו את `Servo_From_Serial_Demo`, **סוגרים את ה-Serial Monitor**, בוחרים פורט ← Connect servo. במצב `toggle`, כיווץ לסת או מצמוץ כפול פותחים/סוגרים "צבת".
5. **משחק:** בלשונית *Corridor Flight* מקבלים אחוז זמן במסלול, פגיעות והתראות שווא לדקה. אלה המספרים לדו"ח הפרויקט.

> **חשוב:** שתי אלקטרודות במצח לא קולטות את קליפת המוח המוטורית, ולכן דמיון תנועה (mu) לא יעבוד בזמן אמת עם המונטאז' הזה. מצמוצים וכיווץ לסת הם אותות EOG/EMG (BCI היברידי). כדאי לכתוב את זה במפורש בדו"ח.
