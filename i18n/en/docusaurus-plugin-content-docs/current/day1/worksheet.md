---
sidebar_label: "Classwork — Angle-Stopping Experiment"
sidebar_position: 1
unlisted: true
slug: /day1/worksheet
---

# Day 1 Classwork: The Physical Angle-Stopping Experiment

> **Course:** Introduction to Brain-Computer Interface (BCI) Workshop (Bar-Ilan University)  
> **Hardware Rule:** Do **not** connect USB or external power until the instructor checks and approves Milestone 1!

---

## Overarching Goal

By the end of this exercise, your setup will run a complete physical timing and motor-response experiment:
1. Display a target angle and play a start cue beep,
2. **Spin** a 3D-printed pointer dial continuously,
3. **Stop immediately** when the participant presses `Spacebar`,
4. **Report physical error** via LEDs: **Green** if stopped early, **Red** if late (each blink = a fixed error bin), and
5. **Move** to the true target angle to reveal the error, then **return** to `0°` for the next trial.

> 💡 **How to work:**  
> Progress step by step. Any credible source you find online (datasheets, manuals, websites, blogs, YouTube videos, animated GIFs) is welcome, alongside the AI Tutor who will guide you with questions instead of dumping full answers. If you get stuck or suspect a hardware issue, call the instructor.
>
> You don't need to submit written answers here—feel free to jot down notes for yourself.

---

## Milestone 1: Identify Hardware & Supply Power (`~20 min`)

> ⚠️ **STOP RULE:** Wire your circuit **unpowered**. Do **NOT** plug in USB or the external `5V` supply until the instructor inspects your breadboard!

### Step 1.1 — Identify the Hardware on Your Desk (No Specs Given Up Front)
1. Inspect the markings/part numbers printed on your motor and the small driver board attached to it:
   - Text on the motor: `__________________`
   - Text on the driver board: `__________________`
2. Look up those codes online (any source) to identify what kind of motor this is and what the driver board does.
3. Tip: Search YouTube for how this motor type works—there are animations showing its internal parts moving, which helps build intuition.

### Step 1.2 — Map Motor, Driver, and LED Pins
1. Inspect the pins on the driver board and breadboard:
   - Which pins on the driver board are for **power** (`+` / `-`)?
   - Which pins are for **control signals** from Arduino (`IN1–IN4`)?
2. Inspect the two LEDs (green and red):
   - Which leg is `+` (anode, the ________ leg) and where does it connect?
   - Which leg is `-` (cathode, the ________ leg) and where does it connect?
   - The LEDs need ~2V. Explain (within your group): why must each LED have a resistor in series?

### Step 1.3 — Current & Voltage Budget: Can Arduino Power the Motor?
1. Check the voltage (`V`) and safe maximum current (`mA`) an Arduino UNO digital pin and USB port can provide.
2. From the motor datasheet/specs you found: what voltage (`V`) and current (`mA`) does it require? Note that the motor can draw current **spikes** while stepping, above its static idle draw.
3. Sum the current of **all** components in the circuit (`Arduino + 2 LEDs + motor + stepping current spikes`). (No need to commit to a specific circuit layout yet—just add up the current budget.)
   - Can Arduino / USB safely power everything alone, or is a separate external `5V` supply needed for the motor?

### Step 1.4 — Resistor Math & Unpowered Wiring
1. Calculate the resistor for each LED using Ohm's Law:  
   `R_calc = (V_supply - V_LED) / I_target`  
   *(Assume `V_supply = 5 V`, LED voltage drop `V_LED ≈ 2.0 V`, safe current `I_target ≈ 10–15 mA`.)*
   - Calculated resistor value: `_______ Ω` → pick the closest available value **rounding up** (higher resistance than calculated, closest to `R_calc`).
   - Check the quarter-watt power limit: `P = V_R × I = _______ W` (must be `≤ 0.25 W`).
2. Wire the LEDs and driver on the breadboard **with no power connected**. Try working out the layout yourselves first before reading the pin map below:
   - Green LED ("Early") to pin **`D4`** (via resistor); Red LED ("Late") to pin **`D5`** (via resistor).
   - Driver inputs `IN1–IN4` to Arduino pins **`D8–D11`**.
   - Later, connect external `+5V` **only** to the driver board's `+5V` header (never to Arduino's `5V` pin!).
3. **Mandatory Wiring Rule — Common Ground:**  
   Connect Arduino `GND`, external `5V` supply `-` (`GND`), driver `-` (`GND`), and both LED short legs (`-`) to the **exact same breadboard `GND` rail** so all devices share a `0 V` reference and control signals have a return path.

- [ ] **Milestone 1 Checkpoint:** Everything wired **unpowered** (`D4`, `D5`, `D8–D11`, Common GND) ← **Instructor sign-off before power!**

---

## Milestone 2: Understand the Motor Control Scheme (`~15 min`)

> 💡 **Any source is welcome!** Check datasheets, blogs, YouTube explainers, or internal GIF animations.

### Step 2.1 — Internal Construction & Why 4 Wires?
1. Look up a cutaway animation / GIF of your motor. What is inside (rotor and coils)?
2. The SG90 servo from earlier used **1** PWM wire. Why does this driver take **4** input wires (`IN1–IN4`)?
3. When energized later, the driver board has 4 small LEDs (`A, B, C, D`). What do they show in real time?

### Step 2.2 — Signal Type, Stepping Modes, and Internal Gearbox
1. What kind of signals do we send from `D8–D11` (servo angle PWM pulses, or sequential `HIGH/LOW` coil patterns)? What happens if we switch too fast?
2. Look up **Full-step** vs. **Half-step** modes.
3. The motor has an internal reduction gearbox (`~64:1`). How many steps equal **one full `360°` turn** of the output shaft in each mode?
   - Full-step: `_______` steps/rev.
   - Half-step (smoother & more precise — recommended!): `_______` steps/rev.

### Step 2.3 — Library Choice & Pin-Order Trap
1. Why is **`AccelStepper`** preferred over raw `delay()` loops or the basic `Stepper` library for smooth, responsive `5V` stepping?
2. Install `AccelStepper` in Arduino IDE (`Ctrl+Shift+I` → search `AccelStepper` → Install).
3. Check the motor's coil firing sequence (`1-3-2-4`). With `IN1–IN4` wired to `D8, D9, D10, D11`, in what **order** must you pass those 4 pins to `AccelStepper(AccelStepper::HALF4WIRE, ___, ___, ___, ___)`?

- [ ] **Milestone 2 Complete:** Coil action understood, `4076` half-steps/rev, pin order (`8, 10, 9, 11`).

---

## Milestone 3: Test Command & Calibration (`~15 min`)

### Step 3.1 — Designing a Falsifiable Check (Null Hypothesis)
1. How will you know your motor command truly worked?
2. State your **null hypothesis (`H0`)** and the physical limitations of judging motion by eye. *(Why is a `1°` test weak while `90° → 180° → 360° → 0°` clearly falsifies or confirms calibration?)*

### Step 3.2 — Angle Math & Attaching the Dial
1. Write the formula converting target angle `θ` (degrees) to steps:  
   `steps = round((θ / 360.0) × _______)`
   - Calculate: `90° = _____` | `180° = _____` | `360° = _____` steps.
2. Gently press the 3D-printed pointer dial onto the brass shaft (`~1–2 mm` clearance above the motor body).

### Step 3.3 — Running Calibration on Arduino
1. Upload a short test sketch that blinks both LEDs and steps: **`0° → 90° → 180° → 360° → 0°`**.
2. Check direction: do positive steps spin **clockwise**? If reversed, how do you flip direction in code without rewiring?
3. **Important Rule (Coil Cooling):** Unlike a servo, a stepper keeps current flowing through its coils even when stopped and heats up. **Always call `stepper.disableOutputs()`** whenever idle/stopped, and keep `setMaxSpeed` at **`≤ 1000`** half-steps/s on `5V`.

- [ ] **Milestone 3 Complete:** Dial turns smoothly, stops accurately at `90° / 180° / 360°`, and returns cleanly to `0°`.

---

## Milestone 4: Real-Time Commands via Serial Monitor (`~15 min`)

### Step 4.1 — How Arduino Runs (`loop()` as State Toggles)
1. Arduino runs only one function continuously: **`loop()`**, which calls your helper functions. To react instantaneously, each pass of `loop()` must stay tiny and act like a list of **state toggles** (`isSpinning`, `isBlinking`).
2. Plan your protocol at **`115200` baud** (`\n`-terminated):
   - Parameter-less toggles: `ZERO` (sets `0°`), `START` (starts spinning), `STOP` (stops immediately and prints `ANGLE:<deg>`), `HOME` (returns to `0°`).
   - **Parameterized** commands: `GOTO:<deg>` and `BLINK:<G|R>:<n>`. Why isn't a simple toggle function enough for these, requiring string argument parsing?

### Step 4.2 — Non-Blocking Timing: `(millis() - lastTimestamp)` vs. `delay()`
1. What happens to `stepper.runSpeed()` or incoming `STOP` commands if you blink an LED with `delay(150)` or read Serial with `Serial.readStringUntil('\n')` while spinning?
2. **The Non-Blocking Pattern:** Store a timestamp (`lastTimestamp = millis()`) and check elapsed time on each pass of `loop()`:  
   `if (millis() - lastTimestamp >= interval) { ... }`  
   Implement non-blocking serial character reading, non-blocking LED blinking, and instant `STOP` (`stepper.setCurrentPosition(stepper.currentPosition())`).
3. Verify all commands manually in Arduino IDE **Serial Monitor** (`Newline` line ending!).

- [ ] **Milestone 4 Complete:** `ZERO`, `START`, `STOP`, `GOTO`, `HOME`, and `BLINK` all work smoothly from Serial Monitor.

---

## Milestone 5: Automated Control from Python (`~20 min`)

> ⚠️ **COM Port Rule:** **Close the Arduino IDE Serial Monitor** before running Python—only one program can open a COM port at a time!

### Step 5.1 — Opening Serial & Reset Handshake
1. Why must Python wait `~2 s` (`time.sleep(2.0)`) right after `serial.Serial(...)` before sending its first command?
2. How does Python send newline-terminated commands (`f"{cmd}\n".encode("ascii")`) and read replies (`ser.readline().decode().strip()`)?

### Step 5.2 — Writing a `pyserial` Verification Script
Write a short Python script at `115200` baud that executes:  
`ZERO` → `START` → wait `1.5 s` → `STOP` (prints returned `ANGLE:<deg>`) → `BLINK:G:2` → `GOTO:180` → `HOME`.

- [ ] **Milestone 5 Complete:** Python reliably controls the motor/LEDs and reads back angles.

---

## Milestone 6: Building the Full Experiment in Python (`~35 min`)

### Step 6.1 — Guardrails & Error Math
1. With no angle encoder, how do we guarantee Trial 1 starts cleanly at `0°`?
2. Why sample random targets in **`30°–330°`** instead of `0°–360°`?
3. Let `delta = stopped_deg - target_deg` (handling `0°/360°` wrap-around):
   - If `delta < 0` (**Early**): which LED blinks? (`________`)
   - If `delta > 0` (**Late**): which LED blinks? (`________`)
   - Using **`3°` error bins** (`n_blinks = int(abs(delta) // 3)`): if Target = `120°` and you stopped at `131°`, what is `delta`, which color blinks, and how many blinks? Why cap max blinks (e.g., at `10`)?

### Step 6.2 — Full Single Trial & Trial Loop
Build a Python script (`tkinter` + start sound cue + `Spacebar` listener) running:
1. Manual `0°` alignment and `ZERO`.
2. Show random target (`30°–330°`) + sound cue + send `START`.
3. `Spacebar` immediately sends `STOP` and reads `ANGLE:<deg>`.
4. Compute `delta` and send `BLINK:<G|R>:<n>`.
5. Send `GOTO:<target>` (reveals true target angle) → brief pause → `HOME` back to `0°`.
6. *(Optional bonus: log `trial, target_deg, stopped_deg, error_deg, reaction_time_s` to `.csv`.)*

- [ ] **Final Sign-Off:** 5+ consecutive trials run cleanly without losing `0°` or locking up.
