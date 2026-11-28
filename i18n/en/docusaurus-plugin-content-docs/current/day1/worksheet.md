---
sidebar_label: "Classwork — Angle-Stopping Experiment"
sidebar_position: 1
draft: false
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
4. **Report physical error** via LEDs: **Green** if you stopped early, **Red** if late (each blink = a fixed error bin), and
5. **Move** to the true target angle to reveal the error, then **return** to `0°` for the next trial.

> 💡 **How to work:**  
> Progress step by step. Any credible source you find online (datasheets/manuals, websites, blogs, YouTube videos, animated GIFs) is welcome, alongside the AI Tutor who will guide you with questions instead of giving away finished solutions. If you get stuck or hit a hardware issue, call the instructor.
>
> You don't need to submit written answers—feel free to jot down notes for yourself.

---

## Roadmap: Breaking the Goal into Small Steps

Let's break this intimidating experiment into manageable pieces:
- **Goal 1:** Identify the component in front of us and wire its power safely.
- **Goal 2:** Understand how to talk to this kind of motor.
- **Goal 3:** Control the motor in real time from Arduino's Serial Monitor (not trivial! Requires thinking differently about timing, ~50 Hz loops).
- **Goal 4:** Control the motor from an external Python script (essentially Serial Monitor with extra steps).
- **Goal 5:** Tie everything together—let Python run 5 complete trials from start to finish!

---

## Milestone 1: Identify Hardware & Supply Power (`~20 min`)

> ⚠️ **STOP RULE:** Wire your circuit **unpowered**. Do **NOT** plug in USB or the external `5V` supply until the instructor inspects your breadboard!

### Step 1.1 — Identify the Hardware on Your Desk (No Names Given Up Front)
1. Inspect the motor and the small driver board attached to it closely. What codes / part numbers are printed on them?
   - Text on the motor: `__________________`
   - Text on the driver board: `__________________`
2. Look those codes up online (any source you like) and find out: what type of motor is this, and what does the driver board do?
3. Recommendation: search YouTube for how this motor type works—there are videos showing its internal motion, which makes it much easier to understand.

### Step 1.2 — Map Motor, Driver, and LED Pins
1. Look at the pins on the driver board and breadboard:
   - Which pins on the driver board are for **power** (`+` / `-`)?
   - Which pins are for **control signals** from Arduino (`IN1–IN4`)?
2. Check the two LEDs (green and red):
   - Which leg is `+` (anode, the ________ leg) and where does it go?
   - Which leg is `-` (cathode, the ________ leg) and where does it go?
   - The LEDs drop ~2V. Explain (to your group): why must each LED have a resistor in series?

### Step 1.3 — Current & Voltage Budget: Can Arduino Power the Motor?
1. Check the voltage (`V`) and safe maximum current (`mA`) an Arduino UNO digital pin and USB port can supply.
2. From the motor specs you found: what voltage (`V`) does it run at, and how much current (`mA`) does it draw? Note that a motor can draw current **spikes** while stepping, above its idle current.
3. Sum the current draw of **all** components (`Arduino + 2 LEDs + motor + stepping current spikes`). For now, no need to commit to an exact circuit layout—just add up the current budget.
   - Can Arduino / USB safely power everything alone, or do we need a separate external `5V` supply for the motor?

### Step 1.4 — Resistor Math & Unpowered Wiring
1. Calculate the resistor for each LED using Ohm's Law:  
   `R_calc = (V_supply - V_LED) / I_target`  
   *(Assume `V_supply = 5 V`, LED drop `V_LED ≈ 2.0 V`, safe current `I_target ≈ 10–15 mA`.)*
   - Your calculated value: `_______ Ω` → pick the closest resistor **rounding up** (higher resistance than `R_calc`, closest available). Your kit already includes the right resistor—before decoding it by color bands, circle which value you'd pick from Uri's kit list:

     | 1 | 10 | 20 | 33 | 47 | 51 | 68 | 75 | 82 | 91 | 100 | 200 | 220 | 330 | 470 | 510 | 680 | 750 | 820 | 910 | 1K | 10K | 20K | 33K | 47K | 51K | 68K | 75K | 82K | 91K | 100K | 200K | 220K | 330K | 470K | 510K | 680K | 750K | 820K | 910K | 1M |

> 💡 **Tip:** There is a formulas cheatsheet and interactive 5-band resistor decoder [on the course website](https://urikorisky.github.io/BIU_BCI_Workshop_2026_StudentResources/en/cheatsheet/electricity-and-resistors).

   - Verify the quarter-watt heat limit: `P = V_R × I = _______ W` (must be `≤ 0.25 W`).
2. Wire the LEDs and driver on the breadboard **with no power connected**. Try figuring out the connections first before reading the pin map below:
   - Green LED ("Early") to pin **`D4`** (through a resistor); Red LED ("Late") to pin **`D5`** (through a resistor).
   - Driver signals `IN1–IN4` to Arduino pins **`D8–D11`**.
   - External `+5V` supply wire will connect **only** to the driver board's `+5V` header (never to Arduino's `5V` pin!).
3. **Mandatory Wiring Rule — Common Ground:**  
   Connect Arduino `GND`, external `5V` `-` (`GND`), driver `-` (`GND`), and both LED short legs (`-`) to the **exact same breadboard `GND` rail** so every device shares the same `0V` reference and control signals have a return path.

- [ ] **Milestone 1 Checkpoint:** Everything wired **unpowered** (`D4`, `D5`, `D8–D11`, Common GND) ← **Instructor sign-off before power!**

---

## Milestone 2: Understand How to Talk to the Motor (`~15 min`)

> 💡 **Any source is welcome!** Check datasheets, blogs, YouTube explainers, or animated GIFs showing the motor from the inside.

### Step 2.1 — Internal Construction & Why 4 Wires?
1. Look up a cutaway animation / GIF of your motor. What is inside (rotor and coils)? (Can't find one? Watch [this short clip](https://www.youtube.com/shorts/60TrQlRFAdY).)
2. The SG90 servo from this morning used **1** PWM wire. Why does this motor's driver take **4** input wires (`IN1–IN4`)?
3. When it runs later, there are 4 small LEDs (`A, B, C, D`) on the driver board. Predict what they will show.

### Step 2.2 — Signal Type, Stepping Modes & Gearbox
1. What kind of signals do we send on `D8–D11` (servo angle PWM pulses, or a sequence of `HIGH/LOW` coil signals)?
2. What does a single step signal do?
3. Look up the difference between **Full-step** and **Half-step** modes.
4. The motor has an internal reduction gearbox (`~64:1`). Find how many steps make **one full `360°` rotation** of the output shaft in each mode:
   - Full-step: `_______` steps/rev.
   - Half-step (smoother & more precise — recommended!): `_______` steps/rev.

- [ ] **Milestone 2 Complete:** Understand why 4 coil wires are used, what LEDs `A–D` show, and Full-step vs. Half-step (`~4076` steps/rev).

---

## Milestone 3: First Motion, Target Angle & Parallel Timing (`~20 min`)

Working directly with the exact bit sequences and coil timing on step motors can get frustrating fast. Instead of doing that manually, we will install an Arduino **library**.

**Libraries** in Arduino (which uses C++) work just like **packages** in Python: separate reusable code modules containing ready-made functions and objects. Even though the library drives the motor for us, seeing *how* it works gives great insight into microcontroller timing.

### Step 3.1 — Install the Library & Run Example 1 (`Example_1_SteppingSlow.ino`)
1. Install **`AccelStepper`** in Arduino IDE:
   - Press `Ctrl+Shift+I`
   - Search `AccelStepper`
   - Click `Install`
2. Open: `\Scripts\Day_1_Assignment_StepMotor\Example_1_SteppingSlow\Example_1_SteppingSlow.ino`
3. Upload and run it. Rest a finger gently on the motor body—feel the faint ticking? Each tick is one half-step.
4. Watch the blinking pattern on the `A–D` LEDs. What is it showing?
5. Notice `loop()`: we no longer use `delay()`, and instead check `millis()`. How does that change how Arduino behaves inside `loop()`?
6. Try raising the motor speed to `500`.
7. Pay close attention to the command called after 30 seconds (`stepper.disableOutputs()`). **It is critical**: steppers continue drawing current even when stationary, which heats up the coils. Disabling outputs cuts coil current while idle.
8. The script defines how many half-steps make a full rotation (`4076`). How many half-steps are needed for `90°`?

### Step 3.2 — Moving to a Specific Angle (`Example_2_moveTo.ino`)
1. Stepping at a fixed speed is inconvenient if we want to hit a specific angle manually by timing it. `AccelStepper` gives us a cleaner way.
2. Gently press the 3D-printed pointer dial onto the motor's brass shaft (leave `~1–2 mm` clearance above the motor body).
3. Open `\Scripts\Day_1_Assignment_StepMotor\Example_2_moveTo\Example_2_moveTo.ino` and upload it.
4. Which command tells the motor how many steps to move to?
5. How many degrees did we command it to turn?
6. What condition inside `loop()` decides when to keep stepping vs. stop?

### Step 3.3 — Moving the Motor While Blinking an LED (`Example_3_MoveAndBlink.ino`)
To keep the motor stepping smoothly, we must call `stepper.run()` on every pass of `loop()`. Now we want the Green LED (`D4`) to blink at a steady rhythm (0.5 s ON, 0.5 s OFF) **at the same time** without interrupting motion.
1. Why can't we just add `delay(500)` inside `loop()`?
2. Open `\Scripts\Day_1_Assignment_StepMotor\Example_3_MoveAndBlink\Example_3_MoveAndBlink.ino`.
   - **Notice:** The **only** difference between this script and `Example_2_moveTo.ino` is the non-blocking `millis() - lastBlinkTime >= 500` check at the bottom of `loop()`. It still uses **only** `setup()` and `loop()`.
3. Upload it and confirm the dial moves `180°` while the Green LED blinks steadily with zero stuttering.

- [ ] **Milestone 3 Complete:** Dial moves smoothly to target angle while the Green LED blinks concurrently, and coils disable when stopped.

---

## Milestone 4: Real-Time Serial Control — Flags, Functions & Parameters (`~30 min`)

### Step 4.1 — `START` and `STOP` from Serial Monitor (`Example_4_SerialStartStop.ino`)
Until now, the sketch ran one fixed motion. To stop the pointer live during a trial, `loop()` needs to listen for commands from your computer *while* stepping.
1. Open `\Scripts\Day_1_Assignment_StepMotor\Example_4_SerialStartStop\Example_4_SerialStartStop.ino` (still only `setup()` and `loop()`!).
2. Upload it, open **Serial Monitor**, and make sure the bottom dropdowns are set to **`115200 baud`** and **`Newline`**.
3. Type `START` and watch the dial spin continuously; type `STOP` and see it stop immediately.
4. Look closely at `loop()`: how does `if (inputText == "START")` toggle `isSpinning`, and notice how long the `if / else if` block inside `loop()` is already getting with just two commands!

### Step 4.2 — Moving Code into Helper Functions & Keeping `loop()` Tiny (`Example_5_FunctionsAndFlags.ino`)
Putting every command, blink timer, and motor move directly inside `loop()` quickly turns into slow, unreadable spaghetti.  
**Core rule:** Keep `loop()` **as short and fast as possible**—just checking **flags** and calling small helper functions defined above `setup()`!
1. Open `\Scripts\Day_1_Assignment_StepMotor\Example_5_FunctionsAndFlags\Example_5_FunctionsAndFlags.ino`.
2. Notice how Serial command parsing moved into its own function `void handleCommand(String cmd)`:
   - `loop()` only reads Serial chars, passes complete lines to `handleCommand(...)`, and checks flags (`if (isSpinning)`).
   - Deciding which flag to toggle happens inside `handleCommand(...)`.
3. **Your Turn (`YOUR TURN`):**
   - Inside `handleCommand`, add `else if (cmd == "BLINK")` to toggle `isBlinking` (`isBlinking = !isBlinking;`).
   - Write your own `void updateBlink()` function using the `millis() - lastBlinkTime >= 500` pattern from Step 3.3, and uncomment `if (isBlinking) { updateBlink(); }` inside `loop()`.
   - Upload and verify in Serial Monitor that `START`, `STOP`, and `BLINK` work together cleanly!

### Step 4.3 — Parsing Angle Parameters & Final Arduino Sketch (`Day1_Arduino_Controller.ino`)
Simple commands like `START` or `STOP` just flip a flag. What about `GOTO:135` or `BLINK:G:4`, which include a **number/color parameter**?
1. Why isn't a plain `if (cmd == ...)` enough?  
   - In Arduino, `cmd.startsWith("GOTO:")` and `cmd.substring(5).toFloat()` extract the numeric angle from the command text.
2. Open and upload the final bare-bones Arduino controller: `\Scripts\Day_1_Assignment_StepMotor\Day1_Arduino_Controller\Day1_Arduino_Controller.ino`  
   *(Notice it keeps the exact stripped-down style of Examples 1–5: a tiny `loop()` and just two helper functions, `handleCommand()` and `updateBlink()`. If your dial spins counter-clockwise on `START`, change `DIRECTION = 1` to `-1` at the top.)*
3. Test every command manually in **Serial Monitor** (`115200`, `Newline`):
   - `ZERO` → sets current angle as `0°` (`OK:ZERO`)
   - `START` → spins continuously
   - `STOP` → stops immediately and prints `ANGLE:<deg>`
   - `BLINK:G:3` / `BLINK:R:2` → blinks Green / Red LED
   - `GOTO:90` → moves to `90°`
   - `HOME` → returns to `0°`

- [ ] **Milestone 4 Complete:** `Day1_Arduino_Controller.ino` uploaded and every Serial command responds smoothly.

---

## Milestone 5: Automated Control from Python (`~15 min`)

> ⚠️ **COM Port Rule:** **Close Arduino IDE's Serial Monitor** before running Python—only one program can use a COM port at a time!

Python simply sends the exact same text commands you just typed manually—automated from code.
1. Open the ready-made script: `\Scripts\Day_1_Assignment_StepMotor\Day1_Python_Test.py`
2. Change `PORT = "COM3"` at the top to match your Arduino's COM port.
3. Run it (`python Day1_Python_Test.py`) and watch it step through every command one by one:  
   `ZERO` → `START` (2 s) → `STOP` (prints `ANGLE:...`) → `BLINK:G:3` → `BLINK:R:2` → `GOTO:180` → `HOME`.
4. **Quick check:**
   - Why does the script call `time.sleep(2.0)` right after `serial.Serial(...)`?
   - Trace the lines in `Day1_Python_Test.py`: which Python line triggers which action on the Arduino, and what comes back?

- [ ] **Milestone 5 Complete:** Python runs the full command test sequence cleanly.

---

## Milestone 6: Running the Full Experiment in Python (`~20 min`)

> 💡 **Important:** This workshop is **not** a Python programming course. We provide the complete experiment script—kept bare-bones and heavily documented—so you can focus on experimental logic and the physical hardware loop.

Open: `\Scripts\Day_1_Assignment_StepMotor\Day1_Angle_Stopping_Experiment.py`

### Code Walkthrough (How It Works in 5 Sections)
1. **Section 1 — Settings:** Sets `PORT`, `NUM_TRIALS = 5`, `BIN_SIZE_DEG = 3.0` (one blink per `3°` of error), and `MAX_BLINKS = 10`.
2. **Section 2 — Talking to Arduino (`send(cmd)`):** Opens Serial, waits `2 s` for reset, and sends `ZERO` with the dial pointing straight up (`0°`).
3. **Section 3 — Starting a Trial (`start_trial()`):** Picks a random target in **`30°–330°`**, shows it on screen, plays a start beep, sends `START`, and records `start_time`.
4. **Section 4 — Spacebar Stop & Physical Feedback (`on_spacebar()`):** Pressing `Spacebar` sends `STOP`, reads `ANGLE:<deg>`, and computes `error_deg = stopped_deg - target_deg`:
   - Negative (`< 0`, **Early**) → picks **Green (`G`)**;
   - Positive (`> 0`, **Late**) → picks **Red (`R`)**;
   - Sends `BLINK`, moves to `GOTO:<target>` to reveal the true angle, returns `HOME` (`0°`), and appends the trial to `angle_stopping_results.csv`.
5. **Section 5 — Minimal Window (`tkinter`):** Displays trial count, large target angle, start button, status text, and binds `<space>` to `on_spacebar`.

### Quick Questions & 5-Trial Run
1. With no angle sensor on the motor, how does the code make sure Trial 1 starts at `0°`? Why sample targets only in `30°–330°`?
2. If Target = `120°` and you stopped at `131°`: what is `error_deg`, which LED blinks, and how many times (`3°` bins)? Why cap `MAX_BLINKS` at `10`?
3. Update `PORT`, close Serial Monitor, align the dial straight up (`0°`), and run **5 trials** (`python Day1_Angle_Stopping_Experiment.py`).

- [ ] **Final Sign-Off:** 5 consecutive trials run cleanly, LED feedback and `0°` return stay accurate, and `angle_stopping_results.csv` is saved.
