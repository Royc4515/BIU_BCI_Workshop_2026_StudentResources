/*
 * Example 5: Moving logic into helper functions & keeping loop() short
 *
 * Incremental over Example 4:
 *   - Instead of stuffing long if/else chains inside loop(), we move command
 *     parsing into handleCommand(String cmd).
 *   - Now loop() stays super short: read chars, check flags, call helpers!
 *
 * YOUR TURN (Step 4.2):
 *   1. Add an else if (cmd == "BLINK") inside handleCommand() that toggles
 *      or turns on the isBlinking flag.
 *   2. Write a void updateBlink() function using the 500 ms millis() pattern
 *      from Example 3, and uncomment the call to updateBlink() inside loop().
 */

#include <AccelStepper.h>

const float STEPS_PER_REV = 4076.0;
const int PIN_GREEN = 4;
const float SPIN_SPEED = 400.0;

AccelStepper stepper(AccelStepper::HALF4WIRE, 8, 10, 9, 11);

// --- Flags (state toggles checked inside loop()) ---
bool isSpinning = false;
bool isBlinking = false;
bool ledIsOn = false;
unsigned long lastBlinkTime = 0;

String inputText = "";

void handleCommand(String cmd) {
  cmd.trim();

  if (cmd == "START") {
    stepper.enableOutputs();
    stepper.setSpeed(SPIN_SPEED);
    isSpinning = true;
    Serial.println("OK:START");
  } else if (cmd == "STOP") {
    isSpinning = false;
    stepper.disableOutputs();
    Serial.println("OK:STOP");
  }
  // YOUR TURN (Step 4.2): add else if (cmd == "BLINK") here!
}

// YOUR TURN (Step 4.2): write void updateBlink() here using millis() - lastBlinkTime >= 500

void setup() {
  Serial.begin(115200);
  pinMode(PIN_GREEN, OUTPUT);

  stepper.setMaxSpeed(900.0);
  stepper.setAcceleration(700.0);
  stepper.disableOutputs();
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleCommand(inputText);
      inputText = "";
    } else {
      inputText += c;
    }
  }

  if (isSpinning) {
    stepper.runSpeed();
  }

  // YOUR TURN (Step 4.2): uncomment after writing updateBlink():
  // if (isBlinking) { updateBlink(); }
}
