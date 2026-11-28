/*
 * Day 1 Final Arduino Controller (Bare-Bones State-Machine Version)
 *
 * Built incrementally on Examples 1-5:
 *   - loop() stays super short: poll Serial, step motor if flag is on, update LED blink.
 *   - Uses only two helper functions: handleCommand() and updateBlink().
 *   - ZERO delay() inside loop().
 *
 * Canonical Hardware:
 *   Green LED ("Early"): D4 -> 220 Ohm -> GND
 *   Red LED ("Late"):    D5 -> 220 Ohm -> GND
 *   ULN2003 IN1..IN4:    D8, D9, D10, D11 (AccelStepper: 8, 10, 9, 11)
 *   External 5V supply -> ULN2003 +5V, Common GND shared with Arduino UNO
 *
 * Serial Commands (115200 baud, Newline '\n'):
 *   ZERO         -> Set current position as 0 deg        -> replies "OK:ZERO"
 *   START        -> Spin continuously                    -> replies "OK:START"
 *   STOP         -> Stop now & print angle in [0, 360)   -> replies "ANGLE:<deg>"
 *   GOTO:<deg>   -> Move to angle and print OK when done -> replies "OK:GOTO"
 *   HOME         -> Return to 0 deg and print OK         -> replies "OK:HOME"
 *   BLINK:G:<n>  -> Blink Green LED n times              -> replies "OK:BLINK"
 *   BLINK:R:<n>  -> Blink Red LED n times                -> replies "OK:BLINK"
 */

#include <AccelStepper.h>

const int PIN_GREEN = 4;
const int PIN_RED = 13;
const float STEPS_PER_REV = 4076.0;
const float SPIN_SPEED = 500.0;
const unsigned long BLINK_MS = 150;
const int DIRECTION = 1; // Change to -1 if your dial spins counter-clockwise

AccelStepper stepper(AccelStepper::HALF4WIRE, 8, 10, 9, 11);

// --- Flags checked inside loop() ---
bool isSpinning = false;
bool isMoving = false;
bool isHoming = false;
String moveDoneReply = "";

bool isBlinking = false;
int blinkPin = PIN_GREEN;
int blinksLeft = 0; // Counts half-blinks (ON + OFF = 2 per blink)
bool ledIsOn = false;
unsigned long lastBlinkTime = 0;

String inputText = "";

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "ZERO") {
    isSpinning = false;
    isMoving = false;
    isHoming = false;
    stepper.setCurrentPosition(0);
    stepper.disableOutputs();
    Serial.println("OK:ZERO");
  } else if (cmd == "START") {
    isMoving = false;
    isHoming = false;
    stepper.enableOutputs();
    stepper.setSpeed(SPIN_SPEED * DIRECTION);
    isSpinning = true;
    Serial.println("OK:START");
  } else if (cmd == "STOP") {
    isSpinning = false;
    isMoving = false;
    isHoming = false;
    stepper.disableOutputs();

    long rev = (long)STEPS_PER_REV;
    long dirPos = stepper.currentPosition() * DIRECTION;
    dirPos = ((dirPos % rev) + rev) % rev;
    stepper.setCurrentPosition(dirPos * DIRECTION);

    float angle = (dirPos / STEPS_PER_REV) * 360.0;
    Serial.print("ANGLE:");
    Serial.println(angle, 1);
  } else if (cmd.startsWith("GOTO:")) {
    float deg = cmd.substring(5).toFloat();
    while (deg >= 360.0) deg -= 360.0;
    while (deg < 0.0) deg += 360.0;

    long targetSteps = (long)((deg / 360.0) * STEPS_PER_REV) * DIRECTION;
    stepper.enableOutputs();
    stepper.moveTo(targetSteps);
    isSpinning = false;
    isMoving = true;
    isHoming = false;
    moveDoneReply = "OK:GOTO";
  } else if (cmd == "HOME") {
    long rev = (long)STEPS_PER_REV;
    long dirPos = stepper.currentPosition() * DIRECTION;
    dirPos = ((dirPos % rev) + rev) % rev;
    stepper.setCurrentPosition(dirPos * DIRECTION);

    stepper.enableOutputs();
    if (dirPos > rev / 2) {
      stepper.moveTo(rev * DIRECTION); // Shortest way back to 0 deg
    } else {
      stepper.moveTo(0);
    }
    isSpinning = false;
    isMoving = true;
    isHoming = true;
    moveDoneReply = "OK:HOME";
  } else if (cmd.startsWith("BLINK:") && cmd.length() >= 8) {
    char color = cmd.charAt(6);
    int n = constrain(cmd.substring(8).toInt(), 0, 10);

    digitalWrite(PIN_GREEN, LOW);
    digitalWrite(PIN_RED, LOW);
    blinkPin = (color == 'R' || color == 'r') ? PIN_RED : PIN_GREEN;

    if (n > 0) {
      blinksLeft = n * 2;
      ledIsOn = false;
      lastBlinkTime = 0;
      isBlinking = true;
    } else {
      isBlinking = false;
    }
    Serial.println("OK:BLINK");
  }
}

void updateBlink() {
  if (millis() - lastBlinkTime < BLINK_MS) return;

  lastBlinkTime = millis();
  ledIsOn = !ledIsOn;
  digitalWrite(blinkPin, ledIsOn);
  blinksLeft--;

  if (blinksLeft <= 0) {
    digitalWrite(blinkPin, LOW);
    isBlinking = false;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_RED, OUTPUT);
  digitalWrite(PIN_GREEN, LOW);
  digitalWrite(PIN_RED, LOW);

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
  } else if (isMoving) {
    if (stepper.distanceToGo() != 0) {
      stepper.run();
    } else {
      isMoving = false;
      if (isHoming) {
        stepper.setCurrentPosition(0);
        isHoming = false;
      }
      stepper.disableOutputs();
      Serial.println(moveDoneReply);
    }
  }

  if (isBlinking) {
    updateBlink();
  }
}
