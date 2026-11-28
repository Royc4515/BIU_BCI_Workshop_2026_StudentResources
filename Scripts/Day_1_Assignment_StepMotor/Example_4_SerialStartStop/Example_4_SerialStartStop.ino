/*
 * Example 4: Start and Stop the motor from the Serial Monitor
 *
 * Incremental over Example 3:
 *   - We still use ONLY setup() and loop() (no custom functions yet).
 *   - Inside loop(), we read text typed in Serial Monitor (115200 baud, Newline).
 *   - Notice how long the if / else if block inside loop() already becomes
 *     with just two commands ("START" and "STOP")!
 *
 * Canonical Hardware:
 *   Green LED:           D4 -> 220 Ohm -> GND
 *   ULN2003 IN1..IN4:    D8, D9, D10, D11 (AccelStepper: 8, 10, 9, 11)
 *   External 5V supply -> ULN2003 +5V, Common GND shared with Arduino UNO
 */

#include <AccelStepper.h>

const float STEPS_PER_REV = 4076.0;
const int PIN_GREEN = 4;
const float SPIN_SPEED = 400.0; // Half-steps per second while spinning

AccelStepper stepper(AccelStepper::HALF4WIRE, 8, 10, 9, 11);

bool isSpinning = false; // Flag: should the motor spin right now?
String inputText = "";   // Collects incoming characters until '\n'

void setup() {
  Serial.begin(115200);
  pinMode(PIN_GREEN, OUTPUT);

  stepper.setMaxSpeed(900.0);
  stepper.setAcceleration(700.0);
  stepper.disableOutputs();
}

void loop() {
  // 1. Read incoming characters from Serial Monitor without blocking:
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      inputText.trim(); // Remove extra spaces or '\r'

      if (inputText == "START") {
        stepper.enableOutputs();
        stepper.setSpeed(SPIN_SPEED);
        isSpinning = true;
        Serial.println("OK:START");
      } else if (inputText == "STOP") {
        isSpinning = false;
        stepper.disableOutputs();
        Serial.println("OK:STOP");
      }

      inputText = ""; // Clear buffer for the next command
    } else {
      inputText += c;
    }
  }

  // 2. Keep stepping whenever the flag is true:
  if (isSpinning) {
    stepper.runSpeed();
  }
}
