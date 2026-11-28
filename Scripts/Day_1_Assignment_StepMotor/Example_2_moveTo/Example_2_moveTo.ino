/*
 * Example: Using the AccelStepper library to drive a step-motor
 *
 * Canonical Hardware:
 *   ULN2003 IN1..IN4:    D8, D9, D10, D11 (Middle pins swapped in AccelStepper: 8, 10, 9, 11)
 *   External 5V supply -> ULN2003 +5V, Common GND shared with Arduino UNO
 */

#include <AccelStepper.h>

const float STEPS_PER_REV = 4076.0; //The number of half-steps that the motor has to do to complete 360 degrees

/*
We'll now define the object to control the motor.
The first argument is just a code of the library that tells it the type of motor (4 wires) and the mode (half-step).
The next arguments are the pins, in order. In this driver they are stupifyingly ordered, so don't try to figure this one out.
*/
AccelStepper stepper(AccelStepper::HALF4WIRE, 8, 10, 9, 11); // Note 8, 10, 9, 11 order for 28BYJ-48 + ULN2003

void setup() {

  // Make the board's output actually reach the motor:
  stepper.enableOutputs();

  // set the MAXIMAL speed the motor will be allowed to turn if asked:
  stepper.setMaxSpeed(900.0);
  stepper.setAcceleration(700.0);  
  
  // Set the speed of the motor
  stepper.setSpeed(300); // The number is the steps per second (half-steps in our case)

  delay(2000);
  // Give the motor a target number of steps to move:
  stepper.moveTo(-STEPS_PER_REV/2);
}


void loop() {
  // Inside the loop, we'll be telling the motor to move (at the speed we set).
  
 if (stepper.distanceToGo() != 0) {
    stepper.run();   
    /* Remember - the board already has a speed set to it.
       So even though loop() happens many times per second, it will not move the motor for commands that are not on time for the next step. */
  } else {
    stepper.disableOutputs(); // Keep coils cool while paused
  }
}
