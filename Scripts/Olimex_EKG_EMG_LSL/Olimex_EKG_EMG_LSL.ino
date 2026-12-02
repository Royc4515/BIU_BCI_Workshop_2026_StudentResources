// ============================================================================
// OLIMEX SHIELD-EKG-EMG -> Arduino-to-LSL Stream Sketch
// ============================================================================
// Samples the Olimex SHIELD-EKG-EMG analog output(s) at a fixed 250 Hz rate
// and prints clean ASCII integer values over Serial at 115200 baud, ready for
// Student_Facing/Scripts/serial_to_lsl_standalone.py (or serial_to_lsl.exe).
//
// Hardware setup (Arduino Uno + OLIMEX SHIELD-EKG-EMG):
//   - Channel 1 output defaults to analog pin A0 on the shield.
//   - If stacking multiple shields, set each shield's CH_SEL jumper to
//     A0, A1, A2, ... and set NUM_CHANNELS below to match.
//   - Note on Serial->LSL settings:
//       Baud Rate : 115200
//       Sample Hz : 250
//       Channels  : 1 (or NUM_CHANNELS)
// ============================================================================

const int NUM_CHANNELS = 1;                  // Increase (1..6) for stacked shields
const int CHANNEL_PINS[6] = {A0, A1, A2, A3, A4, A5};

const unsigned long SAMPLE_INTERVAL_US = 4000UL;  // 250 Hz (1,000,000 / 250)
unsigned long lastSampleUs = 0;

void setup() {
  Serial.begin(115200);
  lastSampleUs = micros();
}

void loop() {
  unsigned long nowUs = micros();
  if ((unsigned long)(nowUs - lastSampleUs) < SAMPLE_INTERVAL_US) {
    return;
  }

  // Catch up cleanly if a loop iteration ran late without bursting
  if ((unsigned long)(nowUs - lastSampleUs) > (4UL * SAMPLE_INTERVAL_US)) {
    lastSampleUs = nowUs;
  } else {
    lastSampleUs += SAMPLE_INTERVAL_US;
  }

  for (int ch = 0; ch < NUM_CHANNELS; ch++) {
    if (ch > 0) {
      Serial.print(',');
    }
    Serial.print(analogRead(CHANNEL_PINS[ch]));
  }
  Serial.println();
}
