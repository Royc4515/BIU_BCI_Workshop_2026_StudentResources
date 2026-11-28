"""
Day 1 Python Test (Milestone 5) — Bare-Bones Serial Test Script

Before running:
  1. Upload Day1_Arduino_Controller.ino to your Arduino.
  2. CLOSE Arduino IDE's Serial Monitor (only one program can use a COM port).
  3. Set PORT below to match your Arduino (e.g. "COM3", "COM9", or "/dev/ttyUSB0").
"""

import time
import serial

PORT = "COM3"  # <-- Change to your Arduino COM port
BAUD = 115200

print(f"Connecting to {PORT} at {BAUD} baud...")
ser = serial.Serial(PORT, BAUD, timeout=8)
time.sleep(2.0)  # Arduino UNO resets when Serial opens; wait 2 s before sending!
ser.reset_input_buffer()


def send(cmd):
    """Send one newline-terminated command and print Arduino's reply."""
    ser.write(f"{cmd}\n".encode("ascii"))
    ser.flush()
    reply = ser.readline().decode("utf-8", errors="ignore").strip()
    print(f"  Sent: {cmd:<12} -> Reply: {reply}")
    return reply


try:
    send("ZERO")        # 1. Mark current position as 0 degrees
    send("START")       # 2. Start continuous spinning
    time.sleep(2.0)     #    Let it spin for 2 seconds
    send("STOP")        # 3. Stop immediately and read ANGLE:<deg>

    send("BLINK:G:3")   # 4. Blink the green LED 3 times
    time.sleep(1.2)
    send("BLINK:R:2")   # 5. Blink the red LED 2 times
    time.sleep(1.0)

    send("GOTO:180")    # 6. Move pointer to 180 degrees
    time.sleep(1.0)
    send("HOME")        # 7. Return pointer to 0 degrees
finally:
    ser.close()
    print("Done! Serial port closed.")
