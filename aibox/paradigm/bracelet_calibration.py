import sys
import os
import time
import json
import argparse
from pathlib import Path

# Setup project import path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

from pynput import keyboard as kb
from pybelt.belt_controller import BeltOrientationType, BeltVibrationPattern
from bracelet import connect_belt
from controller import close_app

# Thread-safe key tracker
_pressed = set()

def _on_press(key):
    _pressed.add(key)

def _on_release(key):
    _pressed.discard(key)

# Daemon keyboard listener
listener = kb.Listener(on_press=_on_press, on_release=_on_release, daemon=True)
listener.start()

def is_pressed(name):
    """Check whether a key is currently held down (handles case insensitivity)."""
    if len(name) == 1:
        # Check both lower and upper case (handles CapsLock / Shift)
        char_lower = kb.KeyCode.from_char(name.lower())
        char_upper = kb.KeyCode.from_char(name.upper())
        return char_lower in _pressed or char_upper in _pressed
    return getattr(kb.Key, name, None) in _pressed

def wait_for_release(name, timeout=2.0):
    """Wait until a specific key is completely released to prevent key bleed into next step."""
    start = time.time()
    while is_pressed(name):
        time.sleep(0.02)
        if time.time() - start > timeout:
            break

def calibrate_intensity(belt_controller, direction):
    """
    Calibrates vibration intensity for a given direction.
    Only sends commands to the belt when the intensity actually changes.
    """
    intensity = 5  # Initial intensity
    orientation_mapping = {
        "bottom": 60,
        "top": 90,
        "left": 120,
        "right": 45
    }
    orientation = orientation_mapping[direction]

    def update_vibration(target_intensity):
        if belt_controller:
            belt_controller.send_vibration_command(
                channel_index=0,
                pattern=BeltVibrationPattern.CONTINUOUS,
                intensity=target_intensity,
                orientation_type=BeltOrientationType.ANGLE,
                orientation=orientation,
                pattern_iterations=None,
                pattern_period=500,
                pattern_start_time=0,
                exclusive_channel=False,
                clear_other_channels=False
            )

    print(f"\n--- Calibrating direction: {direction.upper()} (Angle {orientation}°) ---")
    print("Controls: [UP] Increase (+5) | [DOWN] Decrease (-5) | [Y] Confirm & Next")

    # Send vibration once at the start of calibration
    update_vibration(intensity)
    print(f"Current intensity: {intensity}%")

    try:
        while True:
            changed = False

            if is_pressed('up') and intensity < 100:
                intensity = min(100, intensity + 5)
                changed = True
            elif is_pressed('down') and intensity > 5:
                intensity = max(5, intensity - 5)
                changed = True
            elif is_pressed('y'):
                print(f"Confirmed {direction} at intensity: {intensity}%")
                if belt_controller:
                    belt_controller.stop_vibration()
                wait_for_release('y')  # Prevent skipping the next direction immediately
                time.sleep(0.3)
                return intensity

            if changed:
                print(f"Current intensity: {intensity}%")
                update_vibration(intensity)
                # Debounce delay so holding the key steps smoothly (~5 adjustments/sec)
                time.sleep(0.18)
            else:
                # Idle delay: keeps CPU usage at ~0% and keeps the loop from spinning
                time.sleep(0.03)

    except Exception as e:
        if belt_controller:
            belt_controller.stop_vibration()
        raise e


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Bracelet Intensity Calibration.")
    parser.add_argument("-p", "--participant", type=int, required=True, help="Participant ID number.")
    args = parser.parse_args()

    output_dir = parent_dir / "results" / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"calibration_participant_{args.participant}.json"

    # Connect to belt
    connection_check, belt_controller = connect_belt()
    if not connection_check or not belt_controller:
        print("Error: Could not connect to bracelet. Aborting.")
        sys.exit(1)

    print("Bracelet connection successful.")
    directions = ["bottom", "top", "left", "right"]
    results = {}

    try:
        for direction in directions:
            results[direction] = calibrate_intensity(belt_controller, direction)

        # Save output
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        print(f"\nCalibration saved successfully to: {output_file}")

    except KeyboardInterrupt:
        print("\nCalibration aborted by user.")
    except Exception as err:
        print(f"\nUnexpected error during calibration: {err}")
    finally:
        # Guaranteed cleanup regardless of crashes or early exits
        print("Stopping belt and closing connection...")
        try:
            if belt_controller:
                belt_controller.stop_vibration()
        except Exception:
            pass
        close_app(belt_controller)