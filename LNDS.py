import os
import pwd
import time
import math
import threading
import subprocess
from collections import deque

import numpy as np
from PIL import Image, ImageOps
from rgbmatrix import RGBMatrix, RGBMatrixOptions


# =========================================================
# 1. SETTINGS YOU CAN CHANGE
# =========================================================

# MICROPHONES

LEFT_SOURCE = "bluez_input.1C:52:16:C6:50:49"
RIGHT_SOURCE = "bluez_input.E8_EE_CC_A3_52_91.0"


# NOISE THRESHOLDS (dBFS)

LEFT_THRESHOLD = -35.0
RIGHT_THRESHOLD = -35.0

# Closer to zero = louder.
# Example:
# -45 = more sensitive
# -35 = medium sensitivity
# -25 = less sensitive


# DETECTION SETTINGS

WINDOW_SECONDS = 2.0
SAMPLE_INTERVAL = 0.1

# Percentage of readings that must exceed threshold
TRIGGER_PERCENT = 70

# Percentage below which an active alert is released
RELEASE_PERCENT = 30


# PHONE SETTINGS

PHONE_ADDRESS = "192.168.89.216:36997"

WAKE_PHONE = True

# Minimum time between phone wake commands
PHONE_COOLDOWN = 10


# MATRIX SETTINGS

MATRIX_ROWS = 64
MATRIX_COLS = 64

IMAGE_FOLDER = "/home/yousef/Desktop/HCI"

LEFT_IMAGE = IMAGE_FOLDER + "/left.png"
RIGHT_IMAGE = IMAGE_FOLDER + "/right.png"
BOTH_IMAGE = IMAGE_FOLDER + "/2-sides.png"


# AUDIO SETTINGS

SAMPLE_RATE = 48000

MIC_TIMEOUT = 1.0

AUDIO_USER = "yousef"


# =========================================================
# 2. INITIAL SETTINGS
# =========================================================

WINDOW_SIZE = round(WINDOW_SECONDS / SAMPLE_INTERVAL)

TRIGGER_COUNT = math.ceil(
    WINDOW_SIZE * TRIGGER_PERCENT / 100
)

RELEASE_COUNT = math.floor(
    WINDOW_SIZE * RELEASE_PERCENT / 100
)

stop_event = threading.Event()

level_lock = threading.Lock()

latest_levels = {
    "left": (-120.0, 0.0),
    "right": (-120.0, 0.0)
}

processes = {}


# =========================================================
# 3. RUN COMMANDS AS NORMAL USER
# =========================================================

# The RGB matrix may require sudo.
# Audio and ADB must still run as yousef.

def user_command(command):

    if os.geteuid() != 0:
        return command

    account = pwd.getpwnam(AUDIO_USER)

    runtime = f"/run/user/{account.pw_uid}"

    return [
        "runuser",
        "-u", AUDIO_USER,
        "--",
        "env",
        f"HOME={account.pw_dir}",
        f"USER={AUDIO_USER}",
        f"LOGNAME={AUDIO_USER}",
        f"XDG_RUNTIME_DIR={runtime}",
        f"PULSE_SERVER=unix:{runtime}/pulse/native",
        *command
    ]


# =========================================================
# 4. RGB MATRIX INITIALIZATION
# =========================================================

options = RGBMatrixOptions()

options.rows = MATRIX_ROWS
options.cols = MATRIX_COLS

options.chain_length = 1
options.parallel = 1

options.hardware_mapping = "adafruit-hat"

if os.geteuid() == 0:
    options.drop_privileges = False

matrix = RGBMatrix(options=options)


# Load images once and resize them to 64x64.

def load_image(path):

    image = Image.open(path).convert("RGB")

    image = ImageOps.fit(
        image,
        (MATRIX_COLS, MATRIX_ROWS),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5)
    )

    return image


print("Loading matrix images...")

images = {
    "left": load_image(LEFT_IMAGE),
    "right": load_image(RIGHT_IMAGE),
    "both": load_image(BOTH_IMAGE)
}


def display_state(state):

    if state == "idle":

        matrix.Clear()

    else:

        matrix.SetImage(
            images[state],
            0,
            0
        )


# =========================================================
# 5. MICROPHONE AUDIO CAPTURE
# =========================================================

def read_exact(stream, size):

    data = bytearray()

    while len(data) < size:

        chunk = stream.read(size - len(data))

        if not chunk:
            return None

        data.extend(chunk)

    return bytes(data)


def calculate_db(samples):

    samples = np.nan_to_num(
        samples.astype(np.float64)
    )

    rms = np.sqrt(np.mean(samples ** 2))

    if rms <= 0:
        return -120.0

    return 20 * math.log10(rms)


def microphone_reader(side, source):

    frames = round(
        SAMPLE_RATE * SAMPLE_INTERVAL
    )

    bytes_needed = frames * 4

    command = [
        "parec",
        "--raw",
        f"--device={source}",
        "--format=float32le",
        f"--rate={SAMPLE_RATE}",
        "--channels=1",
        "--latency-msec=100"
    ]

    proc = subprocess.Popen(
        user_command(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )

    processes[side] = proc

    print(f"{side.upper()} microphone connected.")

    try:

        while not stop_event.is_set():

            raw = read_exact(
                proc.stdout,
                bytes_needed
            )

            if raw is None:
                break

            samples = np.frombuffer(
                raw,
                dtype="<f4"
            )

            db = calculate_db(samples)

            with level_lock:

                latest_levels[side] = (
                    db,
                    time.monotonic()
                )

    finally:

        if proc.poll() is None:
            proc.terminate()


# =========================================================
# 6. PHONE CONNECTION
# =========================================================

def connect_phone():

    try:

        result = subprocess.run(
            user_command([
                "adb",
                "connect",
                PHONE_ADDRESS
            ]),
            capture_output=True,
            text=True,
            timeout=10
        )

        print("PHONE:", result.stdout.strip())

        if result.returncode != 0:
            print("ADB connection failed:", result.stderr)

    except Exception as error:

        print("Phone connection error:", error)


def wake_phone():

    try:

        subprocess.run(
            user_command([
                "adb",
                "-s",
                PHONE_ADDRESS,
                "shell",
                "input",
                "keyevent",
                "224"
            ]),
            check=True,
            timeout=10
        )

        print("\n[PHONE] Screen awakened!")

    except Exception as error:

        print("\n[PHONE] Wake failed:", error)


# =========================================================
# 7. NOISE DETECTION
# =========================================================

left_history = deque(maxlen=WINDOW_SIZE)

right_history = deque(maxlen=WINDOW_SIZE)


def update_detection(
    history,
    db,
    threshold,
    currently_active
):

    is_high = db >= threshold

    history.append(is_high)

    # Wait for a complete detection window.

    if len(history) < WINDOW_SIZE:
        return False

    high_count = sum(history)

    # Activation: 70% or your configured percentage.

    if not currently_active:

        return high_count >= TRIGGER_COUNT

    # Deactivation: use a lower percentage
    # to prevent flickering.

    return high_count > RELEASE_COUNT


# =========================================================
# 8. MAIN PROGRAM
# =========================================================

def main():

    print("\n================================")
    print(" LIBRARY NOISE DETECTION SYSTEM")
    print("================================")

    print(f"Matrix: {MATRIX_COLS}x{MATRIX_ROWS}")

    print(f"Window: {WINDOW_SECONDS} seconds")

    print(f"Trigger: {TRIGGER_PERCENT}%")

    print(f"Required readings: {TRIGGER_COUNT}/{WINDOW_SIZE}")

    print(f"Left threshold: {LEFT_THRESHOLD} dBFS")

    print(f"Right threshold: {RIGHT_THRESHOLD} dBFS")

    print("================================\n")

    # Connect Redmi over Wi-Fi.

    if WAKE_PHONE:
        connect_phone()

    # Start microphones independently.

    left_thread = threading.Thread(
        target=microphone_reader,
        args=("left", LEFT_SOURCE),
        daemon=True
    )

    right_thread = threading.Thread(
        target=microphone_reader,
        args=("right", RIGHT_SOURCE),
        daemon=True
    )

    left_thread.start()
    right_thread.start()

    left_active = False
    right_active = False

    last_display = None

    previous_any_active = False

    last_phone_wake = 0.0

    print("\nMonitoring started.")
    print("Press CTRL+C to stop.\n")

    try:

        while True:

            time.sleep(SAMPLE_INTERVAL)

            now = time.monotonic()

            # Get latest microphone readings.

            with level_lock:

                left_db, left_time = latest_levels["left"]

                right_db, right_time = latest_levels["right"]

            # Ignore disconnected microphones.

            if now - left_time > MIC_TIMEOUT:
                left_db = -120.0

            if now - right_time > MIC_TIMEOUT:
                right_db = -120.0

            # Detect left and right independently.

            left_active = update_detection(
                left_history,
                left_db,
                LEFT_THRESHOLD,
                left_active
            )

            right_active = update_detection(
                right_history,
                right_db,
                RIGHT_THRESHOLD,
                right_active
            )

            # Determine matrix image.

            if left_active and right_active:

                current_state = "both"

            elif left_active:

                current_state = "left"

            elif right_active:

                current_state = "right"

            else:

                current_state = "idle"

            # Update matrix only when necessary.

            if current_state != last_display:

                display_state(current_state)

                last_display = current_state

                print(
                    f"\n[MATRIX] {current_state.upper()}"
                )

            # Wake phone when a new alert begins.

            any_active = left_active or right_active

            if any_active:

                if (
                    not previous_any_active
                    and WAKE_PHONE
                    and now - last_phone_wake >= PHONE_COOLDOWN
                ):

                    wake_phone()

                    last_phone_wake = time.monotonic()

            previous_any_active = any_active

            # Live terminal readings.

            left_status = (
                "HIGH" if left_active else "NORMAL"
            )

            right_status = (
                "HIGH" if right_active else "NORMAL"
            )

            print(
                f"\rLEFT: {left_db:6.1f} dBFS [{left_status}]"
                f" | RIGHT: {right_db:6.1f} dBFS [{right_status}]",
                end="",
                flush=True
            )

    except KeyboardInterrupt:

        print("\n\nStopping system...")

    finally:

        stop_event.set()

        # Stop audio processes.

        for proc in processes.values():

            if proc.poll() is None:
                proc.terminate()

        for proc in processes.values():

            try:
                proc.wait(timeout=2)

            except subprocess.TimeoutExpired:
                proc.kill()

        matrix.Clear()

        print("System stopped.")


# =========================================================
# 9. START
# =========================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nSYSTEM ERROR:", error)

        stop_event.set()

        matrix.Clear()
