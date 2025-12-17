"""
Stable Hand Gesture + Simple Robot Control

OPEN PALM → Forward
FIST      → Move Up
NO HAND   → Stop

Using webcam instead of URL.
"""

import cv2
import mediapipe as mp
import subprocess
import time
import math
import collections
from collections import deque

# -------------------------
# Gesture stability parameters
# -------------------------
SMOOTH_WINDOW = 5
MIN_FINGER_RATIO = 0.35
MIN_FINGERS_OPEN = 3
MAX_FINGERS_FIST = 1

# -------------------------
# MediaPipe setup
# -------------------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -------------------------
# Helper math functions
# -------------------------
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def compute_hand_size(lm):
    wrist = lm[0]
    mid = lm[9]
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    bb = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return max(dist(wrist, mid), bb, 1e-6)

def finger_extended(lm, tip, pip, wrist, hand_size):
    vertical_ok = lm[tip].y < lm[pip].y
    distance_ok = dist(lm[tip], lm[wrist]) > (MIN_FINGER_RATIO * hand_size)
    return vertical_ok and distance_ok

def classify(lm):
    hand_size = compute_hand_size(lm)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    wrist = 0

    count = sum(
        finger_extended(lm, t, p, wrist, hand_size)
        for t, p in zip(tips, pips)
    )

    if count >= MIN_FINGERS_OPEN:
        return "OPEN", count
    elif count <= MAX_FINGERS_FIST:
        return "FIST", count
    else:
        return "UNKNOWN", count

# -------------------------
# Robot controller
# -------------------------
class Robot:
    def forward(self, speed=255):
        msg = f"1/1/2025,g,-1,-1,-2,{speed};{speed}"
        subprocess.run([
            "ros2", "topic", "pub", "-1", "/action", "std_msgs/String",
            f"data: '{msg}'"
        ])
        print("➡️ Moving Forward")

    def move_up(self):
        msg = "1/1/2025,g,-1,-1,-2,100;100"
        subprocess.run([
            "ros2", "topic", "pub", "-1", "/action", "std_msgs/String",
            f"data: '{msg}'"
        ])
        print("⬆️ Moving Up")

    def stop(self):
        msg = "1/1/2025,g,-1,-1,-2,0;0"
        subprocess.run([
            "ros2", "topic", "pub", "-1", "/action", "std_msgs/String",
            f"data: '{msg}'"
        ])
        print("⛔ STOP")

robot = Robot()

# -------------------------
# Camera
# -------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam!")
    exit()

print("[INFO] Webcam gesture detector started")
print("[INFO] OPEN PALM = Forward | FIST = Up | NO HAND = Stop")

smooth = deque(maxlen=SMOOTH_WINDOW)
last_stable = "NONE"
last_robot_state = None

# -------------------------
# Main loop
# -------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame missing...")
            time.sleep(0.1)
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            label, count = classify(lm)
        else:
            label, count = "NONE", 0

        smooth.append(label)
        stable = collections.Counter(smooth).most_common(1)[0][0]

        if stable == "UNKNOWN":
            stable = last_stable

        if stable != last_stable:
            print(f"[{time.strftime('%H:%M:%S')}] Gesture = {stable} (fingers={count})")
            last_stable = stable

        if stable == "OPEN" and last_robot_state != "FORWARD":
            robot.forward()
            last_robot_state = "FORWARD"

        elif stable == "FIST" and last_robot_state != "UP":
            robot.move_up()
            last_robot_state = "UP"

        elif stable == "NONE" and last_robot_state != "STOP":
            robot.stop()
            last_robot_state = "STOP"

        time.sleep(0.05)

except KeyboardInterrupt:
    robot.stop()
    print("\n[INFO] Exiting...")

cap.release()
hands_detector.close()
