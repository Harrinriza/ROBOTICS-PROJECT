#!/usr/bin/env python3
"""
gesture_node.py
Detect gestures and communicate with other groups.

- OPEN PALM → move forward → publish foodDetected
- FIST → move up → publish threatDetected
- NO HAND → stop → publish idling
- React to /notification messages from other groups automatically
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import cv2
import mediapipe as mp
import math
from collections import deque
from datetime import datetime
import time

# -------------------------
# CONFIG
# -------------------------
GROUP_ID = 1
SMOOTH_WINDOW = 5
MIN_FINGER_RATIO = 0.35
MIN_FINGERS_OPEN = 3
MAX_FINGERS_FIST = 1
CAM_INDEX = 0

# -------------------------
# Helper functions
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
        1 for t, p in zip(tips, pips)
        if finger_extended(lm, t, p, wrist, hand_size)
    )

    if count >= MIN_FINGERS_OPEN:
        return "OPEN", count
    elif count <= MAX_FINGERS_FIST:
        return "FIST", count
    else:
        return "UNKNOWN", count

def timestamp_str():
    now = datetime.now()
    return f"{now.month}/{now.day}/{now.year}-{now.strftime('%H:%M:%S.%f')}"

# -------------------------
# Node
# -------------------------
class GestureNode(Node):
    def __init__(self):
        super().__init__('gesture_node')

        # Publishers
        self.pub_action = self.create_publisher(String, '/action', 10)
        self.pub_notify = self.create_publisher(String, '/notification', 10)

        # Subscriber
        self.sub_notify = self.create_subscription(
            String, '/notification', self.on_notification, 10
        )

        self.get_logger().info('Gesture node started')

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands_detector = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # Camera
        self.cap = cv2.VideoCapture(CAM_INDEX)
        if not self.cap.isOpened():
            self.get_logger().error("Could not open webcam.")
            raise RuntimeError("Cannot open webcam")

        # State tracking
        self.smooth = deque(maxlen=SMOOTH_WINDOW)
        self.last_stable = "NONE"
        self.last_robot_state = None

        # Timer loop
        self.timer = self.create_timer(0.05, self.loop)

    # -------------------------
    # Gesture detection loop
    # -------------------------
    def loop(self):
        ret, frame = self.cap.read()
        if not ret:
            time.sleep(0.1)
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands_detector.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            label, count = classify(lm)
        else:
            label, count = "NONE", 0

        self.smooth.append(label)
        stable = max(set(self.smooth), key=self.smooth.count)

        if stable == "UNKNOWN":
            stable = self.last_stable

        if stable != self.last_stable:
            self.get_logger().info(f"Gesture changed: {stable} (fingers={count})")
            self.last_stable = stable

        timestamp = timestamp_str()

        if stable == "OPEN" and self.last_robot_state != "FORWARD":
	    self.move_up(timestamp)	
        elif stable == "FIST" and self.last_robot_state != "UP":
            self.move_forward(timestamp)
        elif stable == "NONE" and self.last_robot_state != "STOP":
            self.stop(timestamp)

    # -------------------------
    # Movement commands
    # -------------------------
    def move_forward(self, timestamp):
        self.pub_action.publish(String(
            data=f"{timestamp},g,-1,-1,-2,255;255"
        ))
        self.pub_notify.publish(String(
            data=f"{timestamp},food,{GROUP_ID},50;50"
        ))
        self.last_robot_state = "FORWARD"

    def move_up(self, timestamp):
        self.pub_action.publish(String(
            data=f"{timestamp},g,-1,-1,-2,100;100"
        ))
        self.pub_notify.publish(String(
            data=f"{timestamp},threat,{GROUP_ID},0;100"
        ))
        self.last_robot_state = "UP"

    def stop(self, timestamp):
        self.pub_action.publish(String(
            data=f"{timestamp},g,-1,-1,-2,0;0"
        ))
        self.pub_notify.publish(String(
            data=f"{timestamp},idling,{GROUP_ID},-1"
        ))
        self.last_robot_state = "STOP"

    # -------------------------
    # Notification callback
    # -------------------------
    def on_notification(self, msg):
        try:
            timestamp, event, group_str, location = msg.data.split(',', 3)
            group = int(group_str)
        except Exception:
            self.get_logger().warn(f"Invalid notification: {msg.data}")
            return

        if group == GROUP_ID:
            return

        if event == 'food' and self.last_robot_state != 'FORWARD':
            self.move_up(timestamp)
        elif event == 'threat' and self.last_robot_state != 'UP':
            self.move_forward(timestamp)
            
        elif event == 'idling' and self.last_robot_state != 'STOP':
            self.stop(timestamp)

    def destroy_node(self):
        try:
            self.cap.release()
            self.hands_detector.close()
        except Exception:
            pass
        super().destroy_node()

# -------------------------
# Main
# -------------------------
def main(args=None):
    rclpy.init(args=args)
    node = GestureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
