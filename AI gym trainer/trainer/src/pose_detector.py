"""
Pose Detection Module
Uses MediaPipe Pose to detect 33 body landmarks in real time.
"""
import cv2
import mediapipe as mp
import numpy as np


class PoseDetector:
    def __init__(self, detection_confidence=0.7, tracking_confidence=0.7):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_style = mp.solutions.drawing_styles
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

    def detect(self, frame):
        """Process frame and return results with landmarks."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.pose.process(rgb)
        rgb.flags.writeable = True
        return results

    def draw_landmarks(self, frame, results):
        """Draw pose skeleton on frame."""
        if results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_draw.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=3
                ),
                connection_drawing_spec=self.mp_draw.DrawingSpec(
                    color=(255, 255, 255), thickness=2
                )
            )
        return frame

    def get_landmark_coords(self, results, frame_shape):
        """
        Extract all landmark (x, y) pixel coordinates.
        Returns dict keyed by landmark name.
        """
        if not results.pose_landmarks:
            return None
        h, w = frame_shape[:2]
        coords = {}
        for name, lm in zip(
            self.mp_pose.PoseLandmark,
            results.pose_landmarks.landmark
        ):
            coords[name] = (int(lm.x * w), int(lm.y * h))
        return coords
