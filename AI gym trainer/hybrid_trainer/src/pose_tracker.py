"""
pose_tracker.py
Uses MediaPipe Pose Landmarker (Tasks API — v0.10+) to detect
33 full-body landmarks in real time.
"""
import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os

# ── Download model if missing ─────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "pose_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_lite/float16/latest/"
              "pose_landmarker_lite.task")

def _ensure_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print("[PoseTracker] Downloading pose_landmarker_lite.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[PoseTracker] Model downloaded.")

# ── Skeleton connections (33-point COCO-style) ────────────────────────────────
CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),   # arms
    (11,23),(12,24),(23,24),                    # torso
    (23,25),(25,27),(27,29),(27,31),            # left leg
    (24,26),(26,28),(28,30),(28,32),            # right leg
    (0,1),(1,2),(2,3),(3,7),                    # face left
    (0,4),(4,5),(5,6),(6,8),                    # face right
]

# Colours
_LM_COLOR   = (0, 255, 80)
_CONN_COLOR = (200, 200, 200)


class PoseTracker:
    """
    Wraps MediaPipe PoseLandmarker (Tasks API).
    Call process(frame) then draw(frame) each loop iteration.
    """

    def __init__(self, detection_conf: float = 0.6, tracking_conf: float = 0.6):
        _ensure_model()
        BaseOptions   = mp.tasks.BaseOptions
        PoseLandmarker       = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode    = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            min_pose_detection_confidence=detection_conf,
            min_pose_presence_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
            num_poses=1,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self.landmarks   = None   # list of NormalizedLandmark
        self.detected    = False

    def process(self, frame: np.ndarray):
        """Run inference on a BGR frame. Returns self."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            self.landmarks = result.pose_landmarks[0]   # first person
            self.detected  = True
        else:
            self.landmarks = None
            self.detected  = False
        return self

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw skeleton overlay on frame."""
        if not self.detected or self.landmarks is None:
            return frame
        h, w = frame.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in self.landmarks]

        for a, b in CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], _CONN_COLOR, 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, _LM_COLOR, -1, cv2.LINE_AA)
        return frame

    def get_pixel(self, idx: int, w: int, h: int):
        """Return (x, y) pixel for landmark index, or None."""
        if self.landmarks is None or idx >= len(self.landmarks):
            return None
        lm = self.landmarks[idx]
        return int(lm.x * w), int(lm.y * h)
