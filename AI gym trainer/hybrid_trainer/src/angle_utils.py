"""
angle_utils.py
Calculates joint angles from MediaPipe NormalizedLandmark lists.
Uses plain integer indices — no dependency on mp.solutions.
"""
import numpy as np

# ── MediaPipe 33-point landmark indices ──────────────────────────────────────
NOSE           = 0
LEFT_SHOULDER  = 11;  RIGHT_SHOULDER = 12
LEFT_ELBOW     = 13;  RIGHT_ELBOW    = 14
LEFT_WRIST     = 15;  RIGHT_WRIST    = 16
LEFT_HIP       = 23;  RIGHT_HIP      = 24
LEFT_KNEE      = 25;  RIGHT_KNEE     = 26
LEFT_ANKLE     = 27;  RIGHT_ANKLE    = 28


def calculate_angle(a, b, c) -> float:
    """
    Angle at vertex b formed by rays b->a and b->c.
    a, b, c : (x, y) pixel tuples
    Returns degrees in [0, 180].
    """
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc  = a - b, c - b
    norm    = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        return 0.0
    return round(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / norm, -1.0, 1.0))), 2)


def _pt(landmarks, idx, w, h):
    """Pixel (x, y) for landmark index."""
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


def elbow_angle(landmarks, w, h, side="right"):
    """shoulder -> elbow -> wrist  →  (angle, elbow_pixel)"""
    if side == "right":
        a, b, c = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
    else:
        a, b, c = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
    return calculate_angle(_pt(landmarks, a, w, h),
                           _pt(landmarks, b, w, h),
                           _pt(landmarks, c, w, h)), _pt(landmarks, b, w, h)


def knee_angle(landmarks, w, h, side="right"):
    """hip -> knee -> ankle  →  (angle, knee_pixel)"""
    if side == "right":
        a, b, c = RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE
    else:
        a, b, c = LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
    return calculate_angle(_pt(landmarks, a, w, h),
                           _pt(landmarks, b, w, h),
                           _pt(landmarks, c, w, h)), _pt(landmarks, b, w, h)


def shoulder_angle(landmarks, w, h, side="right"):
    """elbow -> shoulder -> hip  →  (angle, shoulder_pixel)"""
    if side == "right":
        a, b, c = RIGHT_ELBOW, RIGHT_SHOULDER, RIGHT_HIP
    else:
        a, b, c = LEFT_ELBOW, LEFT_SHOULDER, LEFT_HIP
    return calculate_angle(_pt(landmarks, a, w, h),
                           _pt(landmarks, b, w, h),
                           _pt(landmarks, c, w, h)), _pt(landmarks, b, w, h)


def hip_angle(landmarks, w, h, side="right"):
    """shoulder -> hip -> knee  →  (angle, hip_pixel)"""
    if side == "right":
        a, b, c = RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE
    else:
        a, b, c = LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE
    return calculate_angle(_pt(landmarks, a, w, h),
                           _pt(landmarks, b, w, h),
                           _pt(landmarks, c, w, h)), _pt(landmarks, b, w, h)
