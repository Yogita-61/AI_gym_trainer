"""
Angle Calculation Module
Calculates joint angles using vector geometry between three points.
"""
import numpy as np


def calculate_angle(a, b, c):
    """
    Calculate angle at point b formed by vectors b->a and b->c.
    Args:
        a, b, c: (x, y) tuples — a and c are endpoints, b is the vertex
    Returns:
        Angle in degrees (0–180)
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def get_elbow_angle(coords, side="right"):
    """Elbow angle: shoulder -> elbow -> wrist"""
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    if side == "right":
        pts = (L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_WRIST)
    else:
        pts = (L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_WRIST)
    if all(p in coords for p in pts):
        return calculate_angle(coords[pts[0]], coords[pts[1]], coords[pts[2]])
    return None


def get_knee_angle(coords, side="right"):
    """Knee angle: hip -> knee -> ankle"""
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    if side == "right":
        pts = (L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE)
    else:
        pts = (L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE)
    if all(p in coords for p in pts):
        return calculate_angle(coords[pts[0]], coords[pts[1]], coords[pts[2]])
    return None


def get_shoulder_angle(coords, side="right"):
    """Shoulder angle: elbow -> shoulder -> hip"""
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    if side == "right":
        pts = (L.RIGHT_ELBOW, L.RIGHT_SHOULDER, L.RIGHT_HIP)
    else:
        pts = (L.LEFT_ELBOW, L.LEFT_SHOULDER, L.LEFT_HIP)
    if all(p in coords for p in pts):
        return calculate_angle(coords[pts[0]], coords[pts[1]], coords[pts[2]])
    return None


def get_hip_angle(coords, side="right"):
    """Hip angle: shoulder -> hip -> knee"""
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    if side == "right":
        pts = (L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE)
    else:
        pts = (L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE)
    if all(p in coords for p in pts):
        return calculate_angle(coords[pts[0]], coords[pts[1]], coords[pts[2]])
    return None
