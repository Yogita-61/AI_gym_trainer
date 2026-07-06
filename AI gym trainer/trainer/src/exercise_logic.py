"""
Exercise Logic Module
Handles rep counting, stage detection, posture feedback, and calorie estimation.
"""
from trainer.src.angle_calculator import (
    get_elbow_angle, get_knee_angle, get_shoulder_angle, get_hip_angle
)

def is_body_vertical(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        sx, sy = coords[L.RIGHT_SHOULDER]
        hx, hy = coords[L.RIGHT_HIP]
        # Y difference should be much larger than X difference
        return abs(sy - hy) > abs(sx - hx) * 1.2
    except:
        return False

def is_body_horizontal(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        sx, sy = coords[L.RIGHT_SHOULDER]
        hx, hy = coords[L.RIGHT_HIP]
        # X difference should be much larger than Y difference
        return abs(sx - hx) > abs(sy - hy) * 0.8
    except:
        return False

# MET values for calorie estimation (per exercise)
MET_VALUES = {
    "push_up":    8.0,
    "squat":      5.0,
    "bicep_curl": 3.5,
    "lunge":      4.0,
    "shoulder_press": 6.0,
    "jumping_jack":   8.0,
    "plank":      4.0,
    "sit_up":     5.0,
    "leg_raise":  4.0,
    "tricep_dip": 6.0,
}

# Per-exercise config: angle_fn, down_thresh, up_thresh, feedback rules
EXERCISE_CONFIG = {
    "push_up": {
        "angle_fn": lambda c: get_elbow_angle(c, "right"),
        "down_thresh": 90,
        "up_thresh": 160,
        "angle_label": "Elbow",
        "posture_check": is_body_horizontal,
        "feedback_rules": [
            (lambda a, c: a > 100,  "Go lower — bend elbows more"),
            (lambda a, c: _back_not_straight(c), "Keep your back straight"),
        ]
    },
    "squat": {
        "angle_fn": lambda c: get_knee_angle(c, "right"),
        "down_thresh": 90,
        "up_thresh": 160,
        "angle_label": "Knee",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a > 100,  "Go lower — bend knees more"),
            (lambda a, c: _knees_caving(c), "Push knees outward"),
            (lambda a, c: _back_not_straight(c), "Keep your back straight"),
        ]
    },
    "bicep_curl": {
        "angle_fn": lambda c: get_elbow_angle(c, "right"),
        "down_thresh": 160,
        "up_thresh": 50,
        "angle_label": "Elbow",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a > 160, "Curl higher — squeeze the bicep"),
            (lambda a, c: _elbow_swinging(c), "Keep elbow fixed at your side"),
        ]
    },
    "lunge": {
        "angle_fn": lambda c: get_knee_angle(c, "right"),
        "down_thresh": 90,
        "up_thresh": 160,
        "angle_label": "Knee",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a > 110, "Lunge deeper — lower your knee"),
            (lambda a, c: _back_not_straight(c), "Keep your torso upright"),
        ]
    },
    "shoulder_press": {
        "angle_fn": lambda c: get_elbow_angle(c, "right"),
        "down_thresh": 90,
        "up_thresh": 160,
        "angle_label": "Elbow",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a < 80, "Lower the weight more before pressing"),
            (lambda a, c: a > 170, "Don't lock out elbows fully"),
        ]
    },
    "jumping_jack": {
        "angle_fn": lambda c: get_shoulder_angle(c, "right"),
        "down_thresh": 30,
        "up_thresh": 130,
        "angle_label": "Shoulder",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a < 100, "Raise arms higher"),
        ]
    },
    "plank": {
        "angle_fn": lambda c: get_hip_angle(c, "right"),
        "down_thresh": 160,
        "up_thresh": 170,
        "angle_label": "Hip",
        "posture_check": is_body_horizontal,
        "feedback_rules": [
            (lambda a, c: a < 160, "Raise your hips — keep body straight"),
            (lambda a, c: a > 180, "Lower your hips — don't pike"),
        ]
    },
    "sit_up": {
        "angle_fn": lambda c: get_hip_angle(c, "right"),
        "down_thresh": 140,
        "up_thresh": 80,
        "angle_label": "Hip",
        "posture_check": is_body_horizontal,
        "feedback_rules": [
            (lambda a, c: a > 100, "Sit up higher — engage your core"),
        ]
    },
    "leg_raise": {
        "angle_fn": lambda c: get_hip_angle(c, "right"),
        "down_thresh": 160,
        "up_thresh": 90,
        "angle_label": "Hip",
        "posture_check": is_body_horizontal,
        "feedback_rules": [
            (lambda a, c: a > 120, "Raise legs higher"),
        ]
    },
    "tricep_dip": {
        "angle_fn": lambda c: get_elbow_angle(c, "right"),
        "down_thresh": 90,
        "up_thresh": 160,
        "angle_label": "Elbow",
        "posture_check": is_body_vertical,
        "feedback_rules": [
            (lambda a, c: a > 110, "Dip lower — bend elbows more"),
            (lambda a, c: _elbow_flaring(c), "Keep elbows pointing backward"),
        ]
    },
}


# ── Helper posture checks ──────────────────────────────────────────────────────

def _back_not_straight(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        sx, sy = coords[L.RIGHT_SHOULDER]
        hx, hy = coords[L.RIGHT_HIP]
        ax, ay = coords[L.RIGHT_ANKLE]
        # Check vertical alignment: shoulder, hip, ankle should be roughly aligned
        return abs((sx - hx) - (hx - ax)) > 60
    except Exception:
        return False

def _knees_caving(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        lkx, _ = coords[L.LEFT_KNEE]
        rkx, _ = coords[L.RIGHT_KNEE]
        lax, _ = coords[L.LEFT_ANKLE]
        rax, _ = coords[L.RIGHT_ANKLE]
        knee_width = abs(lkx - rkx)
        ankle_width = abs(lax - rax)
        return knee_width < ankle_width * 0.7
    except Exception:
        return False

def _elbow_swinging(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        sx, _ = coords[L.RIGHT_SHOULDER]
        ex, _ = coords[L.RIGHT_ELBOW]
        return abs(sx - ex) > 80
    except Exception:
        return False

def _elbow_flaring(coords):
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    try:
        ex, ey = coords[L.RIGHT_ELBOW]
        wx, wy = coords[L.RIGHT_WRIST]
        return abs(ex - wx) > 60
    except Exception:
        return False


# ── Rep Counter ────────────────────────────────────────────────────────────────

class RepCounter:
    def __init__(self, exercise: str):
        self.exercise = exercise
        self.config = EXERCISE_CONFIG[exercise]
        self.count = 0
        self.stage = None          # "up" or "down"
        self.angle = 0.0
        self.feedback = []

    def update(self, coords) -> bool:
        """
        Process new landmark coords.
        Returns True when a new rep is completed.
        """
        if "posture_check" in self.config:
            if not self.config["posture_check"](coords):
                self.feedback = ["Please get into the correct position for this exercise."]
                return False

        angle = self.config["angle_fn"](coords)
        if angle is None:
            return False

        self.angle = angle
        down_t = self.config["down_thresh"]
        up_t   = self.config["up_thresh"]
        new_rep = False

        # Determine stage transitions
        if up_t > down_t:
            # Exercises where "up" = large angle (push_up, squat, lunge…)
            if angle > up_t:
                self.stage = "up"
            elif angle < down_t and self.stage == "up":
                self.stage = "down"
                self.count += 1
                new_rep = True
        else:
            # Exercises where "up" = small angle (bicep_curl, sit_up…)
            if angle < up_t:
                self.stage = "up"
            elif angle > down_t and self.stage == "up":
                self.stage = "down"
                self.count += 1
                new_rep = True

        # Collect posture feedback
        self.feedback = []
        for rule_fn, msg in self.config["feedback_rules"]:
            try:
                if rule_fn(angle, coords):
                    self.feedback.append(msg)
            except Exception:
                pass

        return new_rep

    def reset(self):
        self.count = 0
        self.stage = None
        self.feedback = []


def estimate_calories(exercise: str, reps: int, weight_kg: float = 70.0) -> float:
    """Rough calorie estimate based on MET, reps, and body weight."""
    met = MET_VALUES.get(exercise, 5.0)
    # Assume ~2 seconds per rep
    duration_hours = (reps * 2) / 3600
    return round(met * weight_kg * duration_hours, 2)
