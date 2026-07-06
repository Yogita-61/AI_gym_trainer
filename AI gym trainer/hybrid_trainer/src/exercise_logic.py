"""
exercise_logic.py  —  Rep counting with strict validation
- Visibility guard: landmarks must be visible (>0.6) before counting
- Angle range guard: full range must be traversed (not just a twitch)
- Hysteresis: stage only changes after holding threshold for 3 frames
"""
from hybrid_trainer.src.angle_utils import (
    elbow_angle, knee_angle, shoulder_angle, hip_angle,
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST,    RIGHT_WRIST,    LEFT_HIP,   RIGHT_HIP,
    LEFT_KNEE,     RIGHT_KNEE,     LEFT_ANKLE, RIGHT_ANKLE,
)

MET = {
    "push_up":        8.0,
    "squat":          5.0,
    "bicep_curl":     3.5,
    "lunge":          4.0,
    "shoulder_press": 6.0,
    "jumping_jack":   8.0,
    "plank":          4.0,
    "sit_up":         5.0,
    "leg_raise":      4.0,
    "tricep_dip":     6.0,
}

# ── Visibility indices required per exercise ──────────────────────────────────
# Rep only counts when ALL these landmarks are clearly visible
VISIBILITY_REQUIRED = {
    "push_up":        [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
    "squat":          [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE],
    "bicep_curl":     [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
    "lunge":          [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE],
    "shoulder_press": [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
    "jumping_jack":   [RIGHT_SHOULDER, RIGHT_ELBOW],
    "plank":          [RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE],
    "sit_up":         [RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE],
    "leg_raise":      [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE],
    "tricep_dip":     [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
}

# ── Posture helpers ───────────────────────────────────────────────────────────
def _lx(lm, idx, w): return lm[idx].x * w
def _ly(lm, idx, h): return lm[idx].y * h

def _back_bent(lm, w, h):
    try:
        sx = _lx(lm, RIGHT_SHOULDER, w); hx = _lx(lm, RIGHT_HIP, w)
        ax = _lx(lm, RIGHT_ANKLE, w)
        return abs((sx - hx) - (hx - ax)) > 60
    except Exception: return False

def _knees_caving(lm, w, h):
    try:
        lkx = _lx(lm, LEFT_KNEE, w);  rkx = _lx(lm, RIGHT_KNEE, w)
        lax = _lx(lm, LEFT_ANKLE, w); rax = _lx(lm, RIGHT_ANKLE, w)
        return abs(lkx - rkx) < abs(lax - rax) * 0.7
    except Exception: return False

def _elbow_swinging(lm, w, h):
    try: return abs(_lx(lm, RIGHT_SHOULDER, w) - _lx(lm, RIGHT_ELBOW, w)) > 80
    except Exception: return False

def _elbow_flaring(lm, w, h):
    try: return abs(_lx(lm, RIGHT_ELBOW, w) - _lx(lm, RIGHT_WRIST, w)) > 60
    except Exception: return False

def _hips_sagging(lm, w, h):
    try:
        sy = _ly(lm, RIGHT_SHOULDER, h); hy = _ly(lm, RIGHT_HIP, h)
        ay = _ly(lm, RIGHT_ANKLE, h)
        return hy > (sy + ay) / 2 + 30
    except Exception: return False


# ── Exercise config ───────────────────────────────────────────────────────────
# min_range: minimum angle swing required to count a rep (prevents twitches)
EXERCISES = {
    "push_up": {
        "label": "Push-Up",
        "angle_fn": lambda lm, w, h: elbow_angle(lm, w, h, "right"),
        "down_thresh": 90, "up_thresh": 160, "min_range": 60,
        "angle_label": "Elbow",
        "feedback": [
            (lambda a, lm, w, h: a > 100,              "Go lower — bend elbows past 90"),
            (lambda a, lm, w, h: _back_bent(lm, w, h), "Keep your back straight"),
            (lambda a, lm, w, h: a < 155,              "Full extension needed on the way up"),
        ],
    },
    "squat": {
        "label": "Squat",
        "angle_fn": lambda lm, w, h: knee_angle(lm, w, h, "right"),
        "down_thresh": 90, "up_thresh": 160, "min_range": 60,
        "angle_label": "Knee",
        "feedback": [
            (lambda a, lm, w, h: a > 100,                  "Go lower — squat past 90 deg"),
            (lambda a, lm, w, h: _knees_caving(lm, w, h),  "Push knees outward"),
            (lambda a, lm, w, h: _back_bent(lm, w, h),     "Keep your back straight"),
        ],
    },
    "bicep_curl": {
        "label": "Bicep Curl",
        "angle_fn": lambda lm, w, h: elbow_angle(lm, w, h, "right"),
        "down_thresh": 150, "up_thresh": 50, "min_range": 80,
        "angle_label": "Elbow",
        "feedback": [
            (lambda a, lm, w, h: a > 60,                      "Curl higher — squeeze the bicep"),
            (lambda a, lm, w, h: _elbow_swinging(lm, w, h),   "Keep elbow fixed at side"),
        ],
    },
    "lunge": {
        "label": "Lunge",
        "angle_fn": lambda lm, w, h: knee_angle(lm, w, h, "right"),
        "down_thresh": 90, "up_thresh": 160, "min_range": 60,
        "angle_label": "Knee",
        "feedback": [
            (lambda a, lm, w, h: a > 110,              "Lunge deeper — lower your knee"),
            (lambda a, lm, w, h: _back_bent(lm, w, h), "Keep your torso upright"),
        ],
    },
    "shoulder_press": {
        "label": "Shoulder Press",
        "angle_fn": lambda lm, w, h: elbow_angle(lm, w, h, "right"),
        "down_thresh": 90, "up_thresh": 160, "min_range": 60,
        "angle_label": "Elbow",
        "feedback": [
            (lambda a, lm, w, h: a < 80,  "Lower the weight more before pressing"),
            (lambda a, lm, w, h: a > 170, "Don't fully lock out elbows"),
        ],
    },
    "jumping_jack": {
        "label": "Jumping Jack",
        "angle_fn": lambda lm, w, h: shoulder_angle(lm, w, h, "right"),
        "down_thresh": 30, "up_thresh": 130, "min_range": 80,
        "angle_label": "Shoulder",
        "feedback": [
            (lambda a, lm, w, h: a < 100, "Raise arms higher"),
        ],
    },
    "plank": {
        "label": "Plank",
        "angle_fn": lambda lm, w, h: hip_angle(lm, w, h, "right"),
        "down_thresh": 160, "up_thresh": 175, "min_range": 10,
        "angle_label": "Hip",
        "feedback": [
            (lambda a, lm, w, h: _hips_sagging(lm, w, h), "Raise hips — keep body straight"),
            (lambda a, lm, w, h: a > 185,                  "Lower hips — don't pike up"),
        ],
    },
    "sit_up": {
        "label": "Sit-Up",
        "angle_fn": lambda lm, w, h: hip_angle(lm, w, h, "right"),
        "down_thresh": 140, "up_thresh": 80, "min_range": 50,
        "angle_label": "Hip",
        "feedback": [
            (lambda a, lm, w, h: a > 100, "Sit up higher — engage your core"),
        ],
    },
    "leg_raise": {
        "label": "Leg Raise",
        "angle_fn": lambda lm, w, h: hip_angle(lm, w, h, "right"),
        "down_thresh": 160, "up_thresh": 90, "min_range": 60,
        "angle_label": "Hip",
        "feedback": [
            (lambda a, lm, w, h: a > 120, "Raise legs higher"),
        ],
    },
    "tricep_dip": {
        "label": "Tricep Dip",
        "angle_fn": lambda lm, w, h: elbow_angle(lm, w, h, "right"),
        "down_thresh": 90, "up_thresh": 160, "min_range": 60,
        "angle_label": "Elbow",
        "feedback": [
            (lambda a, lm, w, h: a > 110,                   "Dip lower — bend elbows more"),
            (lambda a, lm, w, h: _elbow_flaring(lm, w, h),  "Keep elbows pointing back"),
        ],
    },
}


# ── Rep Counter ───────────────────────────────────────────────────────────────
class RepCounter:
    """
    Strict rep counter:
    - Requires landmark visibility > 0.6
    - Requires full angle range traversal (min_range)
    - Hysteresis: stage confirmed after 3 consecutive frames
    """
    HYSTERESIS = 3   # frames to hold before confirming stage change

    def __init__(self, exercise_key: str):
        if exercise_key not in EXERCISES:
            raise ValueError(f"Unknown exercise: '{exercise_key}'")
        self.key       = exercise_key
        self.config    = EXERCISES[exercise_key]
        self.count     = 0
        self.stage     = None
        self.angle     = 0.0
        self.vertex    = (0, 0)
        self.feedback  = []
        # Strict tracking
        self._peak_up   = None   # best angle seen in "up" direction
        self._peak_down = None   # best angle seen in "down" direction
        self._stage_buf = []     # hysteresis buffer

    def _landmarks_visible(self, landmarks) -> bool:
        """All required landmarks must have visibility > 0.6."""
        required = VISIBILITY_REQUIRED.get(self.key, [])
        for idx in required:
            try:
                if landmarks[idx].visibility < 0.6:
                    return False
            except Exception:
                return False
        return True

    def update(self, landmarks, w: int, h: int) -> bool:
        # Visibility gate — ignore frame if body not clearly visible
        if not self._landmarks_visible(landmarks):
            return False

        try:
            result = self.config["angle_fn"](landmarks, w, h)
        except Exception:
            return False
        if result is None:
            return False

        self.angle, self.vertex = result
        down_t    = self.config["down_thresh"]
        up_t      = self.config["up_thresh"]
        min_range = self.config["min_range"]
        new_rep   = False

        if up_t > down_t:
            # up = large angle (push_up, squat …)
            # Track peak angles
            if self._peak_up is None or self.angle > self._peak_up:
                self._peak_up = self.angle
            if self._peak_down is None or self.angle < self._peak_down:
                self._peak_down = self.angle

            # Hysteresis stage detection
            if self.angle > up_t:
                self._stage_buf.append("up")
            elif self.angle < down_t:
                self._stage_buf.append("down")
            else:
                self._stage_buf = []

            if len(self._stage_buf) >= self.HYSTERESIS:
                new_stage = self._stage_buf[-1]
                # Only count rep when transitioning up→down AND range was sufficient
                if (new_stage == "down" and self.stage == "up"
                        and self._peak_up is not None
                        and self._peak_down is not None
                        and (self._peak_up - self._peak_down) >= min_range):
                    self.stage = "down"
                    self.count += 1
                    new_rep = True
                    self._peak_up = None
                    self._peak_down = None
                elif new_stage == "up" and self.stage != "up":
                    self.stage = "up"
                    self._peak_up = None
                    self._peak_down = None
                self._stage_buf = []

        else:
            # up = small angle (bicep_curl, sit_up …)
            if self._peak_up is None or self.angle < self._peak_up:
                self._peak_up = self.angle
            if self._peak_down is None or self.angle > self._peak_down:
                self._peak_down = self.angle

            if self.angle < up_t:
                self._stage_buf.append("up")
            elif self.angle > down_t:
                self._stage_buf.append("down")
            else:
                self._stage_buf = []

            if len(self._stage_buf) >= self.HYSTERESIS:
                new_stage = self._stage_buf[-1]
                if (new_stage == "down" and self.stage == "up"
                        and self._peak_up is not None
                        and self._peak_down is not None
                        and (self._peak_down - self._peak_up) >= min_range):
                    self.stage = "down"
                    self.count += 1
                    new_rep = True
                    self._peak_up = None
                    self._peak_down = None
                elif new_stage == "up" and self.stage != "up":
                    self.stage = "up"
                    self._peak_up = None
                    self._peak_down = None
                self._stage_buf = []

        # Posture feedback
        self.feedback = []
        for cond_fn, msg in self.config["feedback"]:
            try:
                if cond_fn(self.angle, landmarks, w, h):
                    self.feedback.append(msg)
            except Exception:
                pass

        return new_rep

    def reset(self):
        self.count      = 0
        self.stage      = None
        self.feedback   = []
        self._peak_up   = None
        self._peak_down = None
        self._stage_buf = []


def estimate_calories(exercise_key: str, reps: int, weight_kg: float = 70.0) -> float:
    met = MET.get(exercise_key, 5.0)
    return round(met * weight_kg * (reps * 2 / 3600), 2)
