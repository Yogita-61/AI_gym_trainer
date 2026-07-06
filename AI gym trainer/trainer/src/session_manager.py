"""
Session Manager
Saves and loads workout session data (CSV + JSON).
"""
import csv
import json
import os
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_FILE  = os.path.join(DATA_DIR, "workout_history.csv")
JSON_FILE = os.path.join(DATA_DIR, "workout_history.json")

CSV_FIELDS = ["timestamp", "name", "goal", "exercise", "target_reps",
              "completed_reps", "calories", "duration_sec"]


def _ensure_files():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()
    if not os.path.exists(JSON_FILE):
        with open(JSON_FILE, "w") as f:
            json.dump([], f)


def save_session(name, goal, exercise, target_reps, completed_reps,
                 calories, duration_sec):
    _ensure_files()
    record = {
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name":          name,
        "goal":          goal,
        "exercise":      exercise.replace("_", " ").title(),
        "target_reps":   target_reps,
        "completed_reps": completed_reps,
        "calories":      calories,
        "duration_sec":  round(duration_sec, 1),
    }
    # CSV
    with open(CSV_FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(record)
    # JSON
    with open(JSON_FILE, "r+") as f:
        data = json.load(f)
        data.append(record)
        f.seek(0)
        json.dump(data, f, indent=2)
    return record


def load_history():
    _ensure_files()
    with open(JSON_FILE) as f:
        return json.load(f)
