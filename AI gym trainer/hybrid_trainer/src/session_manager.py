"""
session_manager.py
Saves and loads workout session data to/from CSV and JSON files.
"""
import csv
import json
import os
from datetime import datetime

# Resolve data directory relative to this file
_BASE     = os.path.dirname(os.path.dirname(__file__))   # hybrid_trainer/
DATA_DIR  = os.path.join(_BASE, "data")
CSV_FILE  = os.path.join(DATA_DIR, "workout_history.csv")
JSON_FILE = os.path.join(DATA_DIR, "workout_history.json")

FIELDS = [
    "timestamp", "name", "goal", "exercise",
    "target_reps", "completed_reps", "calories", "duration_sec"
]


def _init_files():
    """Create data directory and empty files if they don't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    if not os.path.exists(JSON_FILE):
        with open(JSON_FILE, "w") as f:
            json.dump([], f)


def save_session(name: str, goal: str, exercise: str,
                 target_reps: int, completed_reps: int,
                 calories: float, duration_sec: float) -> dict:
    """Append a workout record to both CSV and JSON."""
    _init_files()
    record = {
        "timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name":           name,
        "goal":           goal.replace("_", " ").title(),
        "exercise":       exercise.replace("_", " ").title(),
        "target_reps":    target_reps,
        "completed_reps": completed_reps,
        "calories":       calories,
        "duration_sec":   round(duration_sec, 1),
    }
    # Append to CSV
    with open(CSV_FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(record)
    # Append to JSON
    with open(JSON_FILE, "r+") as f:
        data = json.load(f)
        data.append(record)
        f.seek(0)
        json.dump(data, f, indent=2)
    return record


def load_history() -> list:
    """Return all saved workout records as a list of dicts."""
    _init_files()
    with open(JSON_FILE) as f:
        return json.load(f)
