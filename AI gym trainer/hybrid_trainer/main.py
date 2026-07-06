"""
main.py  —  Hybrid AI Gym Trainer
==========================================
Combines YOLOv8 (person + equipment detection)
with MediaPipe Pose (33-point body tracking)
into a unified real-time exercise coaching pipeline.

Run:  python run_hybrid.py
"""
import cv2
import sys
import time
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from hybrid_trainer.src.yolo_detector  import YOLODetector
from hybrid_trainer.src.pose_tracker   import PoseTracker
from hybrid_trainer.src.exercise_logic import RepCounter, EXERCISES, estimate_calories
from hybrid_trainer.src.session_manager import save_session
from hybrid_trainer.src.voice_feedback  import VoiceFeedback
from hybrid_trainer.src.ui_renderer     import (
    draw_monitor, draw_completion, draw_no_person, draw_yolo_status
)

# ── Exercise menu ─────────────────────────────────────────────────────────────
EXERCISE_KEYS  = list(EXERCISES.keys())
EXERCISE_NAMES = [EXERCISES[k]["label"] for k in EXERCISE_KEYS]
GOALS          = ["weight_loss", "muscle_gain", "general_fitness"]


# ── User input ────────────────────────────────────────────────────────────────

def collect_user_info():
    """Interactive terminal prompt to collect user profile."""
    print("\n" + "=" * 55)
    print("   HYBRID AI GYM TRAINER  (YOLO + MediaPipe)")
    print("=" * 55)

    name = input("\nEnter your name: ").strip() or "Athlete"

    print("\nFitness Goals:")
    for i, g in enumerate(GOALS, 1):
        print(f"  {i}. {g.replace('_', ' ').title()}")
    g_in = input("Select goal (1-3): ").strip()
    goal = GOALS[int(g_in) - 1] if g_in.isdigit() and 1 <= int(g_in) <= 3 else GOALS[2]

    print("\nAvailable Exercises:")
    for i, name_ex in enumerate(EXERCISE_NAMES, 1):
        print(f"  {i:2}. {name_ex}")
    e_in = input(f"Select exercise (1-{len(EXERCISE_KEYS)}): ").strip()
    ex_idx  = (int(e_in) - 1) if e_in.isdigit() and 1 <= int(e_in) <= len(EXERCISE_KEYS) else 0
    exercise = EXERCISE_KEYS[ex_idx]

    reps_in = input("\nTarget repetitions: ").strip()
    target  = int(reps_in) if reps_in.isdigit() and int(reps_in) > 0 else 10

    print(f"\nReady!  {EXERCISES[exercise]['label']}  x{target} reps")
    print("Controls: Q = quit   R = reset   F = fullscreen\n")

    return {"name": name, "goal": goal, "exercise": exercise}, target


# ── Camera setup ──────────────────────────────────────────────────────────────

def open_camera(index: int = 0):
    """Open webcam with error handling."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera connection.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(user: dict, target_reps: int):
    """
    Main video loop.
    Pipeline per frame:
      1. Capture frame
      2. YOLO  → detect person + equipment
      3. MediaPipe → detect 33 pose landmarks
      4. RepCounter → update angle, stage, count, feedback
      5. UI renderer → draw monitor panel
      6. Voice feedback → speak rep count / posture corrections
    """
    # ── Initialise components ─────────────────────────────────────────────────
    yolo    = YOLODetector(model_path="yolov8n.pt", conf=0.45)
    pose    = PoseTracker(detection_conf=0.7, tracking_conf=0.7)
    counter = RepCounter(user["exercise"])
    voice   = VoiceFeedback()
    cap     = open_camera()

    # ── YOLO equipment suggestion ─────────────────────────────────────────────
    # Run one warm-up frame to check for equipment
    ret, warm = cap.read()
    if ret:
        yolo.detect(warm)
        suggestion = yolo.suggest_exercise()
        if suggestion and suggestion != user["exercise"]:
            print(f"[YOLO] Equipment detected — suggested exercise: "
                  f"{EXERCISES[suggestion]['label']}")
            voice.say(f"Equipment detected. Consider doing {EXERCISES[suggestion]['label']}")

    # ── Window setup ──────────────────────────────────────────────────────────
    cv2.namedWindow("Hybrid AI Gym Trainer", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Hybrid AI Gym Trainer",
                          cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    start_time = time.time()
    completed  = False
    saved      = False

    # ── Frame loop ────────────────────────────────────────────────────────────
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        frame   = cv2.flip(frame, 1)
        elapsed = time.time() - start_time

        # ── Step 1: YOLO detection ────────────────────────────────────────────
        frame = yolo.detect(frame)

        # ── Step 2: MediaPipe pose tracking ──────────────────────────────────
        h, w = frame.shape[:2]
        pose.process(frame)
        frame = pose.draw(frame)

        # ── Step 3: Exercise logic (only when pose detected) ──────────────────
        if pose.detected and pose.landmarks:
            new_rep = counter.update(pose.landmarks, w, h)

            # Voice: count each rep
            if new_rep:
                voice.say(str(counter.count))

            # Voice: posture correction (first message only, no spam)
            if counter.feedback:
                voice.say(counter.feedback[0])

            # Check completion
            if counter.count >= target_reps and not completed:
                completed = True
                voice.say(f"Excellent work {user['name']}! Workout complete!")

        # ── Step 4: Draw UI ───────────────────────────────────────────────────
        if completed:
            frame = draw_completion(frame, user, counter, elapsed)
            if not saved:
                _save(user, target_reps, counter, elapsed)
                saved = True
        else:
            # Warn if YOLO sees no person
            if not yolo.person_detected:
                frame = draw_no_person(frame)

            frame = draw_monitor(frame, user, counter, target_reps, elapsed, yolo)
            frame = draw_yolo_status(frame, yolo)

        cv2.imshow("Hybrid AI Gym Trainer", frame)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            if not saved:
                _save(user, target_reps, counter, elapsed)
            break
        elif key == ord("r"):
            counter.reset()
            start_time = time.time()
            completed  = False
            saved      = False
        elif key == ord("f"):
            cv2.setWindowProperty("Hybrid AI Gym Trainer",
                                  cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cap.release()
    cv2.destroyAllWindows()
    voice.stop()
    print("\nSession saved. Run 'python run_dashboard.py' to view history.")


def _save(user, target_reps, counter, elapsed):
    cal = estimate_calories(user["exercise"], counter.count)
    save_session(
        user["name"], user["goal"], user["exercise"],
        target_reps, counter.count, cal, elapsed
    )
