"""
Personalized AI Gym Trainer — Main Entry Point
Run: python run_trainer.py
"""
import cv2
import time
import sys
import os
import random

sys.path.insert(0, os.path.dirname(__file__))

from ai_companion import ENCOURAGEMENT

from trainer.src.pose_detector   import PoseDetector
from trainer.src.exercise_logic  import RepCounter, EXERCISE_CONFIG, estimate_calories
from trainer.src.session_manager import save_session
from trainer.src.voice_feedback  import VoiceFeedback
from trainer.src.ui_renderer     import draw_monitor, draw_completion

# ── Exercise display names ────────────────────────────────────────────────────
EXERCISE_KEYS = list(EXERCISE_CONFIG.keys())
EXERCISE_NAMES = [k.replace("_", " ").title() for k in EXERCISE_KEYS]

GOALS = ["weight_loss", "muscle_gain", "general_fitness"]


def ask_user_info():
    """Collect user profile from terminal."""
    print("\n" + "="*50)
    print("   ** PERSONALIZED AI GYM TRAINER **")
    print("="*50)

    name = input("\nEnter your name: ").strip() or "Athlete"

    print("\nFitness Goals:")
    for i, g in enumerate(GOALS, 1):
        print(f"  {i}. {g.replace('_', ' ').title()}")
    g_choice = input("Select goal (1-3): ").strip()
    goal = GOALS[int(g_choice) - 1] if g_choice.isdigit() and 1 <= int(g_choice) <= 3 else GOALS[2]

    print("\nExercises:")
    for i, name_ex in enumerate(EXERCISE_NAMES, 1):
        print(f"  {i:2}. {name_ex}")
    e_choice = input(f"Select exercise (1-{len(EXERCISE_KEYS)}): ").strip()
    ex_idx = int(e_choice) - 1 if e_choice.isdigit() and 1 <= int(e_choice) <= len(EXERCISE_KEYS) else 0
    exercise = EXERCISE_KEYS[ex_idx]

    reps = input("\nTarget repetitions: ").strip()
    target_reps = int(reps) if reps.isdigit() and int(reps) > 0 else 10

    print(f"\nReady! Exercise: {exercise.replace('_',' ').title()} | Target: {target_reps} reps")
    print("Press F for fullscreen, R to reset, Q to quit.\n")

    return {
        "name":     name,
        "goal":     goal,
        "exercise": exercise,
    }, target_reps


def main():
    user, target_reps = ask_user_info()

    detector = PoseDetector()
    counter  = RepCounter(user["exercise"])
    voice    = VoiceFeedback()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("AI Gym Trainer", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("AI Gym Trainer", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    start_time = time.time()
    completed  = False
    saved      = False

    voice.say(f"Hey {user['name']}! Let's start doing {user['exercise'].replace('_', ' ')}s! Target is {target_reps} reps.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        elapsed = time.time() - start_time
        results = detector.detect(frame)
        frame   = detector.draw_landmarks(frame, results)
        coords  = detector.get_landmark_coords(results, frame.shape)

        if coords:
            new_rep = counter.update(coords)

            # Voice: rep milestone and AI companion words
            if new_rep:
                if counter.count >= target_reps and not completed:
                    completed = True
                    voice.say(f"{counter.count}! Great job {user['name']}! Workout complete!")
                elif counter.count % 3 == 0:
                    phrase = random.choice(ENCOURAGEMENT).format(name=user['name'])
                    voice.say(f"{counter.count}! {phrase}")
                else:
                    voice.say(f"{counter.count}")

            # Voice: posture feedback (if no new rep to avoid overlapping)
            elif counter.feedback:
                voice.say(counter.feedback[0])

        # Draw UI
        if completed:
            frame = draw_completion(frame, user, counter, elapsed)
            if not saved:
                cal = estimate_calories(user["exercise"], counter.count)
                save_session(
                    user["name"], user["goal"], user["exercise"],
                    target_reps, counter.count, cal, elapsed
                )
                saved = True
        else:
            frame = draw_monitor(frame, user, counter, target_reps, elapsed)

        cv2.imshow("AI Gym Trainer", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            # Save partial session on quit
            if not saved:
                cal = estimate_calories(user["exercise"], counter.count)
                save_session(
                    user["name"], user["goal"], user["exercise"],
                    target_reps, counter.count, cal, elapsed
                )
            break
        elif key == ord("r"):
            counter.reset()
            start_time = time.time()
            completed  = False
            saved      = False
        elif key == ord("f"):
            cv2.setWindowProperty("AI Gym Trainer", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)

    cap.release()
    cv2.destroyAllWindows()
    voice.stop()
    print("\nSession saved. Run 'python run_dashboard.py' to view history.")


if __name__ == "__main__":
    main()
