"""
UI Renderer Module
Draws the full-screen workout monitor panel on the OpenCV frame.
"""
import cv2
import numpy as np

FONT       = cv2.FONT_HERSHEY_SIMPLEX
GREEN      = (0, 255, 0)
RED        = (0, 60, 255)
YELLOW     = (0, 220, 255)
WHITE      = (255, 255, 255)
DARK       = (30, 30, 30)
PANEL_BG   = (45, 45, 45)
ACCENT     = (0, 200, 255)


def _rect(frame, x1, y1, x2, y2, color, alpha=0.6):
    """Draw a semi-transparent filled rectangle."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


def _text(frame, txt, x, y, scale=0.65, color=WHITE, thickness=2):
    cv2.putText(frame, txt, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_monitor(frame, user: dict, counter, target_reps: int, elapsed: float):
    """
    Draws the right-side monitor panel.
    user   : {"name", "goal", "exercise"}
    counter: RepCounter instance
    """
    h, w = frame.shape[:2]
    pw = 380          # panel width
    px = w - pw       # panel x start

    # Panel background
    _rect(frame, px, 0, w, h, PANEL_BG, alpha=0.85)
    cv2.line(frame, (px, 0), (px, h), ACCENT, 3)

    # ── Header ──────────────────────────────────────────────────────────────
    _rect(frame, px, 0, w, 60, (20, 20, 20), alpha=0.95)
    _text(frame, "AI GYM TRAINER", px + 60, 40, 0.85, ACCENT, 2)

    # ── User info ───────────────────────────────────────────────────────────
    _text(frame, f"Athlete : {user['name']}", px + 15, 90, 0.6, WHITE)
    _text(frame, f"Goal    : {user['goal'].replace('_',' ').title()}", px + 15, 118, 0.6, WHITE)
    _text(frame, f"Exercise: {user['exercise'].replace('_',' ').title()}", px + 15, 146, 0.6, YELLOW)

    # ── Rep counter box ─────────────────────────────────────────────────────
    _rect(frame, px + 10, 165, w - 10, 295, (20, 20, 20), alpha=0.9)
    _text(frame, "REPS", px + 140, 200, 0.75, WHITE, 2)
    rep_color = GREEN if counter.count < target_reps else ACCENT
    _text(frame, str(counter.count), px + 130, 275, 3.0, rep_color, 5)

    # Progress bar
    progress = min(counter.count / max(target_reps, 1), 1.0)
    bar_x1, bar_y1, bar_x2, bar_y2 = px + 10, 305, w - 10, 325
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (80, 80, 80), -1)
    cv2.rectangle(frame, (bar_x1, bar_y1),
                  (int(bar_x1 + (bar_x2 - bar_x1) * progress), bar_y2), GREEN, -1)
    _text(frame, f"{counter.count}/{target_reps}", px + 140, 350, 0.65, WHITE)

    # ── Stage & Angle ────────────────────────────────────────────────────────
    stage_color = ACCENT if counter.stage == "up" else YELLOW
    _text(frame, f"Stage : {(counter.stage or 'START').upper()}", px + 15, 385, 0.7, stage_color, 2)
    _text(frame, f"{counter.config['angle_label']} Angle: {int(counter.angle)}\u00b0",
          px + 15, 415, 0.7, YELLOW, 2)

    # ── Timer & Calories ────────────────────────────────────────────────────
    mins, secs = divmod(int(elapsed), 60)
    _text(frame, f"Time  : {mins:02d}:{secs:02d}", px + 15, 450, 0.65, WHITE)

    from trainer.src.exercise_logic import estimate_calories
    cal = estimate_calories(user["exercise"], counter.count)
    _text(frame, f"Calories: ~{cal} kcal", px + 15, 478, 0.65, WHITE)

    # ── Feedback panel ───────────────────────────────────────────────────────
    _rect(frame, px + 10, 495, w - 10, h - 60, (60, 20, 20), alpha=0.85)
    _text(frame, "FEEDBACK", px + 120, 520, 0.65, WHITE, 2)

    if counter.feedback:
        y = 548
        for msg in counter.feedback[:4]:
            # Word-wrap at ~28 chars
            for i in range(0, len(msg), 28):
                _text(frame, msg[i:i+28], px + 15, y, 0.5, RED, 1)
                y += 26
    else:
        _text(frame, "GOOD FORM!", px + 100, 555, 0.75, GREEN, 2)

    # ── Controls hint ────────────────────────────────────────────────────────
    _rect(frame, px, h - 55, w, h, (20, 20, 20), alpha=0.95)
    _text(frame, "Q: Quit   R: Reset   F: Fullscreen", px + 20, h - 25, 0.5, WHITE, 1)

    return frame


def draw_completion(frame, user, counter, elapsed):
    """Overlay shown when target reps are reached."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    from trainer.src.exercise_logic import estimate_calories
    cal = estimate_calories(user["exercise"], counter.count)
    mins, secs = divmod(int(elapsed), 60)

    lines = [
        ("WORKOUT COMPLETE!", 1.4, ACCENT),
        (f"Great job, {user['name']}!", 0.9, WHITE),
        ("", 0.5, WHITE),
        (f"Exercise : {user['exercise'].replace('_',' ').title()}", 0.8, YELLOW),
        (f"Reps Done: {counter.count}", 0.8, GREEN),
        (f"Time     : {mins:02d}:{secs:02d}", 0.8, WHITE),
        (f"Calories : ~{cal} kcal", 0.8, WHITE),
        ("", 0.5, WHITE),
        ("Press Q to quit or R to restart", 0.65, WHITE),
    ]
    y = h // 2 - len(lines) * 25
    for txt, scale, color in lines:
        if txt:
            (tw, th), _ = cv2.getTextSize(txt, FONT, scale, 2)
            cv2.putText(frame, txt, ((w - tw) // 2, y), FONT, scale, color, 2, cv2.LINE_AA)
        y += int(scale * 55)

    return frame
