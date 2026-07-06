"""
ui_renderer.py
Draws the complete full-screen workout monitor on the OpenCV frame.
Includes: YOLO status bar, rep counter, angle display, progress bar,
posture feedback panel, and workout-complete overlay.
"""
import cv2
import numpy as np

# ── Colour palette ────────────────────────────────────────────────────────────
GREEN   = (0, 220, 80)
RED     = (0, 60, 220)
YELLOW  = (0, 210, 255)
CYAN    = (255, 210, 0)
WHITE   = (255, 255, 255)
DARK    = (20, 20, 20)
PANEL   = (38, 38, 38)
ACCENT  = (0, 180, 255)
ORANGE  = (0, 140, 255)
FONT    = cv2.FONT_HERSHEY_SIMPLEX


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.72):
    """Semi-transparent filled rectangle."""
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return
    solid = np.full_like(roi, color)
    cv2.addWeighted(solid, alpha, roi, 1 - alpha, 0, roi)
    frame[y1:y2, x1:x2] = roi
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)


def _txt(frame, text, x, y, scale=0.60, color=WHITE, thickness=1):
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _txt_center(frame, text, y, scale=0.75, color=WHITE, thickness=2):
    w = frame.shape[1]
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(frame, text, ((w - tw) // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _progress_bar(frame, x1, y1, x2, y2, progress, fg=GREEN, bg=(70, 70, 70)):
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
    fill_x = int(x1 + (x2 - x1) * min(progress, 1.0))
    if fill_x > x1:
        cv2.rectangle(frame, (x1, y1), (fill_x, y2), fg, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 1)


def _angle_badge(frame, angle, vertex, label):
    """Draw angle value near the joint vertex."""
    if vertex and angle:
        x, y = vertex
        text = f"{int(angle)}"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
        cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + 4), DARK, -1)
        cv2.putText(frame, text, (x, y), FONT, 0.55, YELLOW, 1, cv2.LINE_AA)


# ── YOLO status bar (top-left strip) ─────────────────────────────────────────

def draw_yolo_status(frame, yolo):
    """
    Draws a compact YOLO detection status bar at the top-left of the frame.
    Shows person detection state and any equipment found.
    """
    h, w = frame.shape[:2]
    bar_h = 38
    _alpha_rect(frame, 0, 0, 420, bar_h, DARK, alpha=0.85)

    # Person indicator
    p_color = GREEN if yolo.person_detected else RED
    p_label = "Person: DETECTED" if yolo.person_detected else "Person: NOT FOUND"
    cv2.circle(frame, (18, 19), 7, p_color, -1)
    _txt(frame, p_label, 32, 25, 0.55, p_color, 1)

    # Equipment indicator
    if yolo.equipment_detected:
        cv2.circle(frame, (230, 19), 7, ORANGE, -1)
        _txt(frame, f"Equip: {yolo.equipment_label}", 244, 25, 0.55, ORANGE, 1)
    else:
        cv2.circle(frame, (230, 19), 7, (80, 80, 80), -1)
        _txt(frame, "Equip: none", 244, 25, 0.55, (130, 130, 130), 1)

    return frame


# ── Main monitor panel (right side) ──────────────────────────────────────────

def draw_monitor(frame, user: dict, counter, target_reps: int,
                 elapsed: float, yolo=None):
    """
    Draws the right-side workout monitor panel.

    Args:
        frame       : BGR video frame
        user        : {"name", "goal", "exercise"}
        counter     : RepCounter instance
        target_reps : int
        elapsed     : seconds since workout started
        yolo        : YOLODetector instance (optional, for status bar)
    """
    h, w = frame.shape[:2]
    PW  = 390          # panel width
    PX  = w - PW       # panel left edge
    PAD = 14

    # ── Panel background ──────────────────────────────────────────────────────
    _alpha_rect(frame, PX, 0, w, h, (28, 28, 28), alpha=0.88)
    cv2.line(frame, (PX, 0), (PX, h), ACCENT, 3)

    # ── Header ────────────────────────────────────────────────────────────────
    _alpha_rect(frame, PX, 0, w, 52, DARK, alpha=0.95)
    _txt(frame, "HYBRID AI GYM TRAINER", PX + 40, 34, 0.75, ACCENT, 2)

    y = 75
    # ── User info ─────────────────────────────────────────────────────────────
    _txt(frame, f"Athlete : {user['name']}", PX + PAD, y);       y += 26
    _txt(frame, f"Goal    : {user['goal'].replace('_',' ').title()}",
         PX + PAD, y, color=WHITE);                               y += 26
    _txt(frame, f"Exercise: {counter.config['label']}",
         PX + PAD, y, color=YELLOW, thickness=2);                 y += 32

    # ── Rep counter box ───────────────────────────────────────────────────────
    box_y1, box_y2 = y, y + 120
    _alpha_rect(frame, PX + PAD, box_y1, w - PAD, box_y2, DARK, alpha=0.9)
    cv2.rectangle(frame, (PX + PAD, box_y1), (w - PAD, box_y2), ACCENT, 2)

    _txt(frame, "REPS", PX + 155, box_y1 + 28, 0.70, WHITE, 2)

    rep_color = GREEN if counter.count < target_reps else CYAN
    rep_str   = str(counter.count)
    (rw, _), _ = cv2.getTextSize(rep_str, FONT, 3.2, 5)
    cv2.putText(frame, rep_str,
                (PX + (PW - rw) // 2, box_y2 - 14),
                FONT, 3.2, rep_color, 5, cv2.LINE_AA)
    y = box_y2 + 10

    # ── Progress bar ──────────────────────────────────────────────────────────
    progress = counter.count / max(target_reps, 1)
    _progress_bar(frame, PX + PAD, y, w - PAD, y + 18, progress)
    _txt(frame, f"{counter.count} / {target_reps} reps",
         PX + 130, y + 14, 0.52, WHITE)
    y += 30

    # ── Stage & angle ─────────────────────────────────────────────────────────
    stage_color = CYAN if counter.stage == "up" else ORANGE
    stage_txt   = (counter.stage or "START").upper()
    _txt(frame, f"Stage : {stage_txt}", PX + PAD, y, 0.68, stage_color, 2); y += 28
    _txt(frame, f"{counter.config['angle_label']} Angle : {int(counter.angle)} deg",
         PX + PAD, y, 0.68, YELLOW, 2);                                      y += 28

    # Draw angle badge on the joint in the video area
    _angle_badge(frame, counter.angle, counter.vertex,
                 counter.config["angle_label"])

    # ── Timer & calories ──────────────────────────────────────────────────────
    mins, secs = divmod(int(elapsed), 60)
    _txt(frame, f"Time    : {mins:02d}:{secs:02d}", PX + PAD, y, 0.62, WHITE); y += 26

    from hybrid_trainer.src.exercise_logic import estimate_calories
    cal = estimate_calories(user["exercise"], counter.count)
    _txt(frame, f"Calories: ~{cal} kcal", PX + PAD, y, 0.62, WHITE);          y += 32

    # ── YOLO status (mini) ────────────────────────────────────────────────────
    if yolo is not None:
        _alpha_rect(frame, PX + PAD, y, w - PAD, y + 46, (20, 20, 40), alpha=0.85)
        cv2.rectangle(frame, (PX + PAD, y), (w - PAD, y + 46), ACCENT, 1)
        _txt(frame, "YOLO DETECTION", PX + 100, y + 16, 0.55, ACCENT)
        p_c = GREEN if yolo.person_detected else RED
        e_c = ORANGE if yolo.equipment_detected else (80, 80, 80)
        _txt(frame, f"Person: {'YES' if yolo.person_detected else 'NO'}",
             PX + PAD + 4, y + 38, 0.52, p_c)
        eq_lbl = yolo.equipment_label if yolo.equipment_detected else "none"
        _txt(frame, f"Equip : {eq_lbl}", PX + 200, y + 38, 0.52, e_c)
        y += 56

    # ── Feedback panel ────────────────────────────────────────────────────────
    fb_y1 = y
    fb_y2 = h - 48
    _alpha_rect(frame, PX + PAD, fb_y1, w - PAD, fb_y2, (50, 18, 18), alpha=0.88)
    cv2.rectangle(frame, (PX + PAD, fb_y1), (w - PAD, fb_y2), RED, 2)
    _txt(frame, "POSTURE FEEDBACK", PX + 95, fb_y1 + 20, 0.60, WHITE, 2)

    if counter.feedback:
        fy = fb_y1 + 44
        for msg in counter.feedback[:4]:
            # word-wrap at 26 chars
            for chunk in [msg[i:i+26] for i in range(0, len(msg), 26)]:
                if fy < fb_y2 - 10:
                    _txt(frame, chunk, PX + PAD + 6, fy, 0.50, (80, 160, 255), 1)
                    fy += 24
    else:
        _txt(frame, "GOOD FORM!", PX + 120, fb_y1 + 55, 0.80, GREEN, 2)

    # ── Controls hint ─────────────────────────────────────────────────────────
    _alpha_rect(frame, PX, h - 44, w, h, DARK, alpha=0.95)
    _txt(frame, "Q: Quit   R: Reset   F: Fullscreen",
         PX + 30, h - 18, 0.50, (180, 180, 180))

    return frame


# ── No-person warning overlay ─────────────────────────────────────────────────

def draw_no_person(frame):
    """Flashing warning when no person is detected by YOLO."""
    h, w = frame.shape[:2]
    _alpha_rect(frame, 0, h // 2 - 30, w, h // 2 + 30, (0, 0, 80), alpha=0.75)
    _txt_center(frame, "NO PERSON DETECTED — Step into frame",
                h // 2 + 10, 0.70, (80, 80, 255), 2)
    return frame


# ── Workout-complete overlay ──────────────────────────────────────────────────

def draw_completion(frame, user: dict, counter, elapsed: float):
    """Full-screen overlay shown when target reps are reached."""
    h, w = frame.shape[:2]

    # Dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    from hybrid_trainer.src.exercise_logic import estimate_calories
    cal  = estimate_calories(user["exercise"], counter.count)
    mins, secs = divmod(int(elapsed), 60)

    lines = [
        ("WORKOUT COMPLETE!", 1.5, CYAN,   3),
        (f"Well done, {user['name']}!", 0.95, WHITE,  2),
        ("",                            0.5,  WHITE,  1),
        (f"Exercise : {counter.config['label']}", 0.80, YELLOW, 2),
        (f"Reps Done: {counter.count}",           0.80, GREEN,  2),
        (f"Duration : {mins:02d}:{secs:02d}",     0.80, WHITE,  2),
        (f"Calories : ~{cal} kcal",               0.80, WHITE,  2),
        ("",                                      0.5,  WHITE,  1),
        ("Press R to restart  |  Q to quit",      0.65, (180,180,180), 1),
    ]

    y = h // 2 - len(lines) * 28
    for text, scale, color, thick in lines:
        if text:
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
            cv2.putText(frame, text, ((w - tw) // 2, y),
                        FONT, scale, color, thick, cv2.LINE_AA)
        y += int(scale * 58)

    return frame
