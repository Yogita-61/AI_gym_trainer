"""
web_app.py  —  AI Gym Trainer (Flask Web Application)
Run:  python web_app.py
"""

import cv2, sys, os, time, threading, functools
sys.path.insert(0, os.path.dirname(__file__))

from flask import (Flask, render_template, Response, request,
                   redirect, url_for, jsonify, session, flash)

from hybrid_trainer.src.yolo_detector   import YOLODetector
from hybrid_trainer.src.pose_tracker    import PoseTracker
from hybrid_trainer.src.exercise_logic  import RepCounter, EXERCISES, MET, estimate_calories
from hybrid_trainer.src.session_manager import save_session, load_history
from hybrid_trainer.src.voice_feedback  import VoiceFeedback
from auth import register, login
from ai_companion import get_reply

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder="hybrid_trainer/templates",
    static_folder="hybrid_trainer/static",
)
app.secret_key = os.environ.get("AI_GYM_SECRET_KEY", "dev-ai-gym-trainer-secret")


# ── Auth guard ────────────────────────────────────────────────────────────────
def login_required(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("username"):
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return wrapper


# ── Global workout state ──────────────────────────────────────────────────────
class WorkoutState:
    def __init__(self):
        self.active             = False
        self.cap                = None
        self.yolo               = None
        self.pose               = None
        self.counter            = None
        self.voice              = None
        self.voice_gender       = "female"
        self.user               = {}
        self.target_reps        = 10
        self.start_time         = None
        self.completed          = False
        self.saved              = False
        self.lock               = threading.Lock()
        self.count              = 0
        self.stage              = None
        self.angle              = 0.0
        self.feedback           = []
        self.person_detected    = False
        self.equipment_detected = False
        self.equipment_label    = ""
        self.pose_detected      = False
        self.calories           = 0.0

state = WorkoutState()


# ── Video frame generator ─────────────────────────────────────────────────────
def generate_frames():
    while True:
        if not state.active or state.cap is None:
            yield _encode(_blank_frame("No active workout"))
            time.sleep(0.05)
            continue

        ret, frame = state.cap.read()
        if not ret:
            yield _encode(_blank_frame("Camera error"))
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        frame = state.yolo.detect(frame)
        state.pose.process(frame)
        frame = state.pose.draw(frame)

        with state.lock:
            state.person_detected    = state.yolo.person_detected
            state.equipment_detected = state.yolo.equipment_detected
            state.equipment_label    = state.yolo.equipment_label
            state.pose_detected      = state.pose.detected

            if state.pose.detected and state.pose.landmarks:
                new_rep = state.counter.update(state.pose.landmarks, w, h)
                state.count    = state.counter.count
                state.stage    = state.counter.stage
                state.angle    = state.counter.angle
                state.feedback = state.counter.feedback
                state.calories = estimate_calories(state.user["exercise"], state.count)

                if new_rep:
                    state.voice.say(str(state.count))
                if state.feedback:
                    state.voice.say(state.feedback[0])

                if state.count >= state.target_reps and not state.completed:
                    state.completed = True
                    state.voice.say(f"Excellent work {state.user['name']}! Workout complete!")
                    _auto_save()

        _draw_hud(frame, state)
        yield _encode(frame)


def _draw_hud(frame, s):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(frame, (0, 0), (160, 70), (0, 0, 0), -1)
    cv2.putText(frame, "REPS", (10, 22), font, 0.55, (150,150,150), 1, cv2.LINE_AA)
    cv2.putText(frame, str(s.count), (10, 62), font, 1.8,
                (0, 230, 80) if s.count < s.target_reps else (0, 210, 255), 3, cv2.LINE_AA)
    stage_col = (0, 210, 255) if s.stage == "up" else (0, 140, 255)
    cv2.rectangle(frame, (0, 72), (160, 108), (20, 20, 20), -1)
    cv2.putText(frame, f"STAGE: {(s.stage or 'START').upper()}", (8, 97),
                font, 0.58, stage_col, 1, cv2.LINE_AA)
    if s.counter and s.counter.vertex != (0, 0):
        vx, vy = s.counter.vertex
        cv2.rectangle(frame, (vx - 4, vy - 22), (vx + 52, vy + 4), (0,0,0), -1)
        cv2.putText(frame, f"{int(s.angle)}", (vx, vy), font, 0.6, (0, 210, 255), 1, cv2.LINE_AA)
    if s.completed:
        cv2.rectangle(frame, (0, h//2 - 40), (w, h//2 + 40), (0, 0, 0), -1)
        txt = "WORKOUT COMPLETE!"
        (tw, _), _ = cv2.getTextSize(txt, font, 1.4, 3)
        cv2.putText(frame, txt, ((w-tw)//2, h//2+12), font, 1.4, (0, 210, 255), 3, cv2.LINE_AA)
    elif not s.person_detected:
        cv2.rectangle(frame, (0, h - 44), (w, h), (0, 0, 80), -1)
        cv2.putText(frame, "No person detected — step into frame",
                    (10, h - 14), font, 0.65, (100, 100, 255), 1, cv2.LINE_AA)


def _encode(frame):
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


def _blank_frame(msg=""):
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype="uint8")
    frame[:] = (20, 20, 30)
    if msg:
        cv2.putText(frame, msg, (160, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 100), 1, cv2.LINE_AA)
    return frame


def _auto_save():
    if not state.saved:
        state.saved = True
        elapsed = time.time() - state.start_time
        save_session(state.user["name"], state.user["goal"], state.user["exercise"],
                     state.target_reps, state.count, state.calories, elapsed)


def _stop_workout():
    state.active = False
    if state.cap:
        state.cap.release()
        state.cap = None
    if state.voice:
        state.voice.stop()
        state.voice = None


def _safe_target_reps(raw_value, default=10):
    try:
        return max(1, min(200, int(raw_value)))
    except (TypeError, ValueError):
        return default


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login_page():
    if session.get("username"):
        return redirect(url_for("home"))
    if request.method == "POST":
        ok, msg, user_data = login(request.form["username"], request.form["password"])
        if ok:
            session["username"] = user_data["username"]
            session["name"]     = user_data["name"]
            session["goal"]     = user_data["goal"]
            return redirect(url_for("home"))
        flash(msg, "error")
    return render_template("auth.html", mode="login")


@app.route("/register", methods=["GET", "POST"])
def register_page():
    if session.get("username"):
        return redirect(url_for("home"))
    if request.method == "POST":
        ok, msg = register(
            request.form["username"], request.form["password"],
            request.form["name"],     request.form["goal"]
        )
        if ok:
            flash(msg, "success")
            return redirect(url_for("login_page"))
        flash(msg, "error")
    return render_template("auth.html", mode="register")


@app.route("/logout")
def logout():
    _stop_workout()
    session.clear()
    return redirect(url_for("login_page"))


# ── App routes ────────────────────────────────────────────────────────────────

@app.route("/")
@login_required
def home():
    history = load_history()
    stats = {
        "sessions":   len(history),
        "total_reps": sum(s["completed_reps"] for s in history),
        "total_cal":  sum(s["calories"]        for s in history),
        "total_time": sum(s["duration_sec"]    for s in history),
    }
    exercises = [EXERCISES[k]["label"] for k in EXERCISES]
    return render_template("index.html", exercises=exercises, stats=stats)


@app.route("/workout")
@login_required
def workout_page():
    return render_template("workout.html",
                           exercises=EXERCISES,
                           met_values=MET,
                           user_name=session.get("name", "Athlete"),
                           user_goal=session.get("goal", "general_fitness"))


@app.route("/workout/start", methods=["POST"])
@login_required
def workout_start():
    if state.active:
        _stop_workout()

    # Name comes from logged-in session — never ask again
    name        = session.get("name", "Athlete")
    goal        = request.form.get("goal", session.get("goal", "general_fitness"))
    exercise    = request.form.get("exercise", "push_up")
    target_reps = _safe_target_reps(request.form.get("target_reps", 10))

    if exercise not in EXERCISES:
        flash("Invalid exercise selected.", "error")
        return redirect(url_for("workout_page"))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        flash("Cannot open webcam. Please check your camera connection.", "error")
        return redirect(url_for("workout_page"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    state.cap         = cap
    state.yolo        = YOLODetector(model_path="yolov8n.pt", conf=0.45)
    state.pose        = PoseTracker(detection_conf=0.6, tracking_conf=0.6)
    state.counter     = RepCounter(exercise)
    voice_gender      = request.form.get("voice_gender", "female")
    state.voice       = VoiceFeedback(gender=voice_gender)
    state.voice_gender = voice_gender
    state.user        = {"name": name, "goal": goal, "exercise": exercise}
    state.target_reps = target_reps
    state.start_time  = time.time()
    state.completed   = False
    state.saved       = False
    state.count       = 0
    state.stage       = None
    state.angle       = 0.0
    state.feedback    = []
    state.active      = True

    session["workout"] = {"name": name, "goal": goal,
                          "exercise": exercise, "target_reps": target_reps,
                          "voice_gender": voice_gender}

    ret, warm = cap.read()
    if ret:
        state.yolo.detect(warm)
        if state.yolo.equipment_detected:
            state.voice.say(f"Equipment detected. Consider doing bicep curl")

    return redirect(url_for("live_page"))


@app.route("/live")
@login_required
def live_page():
    workout = session.get("workout")
    if not workout or not state.active:
        return redirect(url_for("workout_page"))
    return render_template("live.html", session=workout)


@app.route("/workout/stop")
@login_required
def workout_stop():
    if state.active and not state.saved:
        elapsed = time.time() - (state.start_time or time.time())
        save_session(state.user.get("name", "Athlete"),
                     state.user.get("goal", "general_fitness"),
                     state.user.get("exercise", "push_up"),
                     state.target_reps, state.count, state.calories, elapsed)
    _stop_workout()
    flash("Workout saved successfully!", "success")
    return redirect(url_for("history_page"))


@app.route("/video_feed")
@login_required
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
@login_required
def api_status():
    with state.lock:
        return jsonify({
            "count":              state.count,
            "stage":              state.stage,
            "angle":              round(state.angle, 1),
            "feedback":           state.feedback,
            "calories":           state.calories,
            "person_detected":    state.person_detected,
            "equipment_detected": state.equipment_detected,
            "equipment_label":    state.equipment_label,
            "pose_detected":      state.pose_detected,
            "completed":          state.completed,
            "active":             state.active,
            "latest_ai_msg":      state.voice._last if state.voice else "",
        })


@app.route("/api/reset", methods=["POST"])
@login_required
def api_reset():
    with state.lock:
        if state.counter:
            state.counter.reset()
        state.count      = 0
        state.stage      = None
        state.angle      = 0.0
        state.feedback   = []
        state.completed  = False
        state.saved      = False
        state.start_time = time.time()
    return jsonify({"status": "reset"})


@app.route("/history")
@login_required
def history_page():
    return render_template("history.html", history=load_history())


@app.route("/api/history")
@login_required
def api_history():
    return jsonify(load_history())


@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    data    = request.get_json()
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"reply": "I didn't catch that. Try again!"})
    workout = session.get("workout", {})
    reply = get_reply(
        message,
        name     = session.get("name", "Athlete"),
        exercise = workout.get("exercise", "push_up"),
        goal     = session.get("goal", "general_fitness"),
        reps     = state.count,
        target   = state.target_reps,
    )
    # Speak the reply
    if state.voice:
        state.voice.say(reply)
    return jsonify({"reply": reply})


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*45)
    print("  AI Gym Trainer — Web App")
    print("  Open: http://localhost:5000")
    print("="*45 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
