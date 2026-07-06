"""
dashboard.py - COMPLETE Flask Web App for Live AI Gym Trainer
Serves workout setup → live rep counting → history dashboard.
http://localhost:5000
"""
import os
import sys
import cv2
import numpy as np
import threading
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, jsonify, session
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from hybrid_trainer.src.yolo_detector    import YOLODetector
from hybrid_trainer.src.pose_tracker     import PoseTracker
from hybrid_trainer.src.exercise_logic   import RepCounter, EXERCISES, MET, estimate_calories
from hybrid_trainer.src.session_manager  import save_session, load_history
# CSS handled in templates - no import needed

app = Flask(__name__, template_folder="templates")
app.secret_key = 'ai-gym-trainer-secret-key-2024'

# ── Global session state (thread-safe) ────────────────────────────────────────
session_lock = threading.Lock()
global_state = {
    'active': False,
    'cap': None,
    'yolo': None,
    'pose': None,
    'counter': None,
    'start_time': None,
    'name': None,
    'exercise': None,
    'target_reps': None,
}

def _get_state():
    with session_lock:
        return global_state.copy()

def _set_state(key, value):
    with session_lock:
        global_state[key] = value

def _init_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam failed to open")
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _set_state('cap', cap)
    return True

def _cleanup():
    cap = global_state.get('cap')
    if cap and cap.isOpened():
        cap.release()
    _set_state('cap', None)
    _set_state('active', False)
    _set_state('counter', None)

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
@app.route('/history')
def index():
    history = load_history()
    return render_template('dashboard.html', history=history)

@app.route('/workout')
def workout():
    return render_template('workout.html', 
                         exercises=EXERCISES, 
                         met_values=MET)

@app.route('/live')
def live():
    if not global_state.get('active'):
        return redirect(url_for('workout'))
    state = _get_state()
    return render_template('live.html', session=state)

@app.route('/workout/start', methods=['POST'])
def workout_start():
    name = request.form.get('name', 'Athlete')
    goal = request.form.get('goal', 'general_fitness')
    exercise = request.form.get('exercise', list(EXERCISES.keys())[0])
    target_reps = int(request.form.get('target_reps', 10))

    if not _init_webcam():
        return "Webcam access failed - check camera permissions", 500

    _set_state('yolo', YOLODetector(model_path="../../yolov8n.pt", conf=0.45))
    _set_state('pose', PoseTracker(detection_conf=0.7, tracking_conf=0.7))
    _set_state('counter', RepCounter(exercise))
    _set_state('active', True)
    _set_state('start_time', datetime.now())
    _set_state('name', name)
    _set_state('goal', goal)
    _set_state('exercise', exercise)
    _set_state('target_reps', target_reps)

    return redirect(url_for('live'))

@app.route('/video_feed')
def video_feed():
    def generate_frames():
        state = _get_state()
        cap = state.get('cap')
        yolo = state.get('yolo')
        pose = state.get('pose')
        if not cap or not cap.isOpened():
            return

        while state.get('active'):
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            # Quick pipeline for feed (minimal)
            if yolo:
                frame = yolo.detect(frame)
            if pose:
                h, w = frame.shape[:2]
                pose.process(frame)
                frame = pose.draw(frame)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    state = _get_state()
    if not state.get('active'):
        return jsonify({'error': 'No active session'}), 400

    cap = state['cap']
    yolo = state['yolo']
    pose = state['pose']
    counter = state['counter']
    start_time = state['start_time']
    target_reps = state['target_reps']

    ret, frame = cap.read()
    if not ret:
        return jsonify({'error': 'Capture failed'})

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # Full pipeline
    frame = yolo.detect(frame)
    pose.process(frame)
    frame = pose.draw(frame)

    new_rep = False
    if pose.detected and pose.landmarks:
        new_rep = counter.update(pose.landmarks, w, h)

    elapsed = (datetime.now() - start_time).total_seconds()

    return jsonify({
        'count': counter.count,
        'stage': getattr(counter, 'stage', None),
        'angle': getattr(counter, 'angle', 0),
        'feedback': getattr(counter, 'feedback', []),
        'pose_detected': pose.detected,
        'person_detected': yolo.person_detected,
        'equipment_detected': yolo.equipment_detected,
        'equipment_label': getattr(yolo, 'equipment_label', None),
        'calories': estimate_calories(counter.key, counter.count),
        'completed': counter.count >= target_reps,
        'target_reps': target_reps,
        'elapsed': elapsed,
    })

@app.route('/api/reset', methods=['POST'])
def api_reset():
    state = _get_state()
    if state.get('counter'):
        state['counter'].reset()
        state['start_time'] = datetime.now()
    return jsonify({'status': 'reset'})

@app.route('/workout/stop', methods=['POST'])
def workout_stop():
    state = _get_state()
    if state.get('active'):
        cal = estimate_calories(state['exercise'], state['counter'].count)
        save_session(
            state['name'], state['goal'], state['exercise'],
            state['target_reps'], state['counter'].count, cal,
            (datetime.now() - state['start_time']).total_seconds()
        )
        _cleanup()
    return redirect(url_for('history'))

@app.route('/api/history')
def api_history():
    return jsonify(load_history())

if __name__ == "__main__":
    try:
        app.run(debug=True, port=5000, threaded=True)
    finally:
        _cleanup()
