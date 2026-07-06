import streamlit as st
import cv2
import numpy as np
from src.pose_detection import PoseDetector
from src.exercise_detection import ExerciseDetector
from src.rep_counter import RepCounter
import pandas as pd
from datetime import datetime
import os
import auth

st.set_page_config(page_title="AI Gym Trainer", layout="wide")

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.user_data = None

if not st.session_state.logged_in:
    st.title("🏋️ Welcome to AI Gym Trainer")
    tab1, tab2 = st.tabs(["Login", "Register"])
    
    with tab1:
        log_user = st.text_input("Username", key="log_user")
        log_pass = st.text_input("Password", type="password", key="log_pass")
        if st.button("Login"):
            ok, msg, data = auth.login(log_user, log_pass)
            if ok:
                st.session_state.logged_in = True
                st.session_state.username = log_user
                st.session_state.user_data = data
                st.rerun()
            else:
                st.error(msg)
                
    with tab2:
        reg_user = st.text_input("Username", key="reg_user")
        reg_pass = st.text_input("Password", type="password", key="reg_pass")
        reg_name = st.text_input("Full Name")
        reg_goal = st.selectbox("Fitness Goal", ["weight_loss", "muscle_gain", "general_fitness"])
        if st.button("Register"):
            ok, msg = auth.register(reg_user, reg_pass, reg_name, reg_goal)
            if ok:
                st.success(msg + " Please switch to Login tab.")
            else:
                st.error(msg)
                
    st.stop()

col_title, col_logout = st.columns([5, 1])
with col_title:
    st.title(f"🏋️ AI Gym Trainer Dashboard - Welcome {st.session_state.user_data['name']}")
with col_logout:
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

@st.cache_resource
def load_models():
    return PoseDetector(), ExerciseDetector()

pose_detector, exercise_detector = load_models()

if 'rep_counter' not in st.session_state:
    st.session_state.rep_counter = RepCounter()
if 'workout_history' not in st.session_state:
    st.session_state.workout_history = []

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera Feed")
    exercise_type = st.selectbox(
        "Select Exercise",
        ['bicep_curl', 'squat', 'pushup', 'lunge', 'jumping_jack'],
        format_func=lambda x: x.replace('_', ' ').title()
    )
    
    start_button = st.button("Start Workout")
    stop_button = st.button("Stop Workout")
    reset_button = st.button("Reset Counter")
    
    if reset_button:
        st.session_state.rep_counter.reset()
    
    video_placeholder = st.empty()
    stats_placeholder = st.empty()

with col2:
    st.subheader("Workout Statistics")
    reps_display = st.empty()
    angle_display = st.empty()
    feedback_display = st.empty()
    
    st.subheader("Workout History")
    if st.button("Save Workout"):
        workout_data = {
            'Date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Exercise': exercise_type.replace('_', ' ').title(),
            'Reps': st.session_state.rep_counter.count
        }
        st.session_state.workout_history.append(workout_data)
        
        df = pd.DataFrame([workout_data])
        if not os.path.exists('workout_history.csv'):
            df.to_csv('workout_history.csv', index=False)
        else:
            df.to_csv('workout_history.csv', mode='a', header=False, index=False)
        
        st.success("Workout saved!")
    
    if st.session_state.workout_history:
        st.dataframe(pd.DataFrame(st.session_state.workout_history))

if start_button:
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened() and not stop_button:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        results = pose_detector.detect(frame)
        keypoints_data = pose_detector.get_keypoints(results)
        
        if keypoints_data is not None:
            keypoints, confidence = keypoints_data
            frame = pose_detector.draw_skeleton(frame, keypoints, confidence)
            
            angle, exercise_name = exercise_detector.detect_exercise(
                keypoints, confidence, exercise_type
            )
            
            if angle is not None:
                count = st.session_state.rep_counter.count_reps(angle, exercise_type)
                feedback = exercise_detector.get_posture_feedback(
                    exercise_name, angle, keypoints
                )
                
                cv2.putText(frame, f'Exercise: {exercise_name}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f'Reps: {count}', (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                reps_display.metric("Repetitions", count)
                angle_display.metric("Current Angle", f"{int(angle)}°")
                
                if feedback:
                    feedback_display.warning("\n".join(feedback))
                else:
                    feedback_display.success("Good form!")
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()

st.sidebar.title("About")
st.sidebar.info("""
This Personal AI Gym Trainer uses Advanced Vision AI to:
- Track body movements
- Count exercise repetitions
- Provide posture feedback
- Monitor workout progress

**Supported Exercises:**
- Bicep Curls
- Squats
- Pushups
- Lunges
- Jumping Jacks
""")
