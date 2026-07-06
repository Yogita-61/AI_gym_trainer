import cv2
import numpy as np
from src.pose_detection import PoseDetector
from src.exercise_detection import ExerciseDetector
from src.rep_counter import RepCounter
import pyttsx3
import threading
import queue

class AIGymTrainer:
    def __init__(self, exercise_type='bicep_curl'):
        self.pose_detector = PoseDetector()
        self.exercise_detector = ExerciseDetector()
        self.rep_counter = RepCounter()
        self.exercise_type = exercise_type
        self.last_feedback = ""
        self._speech_queue = queue.Queue()
        self._speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._speech_thread.start()

    def _speech_worker(self):
        engine = pyttsx3.init()
        while True:
            text = self._speech_queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass
            self._speech_queue.task_done()

    def speak(self, text):
        if text != self.last_feedback and self._speech_queue.empty():
            self.last_feedback = text
            self._speech_queue.put(text)
    
    def draw_monitor(self, frame, count, exercise_name, angle, feedback, stage):
        h, w = frame.shape[:2]
        
        # Monitor panel (right side)
        monitor_width = 400
        cv2.rectangle(frame, (w - monitor_width, 0), (w, h), (40, 40, 40), -1)
        cv2.rectangle(frame, (w - monitor_width, 0), (w, h), (0, 255, 0), 3)
        
        # Title
        cv2.putText(frame, 'WORKOUT MONITOR', (w - monitor_width + 50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Exercise name
        cv2.putText(frame, 'EXERCISE:', (w - monitor_width + 20, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, exercise_name, (w - monitor_width + 20, 155),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Rep counter (large display)
        cv2.rectangle(frame, (w - monitor_width + 20, 180), (w - 20, 320), (60, 60, 60), -1)
        cv2.rectangle(frame, (w - monitor_width + 20, 180), (w - 20, 320), (0, 255, 0), 2)
        cv2.putText(frame, 'REPS', (w - monitor_width + 130, 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, str(count), (w - monitor_width + 150, 290),
                   cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
        
        # Stage indicator
        cv2.putText(frame, 'STAGE:', (w - monitor_width + 20, 360),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        stage_text = stage if stage else 'START'
        stage_color = (0, 255, 255) if stage == 'up' else (255, 100, 0)
        cv2.putText(frame, stage_text.upper(), (w - monitor_width + 20, 395),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, stage_color, 2)
        
        # Angle display
        cv2.putText(frame, 'ANGLE:', (w - monitor_width + 20, 440),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f'{int(angle)}°', (w - monitor_width + 20, 475),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        
        # Feedback section
        cv2.rectangle(frame, (w - monitor_width + 20, 500), (w - 20, h - 80), (80, 40, 40), -1)
        cv2.rectangle(frame, (w - monitor_width + 20, 500), (w - 20, h - 80), (0, 0, 255), 2)
        cv2.putText(frame, 'FEEDBACK:', (w - monitor_width + 30, 535),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if feedback:
            y_offset = 570
            for fb in feedback:
                # Word wrap for long feedback
                words = fb.split()
                line = ""
                for word in words:
                    if len(line + word) < 30:
                        line += word + " "
                    else:
                        cv2.putText(frame, line, (w - monitor_width + 30, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        y_offset += 30
                        line = word + " "
                if line:
                    cv2.putText(frame, line, (w - monitor_width + 30, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_offset += 35
        else:
            cv2.putText(frame, 'GOOD FORM!', (w - monitor_width + 80, 590),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Instructions
        cv2.putText(frame, 'Q: Quit | R: Reset', (w - monitor_width + 60, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print(f"Starting AI Gym Trainer - Exercise: {self.exercise_type}")
        print("Press 'q' to quit, 'r' to reset counter, 'f' for fullscreen")
        
        cv2.namedWindow('AI Gym Trainer', cv2.WINDOW_NORMAL)
        cv2.setWindowProperty('AI Gym Trainer', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            results = self.pose_detector.detect(frame)
            keypoints_data = self.pose_detector.get_keypoints(results)
            
            angle = 0
            exercise_name = self.exercise_type.replace('_', ' ').title()
            feedback = []
            
            if keypoints_data is not None:
                keypoints, confidence = keypoints_data
                frame = self.pose_detector.draw_skeleton(frame, keypoints, confidence)
                
                angle, exercise_name = self.exercise_detector.detect_exercise(
                    keypoints, confidence, self.exercise_type
                )
                
                if angle is not None:
                    count = self.rep_counter.count_reps(angle, self.exercise_type)
                    feedback = self.exercise_detector.get_posture_feedback(
                        exercise_name, angle, keypoints
                    )
                    
                    for fb in feedback:
                        self.speak(fb)
                    
                    frame = self.draw_monitor(frame, count, exercise_name, angle, 
                                            feedback, self.rep_counter.stage)
            else:
                frame = self.draw_monitor(frame, self.rep_counter.count, exercise_name, 
                                        angle, ['No person detected'], None)
            
            cv2.imshow('AI Gym Trainer', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.rep_counter.reset()
            elif key == ord('f'):
                cv2.setWindowProperty('AI Gym Trainer', cv2.WND_PROP_FULLSCREEN, 
                                    cv2.WINDOW_FULLSCREEN)
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    exercises = ['bicep_curl', 'squat', 'pushup', 'lunge', 'jumping_jack', 
                 'shoulder_press', 'plank', 'sit_up', 'leg_raise', 'tricep_dip']
    
    print("Select Exercise:")
    for i, ex in enumerate(exercises, 1):
        print(f"{i}. {ex.replace('_', ' ').title()}")
    
    choice = input("Enter choice (1-10): ")
    exercise_type = exercises[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= 10 else 'bicep_curl'
    
    trainer = AIGymTrainer(exercise_type)
    trainer.run()
