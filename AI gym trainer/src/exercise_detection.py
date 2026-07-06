from src.angle_calculation import get_joint_angle
import numpy as np

class ExerciseDetector:
    def __init__(self):
        self.exercises = {
            'bicep_curl': self.detect_bicep_curl,
            'squat': self.detect_squat,
            'pushup': self.detect_pushup,
            'lunge': self.detect_lunge,
            'jumping_jack': self.detect_jumping_jack,
            'shoulder_press': self.detect_shoulder_press,
            'plank': self.detect_plank,
            'sit_up': self.detect_sit_up,
            'leg_raise': self.detect_leg_raise,
            'tricep_dip': self.detect_tricep_dip
        }
    
    def detect_bicep_curl(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[8] > 0.5 and confidence[10] > 0.5:
            angle = get_joint_angle(keypoints, 6, 8, 10)
            return angle, "Bicep Curl"
        return None, None
    
    def detect_squat(self, keypoints, confidence):
        if confidence[12] > 0.5 and confidence[14] > 0.5 and confidence[16] > 0.5:
            angle = get_joint_angle(keypoints, 12, 14, 16)
            return angle, "Squat"
        return None, None
    
    def detect_pushup(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[8] > 0.5 and confidence[10] > 0.5:
            angle = get_joint_angle(keypoints, 6, 8, 10)
            shoulder_y = keypoints[6][1]
            hip_y = keypoints[12][1]
            if abs(shoulder_y - hip_y) < 100:
                return angle, "Pushup"
        return None, None
    
    def detect_lunge(self, keypoints, confidence):
        if confidence[12] > 0.5 and confidence[14] > 0.5 and confidence[16] > 0.5:
            angle = get_joint_angle(keypoints, 12, 14, 16)
            return angle, "Lunge"
        return None, None
    
    def detect_jumping_jack(self, keypoints, confidence):
        if confidence[5] > 0.5 and confidence[9] > 0.5:
            left_wrist_y = keypoints[9][1]
            left_shoulder_y = keypoints[5][1]
            arms_up = left_wrist_y < left_shoulder_y
            return 1 if arms_up else 0, "Jumping Jack"
        return None, None
    
    def detect_shoulder_press(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[8] > 0.5 and confidence[10] > 0.5:
            angle = get_joint_angle(keypoints, 6, 8, 10)
            wrist_y = keypoints[10][1]
            shoulder_y = keypoints[6][1]
            if wrist_y < shoulder_y:
                return angle, "Shoulder Press"
        return None, None
    
    def detect_plank(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[12] > 0.5 and confidence[16] > 0.5:
            angle = get_joint_angle(keypoints, 6, 12, 16)
            return angle, "Plank"
        return None, None
    
    def detect_sit_up(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[12] > 0.5 and confidence[14] > 0.5:
            angle = get_joint_angle(keypoints, 6, 12, 14)
            return angle, "Sit Up"
        return None, None
    
    def detect_leg_raise(self, keypoints, confidence):
        if confidence[12] > 0.5 and confidence[14] > 0.5 and confidence[16] > 0.5:
            angle = get_joint_angle(keypoints, 12, 14, 16)
            hip_y = keypoints[12][1]
            ankle_y = keypoints[16][1]
            if ankle_y < hip_y:
                return angle, "Leg Raise"
        return None, None
    
    def detect_tricep_dip(self, keypoints, confidence):
        if confidence[6] > 0.5 and confidence[8] > 0.5 and confidence[10] > 0.5:
            angle = get_joint_angle(keypoints, 6, 8, 10)
            return angle, "Tricep Dip"
        return None, None
    
    def detect_exercise(self, keypoints, confidence, exercise_type):
        if exercise_type in self.exercises:
            return self.exercises[exercise_type](keypoints, confidence)
        return None, None
    
    def get_posture_feedback(self, exercise_type, angle, keypoints):
        feedback = []
        
        if exercise_type == "Squat":
            if angle > 160:
                feedback.append("ERROR: Lower your squat more")
            elif angle > 140:
                feedback.append("WARNING: Go deeper for full squat")
            if len(keypoints) > 12:
                hip_y = keypoints[12][1]
                shoulder_y = keypoints[6][1]
                knee_x = keypoints[14][0]
                ankle_x = keypoints[16][0]
                if abs(hip_y - shoulder_y) < 80:
                    feedback.append("ERROR: Keep your back straight")
                if abs(knee_x - ankle_x) > 50:
                    feedback.append("WARNING: Knees over toes")
        
        elif exercise_type == "Bicep Curl":
            if angle > 160:
                feedback.append("ERROR: Curl your arm more")
            elif angle < 30:
                feedback.append("WARNING: Don't curl too much")
            if len(keypoints) > 10:
                shoulder_x = keypoints[6][0]
                elbow_x = keypoints[8][0]
                if abs(shoulder_x - elbow_x) > 100:
                    feedback.append("ERROR: Keep elbow stationary")
        
        elif exercise_type == "Pushup":
            if angle > 140:
                feedback.append("ERROR: Lower your body more")
            elif angle < 70:
                feedback.append("WARNING: Don't go too low")
            if len(keypoints) > 12:
                hip_y = keypoints[12][1]
                shoulder_y = keypoints[6][1]
                if abs(hip_y - shoulder_y) > 100:
                    feedback.append("ERROR: Keep your back straight")
        
        elif exercise_type == "Lunge":
            if angle > 160:
                feedback.append("ERROR: Lower your lunge more")
            elif angle > 140:
                feedback.append("WARNING: Go deeper")
            if len(keypoints) > 16:
                knee_x = keypoints[14][0]
                ankle_x = keypoints[16][0]
                if abs(knee_x - ankle_x) > 60:
                    feedback.append("ERROR: Keep knee over ankle")
        
        elif exercise_type == "Shoulder Press":
            if angle > 160:
                feedback.append("ERROR: Extend arms fully")
            elif angle < 80:
                feedback.append("WARNING: Lower the weight more")
            if len(keypoints) > 10:
                wrist_y = keypoints[10][1]
                shoulder_y = keypoints[6][1]
                if wrist_y > shoulder_y:
                    feedback.append("ERROR: Press above shoulders")
        
        elif exercise_type == "Plank":
            if angle < 160:
                feedback.append("ERROR: Straighten your body")
            elif angle < 170:
                feedback.append("WARNING: Keep body aligned")
            if len(keypoints) > 12:
                hip_y = keypoints[12][1]
                shoulder_y = keypoints[6][1]
                if abs(hip_y - shoulder_y) > 80:
                    feedback.append("ERROR: Don't sag or pike")
        
        elif exercise_type == "Sit Up":
            if angle > 140:
                feedback.append("ERROR: Sit up higher")
            elif angle < 60:
                feedback.append("WARNING: Don't overextend")
        
        elif exercise_type == "Leg Raise":
            if angle > 160:
                feedback.append("ERROR: Raise legs higher")
            elif angle < 90:
                feedback.append("WARNING: Control the movement")
        
        elif exercise_type == "Tricep Dip":
            if angle > 140:
                feedback.append("ERROR: Lower your body more")
            elif angle < 70:
                feedback.append("WARNING: Don't go too deep")
            if len(keypoints) > 8:
                elbow_x = keypoints[8][0]
                shoulder_x = keypoints[6][0]
                if abs(elbow_x - shoulder_x) > 80:
                    feedback.append("ERROR: Keep elbows close")
        
        return feedback
