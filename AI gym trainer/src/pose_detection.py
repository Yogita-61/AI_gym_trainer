from ultralytics import YOLO
import cv2
import numpy as np

class PoseDetector:
    def __init__(self, model_path='yolov8n-pose.pt'):
        self.model = YOLO(model_path)
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
    
    def detect(self, frame):
        results = self.model(frame, verbose=False)
        return results[0]
    
    def get_keypoints(self, results):
        if results.keypoints is None or len(results.keypoints) == 0:
            return None
        keypoints = results.keypoints.xy[0].cpu().numpy()
        confidence = results.keypoints.conf[0].cpu().numpy()
        return keypoints, confidence
    
    def draw_skeleton(self, frame, keypoints, confidence, threshold=0.5):
        connections = [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)
        ]
        
        for i, (x, y) in enumerate(keypoints):
            if confidence[i] > threshold:
                cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
        
        for start, end in connections:
            if confidence[start] > threshold and confidence[end] > threshold:
                start_point = (int(keypoints[start][0]), int(keypoints[start][1]))
                end_point = (int(keypoints[end][0]), int(keypoints[end][1]))
                cv2.line(frame, start_point, end_point, (255, 0, 0), 2)
        
        return frame
