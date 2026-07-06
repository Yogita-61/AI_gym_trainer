import numpy as np

def calculate_angle(point1, point2, point3):
    """Calculate angle between three points (point2 is the vertex)"""
    a = np.array(point1)
    b = np.array(point2)
    c = np.array(point3)
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)

def get_joint_angle(keypoints, joint1_idx, joint2_idx, joint3_idx):
    """Get angle for specific joints"""
    point1 = keypoints[joint1_idx]
    point2 = keypoints[joint2_idx]
    point3 = keypoints[joint3_idx]
    
    return calculate_angle(point1, point2, point3)
