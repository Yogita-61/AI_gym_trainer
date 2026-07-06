"""
yolo_detector.py
Uses YOLOv8 to detect persons and gym equipment (dumbbells, barbells, etc.)
in each video frame. Provides bounding boxes and class labels.
"""
import cv2
import numpy as np
from ultralytics import YOLO

# COCO class IDs relevant to gym context
PERSON_CLASS_ID    = 0
# YOLOv8 COCO does not have "dumbbell" — we map sports-ball(32) as proxy
# and also watch for bottle(39) as a stand-in during testing.
# Real gym model would use a fine-tuned weights file.
EQUIPMENT_IDS = {
    32: "Sports Ball",
    39: "Bottle",
    76: "Scissors",   # placeholder — replace with gym-specific model
}

# Colours
COLOR_PERSON = (0, 255, 0)
COLOR_EQUIP  = (0, 165, 255)
COLOR_TEXT   = (255, 255, 255)


class YOLODetector:
    """
    Wraps YOLOv8 inference.
    Detects persons and gym equipment in a frame.
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.45):
        """
        Args:
            model_path : Path to YOLOv8 weights (auto-downloaded if not found).
            conf       : Minimum confidence threshold.
        """
        self.model = YOLO(model_path)
        self.conf  = conf

        # Results from last inference
        self.person_boxes    = []   # list of (x1,y1,x2,y2)
        self.equipment_boxes = []   # list of (x1,y1,x2,y2,label)
        self.person_detected    = False
        self.equipment_detected = False
        self.equipment_label    = ""

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Run YOLO inference on frame.
        Populates self.person_boxes and self.equipment_boxes.
        Returns annotated frame.
        """
        self.person_boxes    = []
        self.equipment_boxes = []
        self.person_detected    = False
        self.equipment_detected = False
        self.equipment_label    = ""

        results = self.model(frame, conf=self.conf, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_id == PERSON_CLASS_ID:
                self.person_boxes.append((x1, y1, x2, y2))
                self.person_detected = True
                frame = self._draw_box(frame, x1, y1, x2, y2,
                                       f"Person {conf:.0%}", COLOR_PERSON)

            elif cls_id in EQUIPMENT_IDS:
                label = EQUIPMENT_IDS[cls_id]
                self.equipment_boxes.append((x1, y1, x2, y2, label))
                self.equipment_detected = True
                self.equipment_label    = label
                frame = self._draw_box(frame, x1, y1, x2, y2,
                                       f"{label} {conf:.0%}", COLOR_EQUIP)

        return frame

    def suggest_exercise(self) -> str | None:
        """
        If dumbbells / equipment detected, suggest bicep curl.
        Returns exercise key or None.
        """
        if self.equipment_detected:
            return "bicep_curl"
        return None

    # ── Drawing helper ────────────────────────────────────────────────────────

    @staticmethod
    def _draw_box(frame, x1, y1, x2, y2, label, color):
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1, cv2.LINE_AA)
        return frame
