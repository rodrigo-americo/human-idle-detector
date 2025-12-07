import mediapipe as mp
import cv2
import numpy as np

class PoseDetector:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detectar(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        
        if not results.pose_landmarks:
            return None
        
        pontos = []
        for lm in results.pose_landmarks.landmark:
            pontos.append((lm.x, lm.y, lm.z))
        
        return np.array(pontos)
 