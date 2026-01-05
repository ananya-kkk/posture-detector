import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from typing import Optional, Dict, Tuple
import urllib.request
import os

class PoseEstimator:
    def __init__(self , model_complexity: int = 1 ,min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5):
        # Download the model if not present
        model_path = 'pose_landmarker_lite.task'
        if not os.path.exists(model_path):
            url = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
            urllib.request.urlretrieve(url, model_path)
        
        options = PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False
        )
        self.pose = PoseLandmarker.create_from_options(options)
        
        self.LANDMARK_NAMES = {
            'LEFT_EAR': 7,
            'RIGHT_EAR': 8,
            'LEFT_SHOULDER': 11,
            'RIGHT_SHOULDER': 12,
            'LEFT_HIP': 23,
            'RIGHT_HIP': 24,
            'NOSE': 0,
        }
    
    def process_frame(self , frame: np.ndarray)-> Optional[object]:
        rgb_frame = cv2.cvtColor(frame , cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.pose.detect(mp_image)
        return results if results.pose_landmarks else None
    
    def get_landmark_coords(
        self,
        results: object,
        landmark_name: str,
        image_width: int,
        image_height: int
    ) -> Optional[Tuple[float, float]]:
        
        if not results or landmark_name not in self.LANDMARK_NAMES:
            return None
        
        landmark_idx = self.LANDMARK_NAMES[landmark_name]
        landmark = results.pose_landmarks[0][landmark_idx]
        
        # Convert normalized coordinates to pixel coordinates
        x = landmark.x * image_width
        y = landmark.y * image_height
        
        return (x, y)
    
    def get_all_landmark_coords(
        self,
        results: object,
        image_width: int,
        image_height: int
    ) -> Dict[str, Tuple[float, float]]:
        
        coords = {}
        
        for name in self.LANDMARK_NAMES.keys():
            coord = self.get_landmark_coords(results, name, image_width, image_height)
            if coord:
                coords[name] = coord
        
        return coords
    
    def draw_landmarks(self, frame: np.ndarray, results: object):
        if results and results.pose_landmarks:
            for landmark in results.pose_landmarks[0]:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
    
    def is_pose_detected(self, results: object) -> bool:
        
        return results is not None and results.pose_landmarks is not None
    
    def close(self):
        """Release MediaPipe resources."""
        if self.pose:
            self.pose.close()
            print("Pose estimator closed")
