import numpy as np
from typing import Dict, Tuple, Optional
from utils import calculate_angle, calculate_distance
class PostureFeatures:
    def __init__(self , neck_angle: float , shoulder_alignment: float ,spine_tilt: float ,head_forward_distance: float ):
        self.neck_angle = neck_angle
        self.shoulder_alignment = shoulder_alignment
        self.spine_tilt = spine_tilt
        self.head_forward_distance = head_forward_distance
        
    def to_dict(self)->Dict[str , float]:
        return{
            'neck_angle': self.neck_angle,
            'shoulder_alignment': self.shoulder_alignment,
            'spine_tilt': self.spine_tilt,
            'head_forward_distance': self.head_forward_distance
        }
        
    def __repr__(self) -> str:
        """String representation of features."""
        return (f"PostureFeatures(neck_angle={self.neck_angle:.1f}°, "
                f"shoulder_align={self.shoulder_alignment:.1f}px, "
                f"spine_tilt={self.spine_tilt:.1f}px, "
                f"head_forward={self.head_forward_distance:.1f}px)")
    
class FeatureExtractor:
    def __init__(self):
        pass
    
    def extract_features(
        self , landmark_coords: Dict[str , Tuple[float , float]]
    )->Optional[PostureFeatures]:
        required_landmarks = [
        'LEFT_EAR', 'RIGHT_EAR',
        'LEFT_SHOULDER', 'RIGHT_SHOULDER',
        'LEFT_HIP', 'RIGHT_HIP'
    ]
        
        if not all(landmarks in landmark_coords for landmarks in required_landmarks):
            return None
        neck_angle = self._calculate_neck_angle(landmark_coords)
        shoulder_alignment = self._calculate_shoulder_alignment(landmark_coords)
        spine_tilt = self._calculate_spine_tilt(landmark_coords)
        head_forward = self._calculate_head_forward_distance(landmark_coords)
    
        return PostureFeatures(
        neck_angle=neck_angle,
        shoulder_alignment=shoulder_alignment,
        spine_tilt=spine_tilt,
        head_forward_distance=head_forward
    )
        
    def _calculate_neck_angle(
        self , coords: Dict[str , Tuple[float , float]]
    )->float:
        ear = coords['LEFT_EAR']
        shoulder = coords['LEFT_SHOULDER']
        hip = coords['LEFT_HIP']
        
        angle = calculate_angle(ear , shoulder , hip)
        return angle
    
    
    def _calculate_shoulder_alignment(
    self,
    coords: Dict[str, Tuple[float, float]]
) -> float:
        left_shoulder = coords['LEFT_SHOULDER']
        right_shoulder = coords['RIGHT_SHOULDER']
    
        alignment = abs(left_shoulder[1] - right_shoulder[1])
        return alignment
    
    def _calculate_spine_tilt(
    self,
    coords: Dict[str, Tuple[float, float]]
) -> float:
   
    
        left_shoulder = coords['LEFT_SHOULDER']
        right_shoulder = coords['RIGHT_SHOULDER']
        left_hip = coords['LEFT_HIP']
        right_hip = coords['RIGHT_HIP']
    
        shoulder_midpoint_x = (left_shoulder[0] + right_shoulder[0]) / 2
        hip_midpoint_x = (left_hip[0] + right_hip[0]) / 2
    
    # Calculate horizontal offset
        horizontal_offset = abs(shoulder_midpoint_x - hip_midpoint_x)
    
        return horizontal_offset
    
    def _calculate_head_forward_distance(
    self,
    coords: Dict[str, Tuple[float, float]]
) -> float:
    
    # Average ear position
    
        left_ear = coords['LEFT_EAR']
        right_ear = coords['RIGHT_EAR']
        avg_ear_x = (left_ear[0] + right_ear[0]) / 2
        avg_ear_y = (left_ear[1] + right_ear[1]) / 2
    
    # Average shoulder position
        left_shoulder = coords['LEFT_SHOULDER']
        right_shoulder = coords['RIGHT_SHOULDER']
        avg_shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2
        avg_shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    
    # Calculate forward distance (horizontal difference)
    # Positive value means head is forward of shoulders
        forward_distance = abs(avg_ear_x - avg_shoulder_x)
    
        return forward_distance

    def calculate_feature_deviation(
        self,
        current_features: PostureFeatures,
        baseline_features: PostureFeatures
    ) -> Dict[str, float]:
        
        deviations = {
            'neck_angle': abs(current_features.neck_angle - baseline_features.neck_angle),
            'shoulder_alignment': abs(current_features.shoulder_alignment - baseline_features.shoulder_alignment),
            'spine_tilt': abs(current_features.spine_tilt - baseline_features.spine_tilt),
            'head_forward_distance': abs(current_features.head_forward_distance - baseline_features.head_forward_distance)
        }
        
        return deviations