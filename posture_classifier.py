"""
Posture classification module with calibration and scoring.
Classifies posture quality based on multiple features.
"""

import numpy as np
from typing import Optional, List
from feature_extractor import PostureFeatures
from utils import TemporalBuffer, normalize_value


class PostureClassifier:
    """
    Classifies posture quality using feature-based scoring and calibration.
    Supports user-specific baseline calibration.
    """
    
    def __init__(
        self,
        temporal_window_size: int = 30,
        bad_posture_threshold: float = 60.0,
        alert_duration_seconds: float = 5.0
    ):
        """
        Initialize posture classifier.
        
        Args:
            temporal_window_size: Number of frames for temporal smoothing
            bad_posture_threshold: Score below this is considered bad posture (0-100)
            alert_duration_seconds: Duration of bad posture before alert
        """
        self.temporal_window_size = temporal_window_size
        self.bad_posture_threshold = bad_posture_threshold
        self.alert_duration_seconds = alert_duration_seconds
        
        # Temporal smoothing buffers
        self.score_buffer = TemporalBuffer(temporal_window_size)
        
        # Calibration baseline
        self.baseline_features: Optional[PostureFeatures] = None
        self.is_calibrated = False
        self.calibration_samples: List[PostureFeatures] = []
        
        # Default thresholds (used if not calibrated)
        self.default_thresholds = {
            'neck_angle_min': 160.0,  # Good posture: > 160°
            'shoulder_alignment_max': 30.0,  # Good posture: < 30px difference
            'spine_tilt_max': 50.0,  # Good posture: < 50px offset
            'head_forward_max': 40.0  # Good posture: < 40px forward
        }
        
        # Feature weights for score calculation
        self.feature_weights = {
            'neck_angle': 0.40,
            'shoulder_alignment': 0.20,
            'spine_tilt': 0.20,
            'head_forward_distance': 0.20
        }
    
    def add_calibration_sample(self, features: PostureFeatures):
        """
        Add a sample during calibration phase.
        
        Args:
            features: Posture features from current frame
        """
        self.calibration_samples.append(features)
    
    def finalize_calibration(self) -> bool:
        """
        Compute baseline from calibration samples.
        
        Returns:
            True if calibration successful, False if insufficient samples
        """
        if len(self.calibration_samples) < 10:
            print("Warning: Insufficient calibration samples")
            return False
        
        # Calculate average of all calibration samples
        avg_neck_angle = np.mean([s.neck_angle for s in self.calibration_samples])
        avg_shoulder_align = np.mean([s.shoulder_alignment for s in self.calibration_samples])
        avg_spine_tilt = np.mean([s.spine_tilt for s in self.calibration_samples])
        avg_head_forward = np.mean([s.head_forward_distance for s in self.calibration_samples])
        
        self.baseline_features = PostureFeatures(
            neck_angle=avg_neck_angle,
            shoulder_alignment=avg_shoulder_align,
            spine_tilt=avg_spine_tilt,
            head_forward_distance=avg_head_forward
        )
        
        self.is_calibrated = True
        print(f"Calibration complete with {len(self.calibration_samples)} samples")
        print(f"Baseline: {self.baseline_features}")
        
        return True
    
    def calculate_posture_score(self, features: PostureFeatures) -> float:
        """
        Calculate posture score from 0-100 (100 = perfect posture).
        
        Args:
            features: Current posture features
        
        Returns:
            Posture score between 0 and 100
        """
        if self.is_calibrated and self.baseline_features:
            return self._calculate_score_calibrated(features)
        else:
            return self._calculate_score_default(features)
    
    def _calculate_score_default(self, features: PostureFeatures) -> float:
        """
        Calculate score using default thresholds (no calibration).
        
        Args:
            features: Current posture features
        
        Returns:
            Posture score between 0 and 100
        """
        # Score for neck angle (higher angle = better)
        neck_score = normalize_value(
            features.neck_angle,
            150.0,  # Minimum acceptable
            180.0   # Perfect
        ) * 100
        
        # Score for shoulder alignment (lower difference = better)
        shoulder_score = (1 - normalize_value(
            features.shoulder_alignment,
            0.0,
            self.default_thresholds['shoulder_alignment_max'] * 2
        )) * 100
        
        # Score for spine tilt (lower offset = better)
        spine_score = (1 - normalize_value(
            features.spine_tilt,
            0.0,
            self.default_thresholds['spine_tilt_max'] * 2
        )) * 100
        
        # Score for head forward distance (lower = better)
        head_score = (1 - normalize_value(
            features.head_forward_distance,
            0.0,
            self.default_thresholds['head_forward_max'] * 2
        )) * 100
        
        # Weighted average
        total_score = (
            neck_score * self.feature_weights['neck_angle'] +
            shoulder_score * self.feature_weights['shoulder_alignment'] +
            spine_score * self.feature_weights['spine_tilt'] +
            head_score * self.feature_weights['head_forward_distance']
        )
        
        return np.clip(total_score, 0, 100)
    
    def _calculate_score_calibrated(self, features: PostureFeatures) -> float:
        """
        Calculate score based on deviation from calibrated baseline.
        
        Args:
            features: Current posture features
        
        Returns:
            Posture score between 0 and 100
        """
        baseline = self.baseline_features
        
        # Calculate deviations from baseline
        neck_deviation = abs(features.neck_angle - baseline.neck_angle)
        shoulder_deviation = abs(features.shoulder_alignment - baseline.shoulder_alignment)
        spine_deviation = abs(features.spine_tilt - baseline.spine_tilt)
        head_deviation = abs(features.head_forward_distance - baseline.head_forward_distance)
        
        # Convert deviations to scores (less deviation = higher score)
        neck_score = (1 - normalize_value(neck_deviation, 0, 30)) * 100
        shoulder_score = (1 - normalize_value(shoulder_deviation, 0, 40)) * 100
        spine_score = (1 - normalize_value(spine_deviation, 0, 60)) * 100
        head_score = (1 - normalize_value(head_deviation, 0, 50)) * 100
        
        # Weighted average
        total_score = (
            neck_score * self.feature_weights['neck_angle'] +
            shoulder_score * self.feature_weights['shoulder_alignment'] +
            spine_score * self.feature_weights['spine_tilt'] +
            head_score * self.feature_weights['head_forward_distance']
        )
        
        return np.clip(total_score, 0, 100)
    
    def update(self, features: PostureFeatures) -> float:
        """
        Update classifier with new features and get smoothed score.
        
        Args:
            features: Current posture features
        
        Returns:
            Smoothed posture score
        """
        # Calculate instant score
        instant_score = self.calculate_posture_score(features)
        
        # Add to temporal buffer
        self.score_buffer.add(instant_score)
        
        # Return smoothed score
        return self.score_buffer.get_average()
    
    def is_good_posture(self, score: float) -> bool:
        """
        Determine if posture is good based on score.
        
        Args:
            score: Posture score (0-100)
        
        Returns:
            True if good posture, False if bad
        """
        return score >= self.bad_posture_threshold
    
    def get_posture_status(self, score: float) -> str:
        """
        Get human-readable posture status.
        
        Args:
            score: Posture score (0-100)
        
        Returns:
            Status string: "Excellent", "Good", "Fair", or "Poor"
        """
        if score >= 85:
            return "Excellent"
        elif score >= 70:
            return "Good"
        elif score >= 50:
            return "Fair"
        else:
            return "Poor"
    
    def reset(self):
        """Reset temporal buffers."""
        self.score_buffer.clear()