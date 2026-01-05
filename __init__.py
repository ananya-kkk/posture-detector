"""
Posture Detection System
A production-ready real-time posture monitoring application.

Modules:
- camera: Camera management
- pose_estimator: MediaPipe pose detection
- feature_extractor: Multi-feature extraction
- posture_classifier: Posture scoring and classification
- alert_manager: Alert management and analytics
- utils: Utility functions
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .camera import Camera
from .pose_estimator import PoseEstimator
from .feature_extractor import FeatureExtractor, PostureFeatures
from .posture_classifier import PostureClassifier
from .alert_manager import AlertManager, PostureAnalytics
from .utils import calculate_angle, AlertSound, TemporalBuffer

__all__ = [
    'Camera',
    'PoseEstimator',
    'FeatureExtractor',
    'PostureFeatures',
    'PostureClassifier',
    'AlertManager',
    'PostureAnalytics',
    'calculate_angle',
    'AlertSound',
    'TemporalBuffer',
]