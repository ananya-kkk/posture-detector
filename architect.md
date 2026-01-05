# System Architecture

## Overview

This document explains the architectural decisions and design patterns used in the Posture Detection System.

## Design Principles

### 1. Modularity
Each component has a single, well-defined responsibility:
- **Camera**: Video capture management
- **PoseEstimator**: Pose landmark detection
- **FeatureExtractor**: Feature computation from landmarks
- **PostureClassifier**: Scoring and classification logic
- **AlertManager**: Alert triggering and analytics
- **Utils**: Shared utilities and helpers

### 2. Loose Coupling
Components interact through well-defined interfaces, making them easy to test and replace independently.

### 3. High Cohesion
Related functionality is grouped together within modules.

## Component Details

### Camera Module
**Purpose**: Abstract video capture operations

**Key Features**:
- Context manager support for resource cleanup
- Configurable mirror mode
- Frame dimension tracking

**Design Decision**: Separate from main application logic to enable:
- Easy testing with mock camera feeds
- Support for different video sources (file, network stream)
- Clean resource management

### PoseEstimator Module
**Purpose**: Wrap MediaPipe Pose functionality

**Key Features**:
- Simplified landmark access
- Coordinate conversion (normalized → pixel)
- Drawing utilities

**Design Decision**: Encapsulation of MediaPipe-specific code allows:
- Easy switching to alternative pose detection libraries
- Consistent interface regardless of backend
- Centralized MediaPipe configuration

### FeatureExtractor Module
**Purpose**: Compute posture-related features from landmarks

**Key Features**:
- Multiple feature extraction methods
- Deviation calculation from baseline
- Feature encapsulation in PostureFeatures class

**Design Decision**: Separate feature extraction from classification allows:
- Feature engineering experimentation
- ML model integration (features as input)
- Clear separation between measurement and interpretation

### PostureClassifier Module
**Purpose**: Classify posture quality and compute scores

**Key Features**:
- Calibration-based and default scoring modes
- Temporal smoothing with circular buffers
- Configurable thresholds and weights

**Design Decision**: 
- **Temporal Smoothing**: Eliminates jitter and false positives
- **Calibration**: Personalizes detection to individual users
- **Score-based approach**: More nuanced than binary good/bad
- **Feature weights**: Allows tuning importance of different features

### AlertManager Module
**Purpose**: Manage alerts and track analytics

**Key Features**:
- Event tracking (good/bad posture periods)
- Alert cooldown mechanism
- Session statistics computation
- Data export (CSV, JSON)

**Design Decision**: Combining alerts and analytics because:
- Alerts depend on posture state tracking
- Analytics naturally extend from event tracking
- Reduces complexity of passing state between modules

## Data Flow

```
1. Camera captures frame
   ↓
2. PoseEstimator detects landmarks
   ↓
3. FeatureExtractor computes features
   ↓
4. PostureClassifier computes score
   ↓
5. AlertManager updates state and triggers alerts
   ↓
6. Main application renders visualization
```

## Key Algorithms

### Multi-Feature Posture Scoring

Instead of using a single angle threshold, the system combines multiple features:

```python
score = (
    neck_angle_score * 0.40 +
    shoulder_align_score * 0.20 +
    spine_tilt_score * 0.20 +
    head_forward_score * 0.20
)
```

**Rationale**: 
- Single features can have false positives
- Multiple features provide robustness
- Weighted combination allows tuning

### Temporal Smoothing

Uses a 30-frame circular buffer:

```python
buffer = [score_1, score_2, ..., score_30]
smoothed_score = average(buffer)
```

**Rationale**:
- Eliminates momentary movements
- Provides stable detection
- Prevents alert spam

### Calibration-Based Detection

Captures baseline during good posture:

```python
deviation = |current_feature - baseline_feature|
score = function(deviation)
```

**Rationale**:
- Accounts for individual body proportions
- More accurate than generic thresholds
- Adapts to user's natural posture

## Performance Considerations

### Memory Management
- **Circular Buffers**: Fixed-size buffers prevent memory growth
- **Frame Log Limiting**: Keep only recent 1000 frames
- **Lazy Evaluation**: Compute features only when pose detected

### Computational Efficiency
- **MediaPipe**: Hardware-accelerated pose detection
- **NumPy**: Vectorized operations for feature calculation
- **Minimal Rendering**: Only essential visualization elements

### Real-time Responsiveness
- **Frame Rate**: Target 20-30 FPS
- **Temporal Window**: 30 frames (~1 second at 30 FPS)
- **Alert Cooldown**: Prevents excessive notifications

## Extensibility Points

### Machine Learning Integration

The system is designed to easily integrate ML classifiers:

```python
class PostureClassifier:
    def __init__(self, use_ml=False, model_path=None):
        if use_ml:
            self.model = load_model(model_path)
    
    def calculate_posture_score(self, features):
        if self.use_ml:
            feature_vector = self._features_to_vector(features)
            return self.model.predict(feature_vector)
        else:
            return self._calculate_score_default(features)
```

### Alternative Feature Extractors

New features can be added without modifying other components:

```python
class AdvancedFeatureExtractor(FeatureExtractor):
    def extract_features(self, landmarks):
        base_features = super().extract_features(landmarks)
        advanced_features = self._extract_advanced(landmarks)
        return {**base_features, **advanced_features}
```

### Custom Alert Strategies

Alert logic can be customized:

```python
class CustomAlertManager(AlertManager):
    def should_trigger_alert(self, bad_duration, score):
        # Custom logic
        return super().should_trigger_alert(bad_duration, score)
```

## Testing Strategy

### Unit Tests
Each module can be tested independently:
- Mock camera frames for PoseEstimator
- Synthetic landmarks for FeatureExtractor
- Mock features for PostureClassifier

### Integration Tests
Test component interactions:
- Camera → PoseEstimator pipeline
- FeatureExtractor → PostureClassifier flow
- End-to-end calibration process

### Performance Tests
Measure:
- Frame processing time
- Memory usage over extended periods
- Alert accuracy with various postures

## Future Architecture Enhancements

### Multi-User Support
```python
class UserProfileManager:
    def load_profile(self, user_id):
        return baseline_features, preferences
    
    def save_profile(self, user_id, baseline, stats):
        pass
```

### Cloud Analytics
```python
class CloudAnalytics:
    def upload_session(self, session_data):
        # Upload to cloud database
        pass
    
    def get_historical_trends(self, user_id):
        # Fetch and visualize trends
        pass
```

### Pose Exercise Integration
```python
class ExerciseRecommender:
    def recommend_exercises(self, posture_weaknesses):
        # Based on feature analysis
        return exercise_list
```

## Configuration Management

### Environment-Based Configuration
```python
# config.py
import os

CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', 0))
CALIBRATION_DURATION = float(os.getenv('CALIBRATION_DURATION', 10.0))
BAD_POSTURE_THRESHOLD = float(os.getenv('BAD_POSTURE_THRESHOLD', 60.0))
```

### User Preferences
```python
# preferences.json
{
  "calibration_enabled": true,
  "alert_sound": true,
  "alert_cooldown": 10,
  "export_format": "both"
}
```

## Deployment Considerations

### Desktop Application
- Single executable using PyInstaller
- Bundled dependencies
- Auto-start with OS option

### Web Application
- Backend: Flask/FastAPI
- Frontend: React/Vue
- WebRTC for camera access
- Real-time websocket updates

### Mobile Application
- React Native or Flutter
- TensorFlow Lite for on-device ML
- Background monitoring capability
- Push notifications

## Conclusion

This architecture balances:
- **Simplicity**: Easy to understand and maintain
- **Flexibility**: Easy to extend and customize
- **Performance**: Real-time capable on standard hardware
- **Reliability**: Robust error handling and resource management

The modular design ensures that improvements to individual components don't require system-wide changes, making the codebase maintainable and scalable.