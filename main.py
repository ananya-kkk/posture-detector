"""
Main application for real-time posture detection system.
Production-ready implementation with calibration, analytics, and alerts.
"""

import cv2
import time
import sys
from typing import Optional

from camera import Camera
from pose_estimator import PoseEstimator
from feature_extractor import FeatureExtractor, PostureFeatures
from posture_classifier import PostureClassifier
from alert_manager import AlertManager
from utils import format_duration


class PostureDetectionApp:
    """
    Main application class for posture detection.
    Orchestrates all components and manages application lifecycle.
    """
    
    def __init__(
        self,
        camera_index: int = 0,
        enable_calibration: bool = True,
        calibration_duration: float = 10.0
    ):
        """
        Initialize posture detection application.
        
        Args:
            camera_index: Camera device index
            enable_calibration: Whether to run calibration phase
            calibration_duration: Duration of calibration in seconds
        """
        self.camera_index = camera_index
        self.enable_calibration = enable_calibration
        self.calibration_duration = calibration_duration
        
        # Initialize components
        self.camera = Camera(camera_index=camera_index)
        self.pose_estimator = PoseEstimator()
        self.feature_extractor = FeatureExtractor()
        self.classifier = PostureClassifier(
            temporal_window_size=30,
            bad_posture_threshold=60.0,
            alert_duration_seconds=5.0
        )
        self.alert_manager = AlertManager(
            alert_duration_threshold=5.0,
            alert_cooldown=10.0
        )
        
        # State
        self.is_running = False
        self.calibration_complete = False
    
    def run(self):
        """Main application loop."""
        print("\n" + "="*60)
        print("POSTURE DETECTION SYSTEM")
        print("="*60)
        
        # Start camera
        if not self.camera.start():
            print("Failed to start camera. Exiting.")
            return
        
        # Run calibration if enabled
        if self.enable_calibration:
            if not self._run_calibration():
                print("Calibration failed. Running without calibration.")
        
        # Run main detection loop
        self._run_detection_loop()
        
        # Cleanup
        self._cleanup()
    
    def _run_calibration(self) -> bool:
        """
        Run calibration phase where user sits with good posture.
        
        Returns:
            True if calibration successful, False otherwise
        """
        print("\n" + "="*60)
        print("CALIBRATION PHASE")
        print("="*60)
        print(f"Duration: {self.calibration_duration} seconds")
        print("\nInstructions:")
        print("  1. Sit up straight with good posture")
        print("  2. Keep your head level and shoulders relaxed")
        print("  3. Face the camera directly")
        print("  4. Stay still and maintain this posture")
        print("\nCalibration will start in 3 seconds...")
        
        # Countdown
        for i in range(3, 0, -1):
            print(f"{i}...")
            time.sleep(1)
        
        print("CALIBRATING... Please hold your posture!\n")
        
        calibration_start = time.time()
        frame_width, frame_height = self.camera.get_dimensions()
        samples_collected = 0
        
        while time.time() - calibration_start < self.calibration_duration:
            # Read frame
            ret, frame = self.camera.read_frame()
            if not ret:
                continue
            
            # Process pose
            results = self.pose_estimator.process_frame(frame)
            
            if results:
                # Extract landmarks
                landmark_coords = self.pose_estimator.get_all_landmark_coords(
                    results, frame_width, frame_height
                )
                
                # Extract features
                features = self.feature_extractor.extract_features(landmark_coords)
                
                if features:
                    self.classifier.add_calibration_sample(features)
                    samples_collected += 1
                
                # Draw pose on frame
                self.pose_estimator.draw_landmarks(frame, results)
            
            # Calculate remaining time
            elapsed = time.time() - calibration_start
            remaining = self.calibration_duration - elapsed
            
            # Display calibration progress
            progress_text = f"Calibrating: {remaining:.1f}s remaining"
            cv2.putText(
                frame, progress_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 255), 2
            )
            
            # Progress bar
            bar_width = frame_width - 40
            bar_height = 30
            bar_x = 20
            bar_y = 60
            
            progress_ratio = elapsed / self.calibration_duration
            filled_width = int(bar_width * progress_ratio)
            
            # Draw progress bar
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), (0, 255, 0), -1)
            
            cv2.imshow('Posture Detection - Calibration', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nCalibration cancelled by user")
                return False
        
        # Finalize calibration
        success = self.classifier.finalize_calibration()
        
        if success:
            print(f"\n✓ Calibration complete! Collected {samples_collected} samples")
            print("Your baseline posture has been recorded.")
            self.calibration_complete = True
        else:
            print(f"\n✗ Calibration failed. Only {samples_collected} samples collected.")
        
        print("\nStarting detection in 2 seconds...")
        time.sleep(2)
        
        return success
    
    def _run_detection_loop(self):
        """Main detection loop for real-time posture monitoring."""
        print("\n" + "="*60)
        print("POSTURE DETECTION ACTIVE")
        print("="*60)
        print("Press 'q' to quit and view session summary")
        print("="*60 + "\n")
        
        self.is_running = True
        frame_width, frame_height = self.camera.get_dimensions()
        
        while self.is_running:
            # Read frame
            ret, frame = self.camera.read_frame()
            if not ret:
                print("Failed to read frame")
                break
            
            # Process pose
            results = self.pose_estimator.process_frame(frame)
            
            if results:
                # Extract landmarks
                landmark_coords = self.pose_estimator.get_all_landmark_coords(
                    results, frame_width, frame_height
                )
                
                # Extract features
                features = self.feature_extractor.extract_features(landmark_coords)
                
                if features:
                    # Update classifier and get score
                    posture_score = self.classifier.update(features)
                    is_good = self.classifier.is_good_posture(posture_score)
                    status = self.classifier.get_posture_status(posture_score)
                    
                    # Update alert manager
                    should_alert, bad_duration = self.alert_manager.update(
                        is_good,
                        posture_score,
                        features.to_dict()
                    )
                    
                    # Draw visualization
                    self._draw_visualization(
                        frame, features, posture_score, is_good, status,
                        should_alert, bad_duration
                    )
                    
                    # Draw pose landmarks
                    self.pose_estimator.draw_landmarks(frame, results)
                
                else:
                    self._draw_no_features_message(frame)
            
            else:
                self._draw_no_pose_message(frame)
            
            # Display frame
            cv2.imshow('Posture Detection', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.is_running = False
    
    def _draw_visualization(
        self,
        frame,
        features: PostureFeatures,
        score: float,
        is_good: bool,
        status: str,
        should_alert: bool,
        bad_duration: float
    ):
        """
        Draw posture visualization on frame.
        
        Args:
            frame: Image frame to draw on
            features: Current posture features
            score: Posture score (0-100)
            is_good: Whether posture is good
            status: Posture status string
            should_alert: Whether alert is active
            bad_duration: Duration of bad posture
        """
        height, width = frame.shape[:2]
        
        # Color based on posture quality
        if is_good:
            color = (0, 255, 0)  # Green
        else:
            color = (0, 0, 255)  # Red
        
        # Posture score (large, prominent)
        score_text = f"Score: {score:.1f}"
        cv2.putText(frame, score_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Status text
        status_text = f"Status: {status}"
        cv2.putText(frame, status_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Posture score bar
        bar_x = 10
        bar_y = 100
        bar_width = 300
        bar_height = 30
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
        
        # Filled portion based on score
        filled_width = int(bar_width * (score / 100))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), color, -1)
        
        # Bad posture duration warning
        if not is_good and bad_duration > 0:
            duration_text = f"Bad Posture: {bad_duration:.1f}s"
            cv2.putText(frame, duration_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Alert warning (large, centered)
        if should_alert:
            alert_text = "SIT UP STRAIGHT!"
            text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)[0]
            text_x = (width - text_size[0]) // 2
            text_y = height // 2
            
            # Draw alert text with background
            cv2.rectangle(
                frame,
                (text_x - 10, text_y - text_size[1] - 10),
                (text_x + text_size[0] + 10, text_y + 10),
                (0, 0, 0),
                -1
            )
            cv2.putText(frame, alert_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        
        # Feature details (small, bottom-left)
        y_offset = height - 100
        detail_color = (200, 200, 200)
        font_scale = 0.5
        
        cv2.putText(frame, f"Neck Angle: {features.neck_angle:.1f}°", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, detail_color, 1)
        cv2.putText(frame, f"Shoulder Align: {features.shoulder_alignment:.1f}px", 
                   (10, y_offset + 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, detail_color, 1)
        cv2.putText(frame, f"Spine Tilt: {features.spine_tilt:.1f}px", 
                   (10, y_offset + 40), cv2.FONT_HERSHEY_SIMPLEX, font_scale, detail_color, 1)
        
        # Instructions (bottom-right)
        cv2.putText(frame, "Press 'q' to quit", 
                   (width - 180, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    def _draw_no_pose_message(self, frame):
        """Draw message when no pose is detected."""
        cv2.putText(
            frame,
            "No pose detected. Please sit in view of camera.",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
    
    def _draw_no_features_message(self, frame):
        """Draw message when features cannot be extracted."""
        cv2.putText(
            frame,
            "Cannot extract features. Ensure full body is visible.",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
    
    def _cleanup(self):
        """Cleanup resources and display session summary."""
        print("\nShutting down...")
        
        # End any ongoing event
        self.alert_manager.analytics.end_event()
        
        # Release resources
        self.camera.release()
        self.pose_estimator.close()
        cv2.destroyAllWindows()
        
        # Print session summary
        self.alert_manager.print_session_summary()
        
        # Export data
        try:
            self.alert_manager.analytics.export_to_csv('posture_session.csv')
            self.alert_manager.analytics.export_to_json('posture_session.json')
            print("Session data exported successfully!")
        except Exception as e:
            print(f"Error exporting data: {e}")
        
        print("\nThank you for using Posture Detection System!")


def main():
    """Entry point for the application."""
    try:
        # Configuration
        ENABLE_CALIBRATION = True  # Set to False to skip calibration
        CALIBRATION_DURATION = 10.0  # seconds
        
        # Create and run application
        app = PostureDetectionApp(
            camera_index=0,
            enable_calibration=ENABLE_CALIBRATION,
            calibration_duration=CALIBRATION_DURATION
        )
        
        app.run()
    
    except KeyboardInterrupt:
        print("\n\nApplication interrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()