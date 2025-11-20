import cv2
import mediapipe as mp
import numpy as np
import time
import math

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calculate_angle(point1, point2, point3):
    """
    Calculate angle between three points
    point2 is the vertex of the angle
    """
    # Convert to numpy arrays for easier calculation
    a = np.array(point1)  # First point
    b = np.array(point2)  # Vertex point
    c = np.array(point3)  # Third point
    
    # Calculate vectors
    ba = a - b
    bc = c - b
    
    # Calculate angle using dot product
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    
    # Prevent domain errors
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    
    # Convert to degrees
    angle = np.arccos(cosine_angle)
    return np.degrees(angle)

def check_posture(landmarks, image_width, image_height):
    """
    Check if posture is good or bad based on ear-shoulder-hip alignment
    Returns True if posture is good, False if bad
    """
    # Get landmark points (normalized coordinates)
    left_ear = landmarks[mp_pose.PoseLandmark.LEFT_EAR.value]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    
    # Convert to pixel coordinates
    ear_point = [left_ear.x * image_width, left_ear.y * image_height]
    shoulder_point = [left_shoulder.x * image_width, left_shoulder.y * image_height]
    hip_point = [left_hip.x * image_width, left_hip.y * image_height]
    
    # Calculate angle between ear-shoulder-hip
    angle = calculate_angle(ear_point, shoulder_point, hip_point)
    
    # Good posture: angle should be close to 180 degrees (straight line)
    # Bad posture: angle significantly less than 180 (forward head posture)
    # Threshold: if angle < 160 degrees, consider it bad posture
    return angle > 160, angle

def play_alert_sound():
    """
    Play a simple beep sound (works on most systems)
    You can replace this with a custom sound file if needed
    """
    try:
        # This works on Windows
        import winsound
        winsound.Beep(1000, 500)  # Frequency: 1000Hz, Duration: 500ms
    except ImportError:
        try:
            # This works on macOS/Linux
            import os
            os.system('afplay /System/Library/Sounds/Ping.aiff')
        except:
            # Fallback - print to console
            print("\a")  # ASCII bell character

def main():
    # Initialize video capture
    cap = cv2.VideoCapture(0)  # 0 for default camera
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Variables for tracking bad posture duration
    bad_posture_start_time = None
    warning_displayed = False
    last_alert_time = 0
    alert_interval = 10  # seconds between alerts
    
    print("Posture Detection Started!")
    print("Press 'q' to quit")
    print("Sit up straight and look at the camera")
    
    while True:
        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Get frame dimensions
        height, width, _ = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Pose
        results = pose.process(rgb_frame)
        
        # Draw pose landmarks on the frame
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, 
                results.pose_landmarks, 
                mp_pose.POSE_CONNECTIONS
            )
            
            # Check posture
            is_good_posture, angle = check_posture(
                results.pose_landmarks.landmark, 
                width, 
                height
            )
            
            current_time = time.time()
            
            if is_good_posture:
                # Reset bad posture timer
                bad_posture_start_time = None
                warning_displayed = False
                
                # Display good posture message
                cv2.putText(frame, f"Good Posture! Angle: {angle:.1f}°", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
            else:
                # Track bad posture duration
                if bad_posture_start_time is None:
                    bad_posture_start_time = current_time
                
                bad_posture_duration = current_time - bad_posture_start_time
                
                # Display bad posture warning
                cv2.putText(frame, f"Bad Posture! Angle: {angle:.1f}°", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                cv2.putText(frame, f"Duration: {bad_posture_duration:.1f}s", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # If bad posture for more than 5 seconds
                if bad_posture_duration > 5:
                    if not warning_displayed:
                        warning_displayed = True
                        print("WARNING: Bad posture detected for more than 5 seconds!")
                    
                    # Display warning on screen
                    cv2.putText(frame, "SIT UP STRAIGHT!", 
                               (width//2 - 200, height//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                    
                    # Play alert sound (with interval to avoid spam)
                    if current_time - last_alert_time > alert_interval:
                        play_alert_sound()
                        last_alert_time = current_time
        
        else:
            # No pose detected
            cv2.putText(frame, "No pose detected. Please sit in view of camera.", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Add instructions
        cv2.putText(frame, "Press 'q' to quit", 
                   (width - 200, height - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Display the frame
        cv2.imshow('Posture Detection', frame)
        
        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print("Application closed.")

if __name__ == "__main__":
    main()