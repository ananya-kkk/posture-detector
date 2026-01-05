"""
Camera management module for posture detection system.
Handles video capture initialization and frame reading.
"""
import cv2
import numpy as np
from typing import Optional, Tuple

class Camera:
    """
    Manages video capture from webcam with frame preprocessing.
    """
    def __init__(self , camera_index: int =0 , mirror: bool = True):
        """
        Initialize camera capture.
        
        Args:
            camera_index: Camera device index (0 for default camera)
            mirror: Whether to flip frame horizontally for mirror effect
        """
        self.camera_index = camera_index
        self.mirror = mirror
        self.cap = None
        self.is_opened = False
        self.frame_width = 0
        self.frame_height = 0
        
    def start(self) -> bool:
        """
        Start the camera capture.
        
        Returns:
            True if camera opened successfully, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open camera at index {self.camera_index}")
            return False
        self.is_opened = True
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.is_opened = True
        print(f"Camera started: {self.frame_width}x{self.frame_height}")
        return True
    
    def read_frame(self) -> Tuple[bool , Optional[np.ndarray]]:
        """
        Read a single frame from camera.
        
        Returns:
            Tuple of (success, frame):
                - success: True if frame was read successfully
                - frame: BGR frame as numpy array, or None if failed
        """
        if not self.is_opened or self.cap is None:
            return False, None
        ret , frame = self.cap.read()
        if not ret:
            return False , None
        if self.mirror:
            frame = cv2.flip(frame , 1)
        return True , frame
    
    def get_dimensions(self) ->Tuple[int , int]:
        return self.frame_width , self.frame_height
    
    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            print("Camera released")
            
    def __enter__(self):
        """Context manager entry. These methods allow you to use the class with a with statement."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
             