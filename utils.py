import numpy as np
import time
from typing import List, Tuple

def calculate_angle(point1: List[float],point2: List[float],point3: List[float],) -> float:
    
    a = np.array(point1)
    b = np.array(point2)
    c = np.array(point3)
    
    ba = a-b
    bc = c-b
    cosine_angle = np.dot(ba , bc)/ (np.linalg.norm(ba)*np.linalg.norm(bc))
    angle = np.arccos(cosine_angle)
    return np.degrees(angle)

def calculate_distance(point1: List[float],point2: List[float]) -> float:
    return np.linalg.norm(np.array(point1)-np.array(point2))

def normalize_value(value: float , min_val: float , max_val: float)->float:
    if max_val - min_val ==0:
        return 0.5
    
    return np.clip((value- min_val)/(max_val - min_val), 0, 1)

class AlertSound:
    def __init__(self , cooldown_seconds: float = 5.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time =0.0
        
    def play(self)->bool:
        current_time = time.time()
        if current_time - self.last_alert_time > self.cooldown_seconds:
            self.last_alert_time = current_time
            return True
        return False
    
    def _play_sound(self):
        """
        Internal method to play the actual sound.
        Tries multiple methods for cross-platform compatibility.
        """
        try:
            # Windows
            import winsound
            winsound.Beep(1000, 500)  # 1000Hz for 500ms
        except ImportError:
            try:
                # macOS
                import os
                os.system('afplay /System/Library/Sounds/Ping.aiff')
            except:
                try:
                    # Linux with beep command
                    import os
                    os.system('beep -f 1000 -l 500')
                except:
                    # Fallback: ASCII bell character
                    print("\a")
                    
class TemporalBuffer:
    def __init__(self, size: int = 30):
        self.size = size
        self.buffer = []
        
    def add(self , value: float):
        self.buffer.append(value)
        if len(self.buffer)> self.size:
            self.buffer.pop(0)
            
    def get_average(self)->float:
        if not self.buffer:
            return 0.0
        return np.mean(self.buffer)
    def get_std(self) -> float:
        if len(self.buffer) < 2:
            return 0.0
        return np.std(self.buffer)
    
    def is_full(self)-> bool:
        return len(self.buffer)>= self.size
    def clear(self):
        """Clear all values from buffer."""
        self.buffer = []
    
    def __len__(self) -> int:
        """Get current number of values in buffer."""
        return len(self.buffer)
    
def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
    
    Returns:
        Formatted string like "1h 23m 45s" or "45s"
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_timestamp() -> str:
    """
    Get current timestamp as formatted string.
    
    Returns:
        Timestamp in format "YYYY-MM-DD HH:MM:SS"
    """
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")



    

