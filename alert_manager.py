"""
Alert management and analytics logging module.
Tracks posture metrics and manages notifications.
"""

import time
import json
import csv
from datetime import datetime
from typing import List, Dict, Optional
from utils import AlertSound, format_duration, get_timestamp


class PostureEvent:
    """
    Represents a posture event (good or bad period).
    """
    
    def __init__(self, is_good: bool, start_time: float, score: float):
        """
        Initialize posture event.
        
        Args:
            is_good: True if good posture, False if bad
            start_time: Event start timestamp
            score: Posture score when event started
        """
        self.is_good = is_good
        self.start_time = start_time
        self.end_time: Optional[float] = None
        self.score = score
        self.duration: float = 0.0
    
    def end_event(self, end_time: float):
        """
        Mark event as ended.
        
        Args:
            end_time: Event end timestamp
        """
        self.end_time = end_time
        self.duration = end_time - self.start_time
    
    def to_dict(self) -> Dict:
        """Convert event to dictionary."""
        return {
            'type': 'good' if self.is_good else 'bad',
            'start_time': datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S'),
            'duration': round(self.duration, 2),
            'score': round(self.score, 2)
        }


class PostureAnalytics:
    """
    Tracks and analyzes posture statistics over a session.
    """
    
    def __init__(self):
        """Initialize analytics tracker."""
        self.session_start_time = time.time()
        self.events: List[PostureEvent] = []
        self.current_event: Optional[PostureEvent] = None
        
        # Metrics
        self.total_good_time = 0.0
        self.total_bad_time = 0.0
        self.longest_bad_duration = 0.0
        self.longest_good_duration = 0.0
        self.alert_count = 0
        
        # Frame-by-frame log for detailed analysis
        self.frame_logs: List[Dict] = []
    
    def log_frame(self, score: float, is_good: bool, features: Dict):
        """
        Log data for current frame.
        
        Args:
            score: Posture score
            is_good: Whether posture is good
            features: Dictionary of posture features
        """
        log_entry = {
            'timestamp': get_timestamp(),
            'score': round(score, 2),
            'status': 'good' if is_good else 'bad',
            **{k: round(v, 2) for k, v in features.items()}
        }
        self.frame_logs.append(log_entry)
        
        # Keep only last 1000 frames to avoid memory issues
        if len(self.frame_logs) > 1000:
            self.frame_logs.pop(0)
    
    def start_event(self, is_good: bool, score: float):
        """
        Start tracking a new posture event.
        
        Args:
            is_good: True if good posture event
            score: Current posture score
        """
        # End previous event if exists
        if self.current_event:
            self.end_event()
        
        # Start new event
        self.current_event = PostureEvent(is_good, time.time(), score)
    
    def end_event(self):
        """End current event and update statistics."""
        if not self.current_event:
            return
        
        # Finalize event
        self.current_event.end_event(time.time())
        
        # Update statistics
        if self.current_event.is_good:
            self.total_good_time += self.current_event.duration
            self.longest_good_duration = max(
                self.longest_good_duration,
                self.current_event.duration
            )
        else:
            self.total_bad_time += self.current_event.duration
            self.longest_bad_duration = max(
                self.longest_bad_duration,
                self.current_event.duration
            )
        
        # Save event
        self.events.append(self.current_event)
        self.current_event = None
    
    def increment_alert_count(self):
        """Increment alert counter."""
        self.alert_count += 1
    
    def get_session_duration(self) -> float:
        """
        Get total session duration.
        
        Returns:
            Session duration in seconds
        """
        return time.time() - self.session_start_time
    
    def get_statistics(self) -> Dict:
        """
        Get session statistics summary.
        
        Returns:
            Dictionary of statistics
        """
        session_duration = self.get_session_duration()
        
        # Calculate percentages
        good_percentage = (self.total_good_time / session_duration * 100) if session_duration > 0 else 0
        bad_percentage = (self.total_bad_time / session_duration * 100) if session_duration > 0 else 0
        
        return {
            'session_duration': format_duration(session_duration),
            'total_good_time': format_duration(self.total_good_time),
            'total_bad_time': format_duration(self.total_bad_time),
            'good_posture_percentage': round(good_percentage, 1),
            'bad_posture_percentage': round(bad_percentage, 1),
            'longest_good_streak': format_duration(self.longest_good_duration),
            'longest_bad_streak': format_duration(self.longest_bad_duration),
            'total_alerts': self.alert_count,
            'total_events': len(self.events)
        }
    
    def export_to_csv(self, filename: str = 'posture_session.csv'):
        """
        Export frame logs to CSV file.
        
        Args:
            filename: Output CSV filename
        """
        if not self.frame_logs:
            print("No data to export")
            return
        
        with open(filename, 'w', newline='') as csvfile:
            fieldnames = self.frame_logs[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(self.frame_logs)
        
        print(f"Session data exported to {filename}")
    
    def export_to_json(self, filename: str = 'posture_session.json'):
        """
        Export session summary to JSON file.
        
        Args:
            filename: Output JSON filename
        """
        data = {
            'statistics': self.get_statistics(),
            'events': [event.to_dict() for event in self.events],
            'recent_frames': self.frame_logs[-100:]  # Last 100 frames
        }
        
        with open(filename, 'w') as jsonfile:
            json.dump(data, jsonfile, indent=2)
        
        print(f"Session summary exported to {filename}")


class AlertManager:
    """
    Manages alerts for bad posture detection.
    """
    
    def __init__(
        self,
        alert_duration_threshold: float = 5.0,
        alert_cooldown: float = 10.0
    ):
        """
        Initialize alert manager.
        
        Args:
            alert_duration_threshold: Seconds of bad posture before alert
            alert_cooldown: Seconds between alerts
        """
        self.alert_duration_threshold = alert_duration_threshold
        self.alert_sound = AlertSound(cooldown_seconds=alert_cooldown)
        
        self.bad_posture_start_time: Optional[float] = None
        self.alert_active = False
        self.analytics = PostureAnalytics()
    
    def update(self, is_good_posture: bool, score: float, features: Dict):
        """
        Update alert state based on current posture.
        
        Args:
            is_good_posture: True if current posture is good
            score: Current posture score
            features: Current posture features
        
        Returns:
            Tuple of (should_alert, bad_posture_duration)
        """
        current_time = time.time()
        
        # Log frame data
        self.analytics.log_frame(score, is_good_posture, features)
        
        if is_good_posture:
            # Reset bad posture tracking
            if self.bad_posture_start_time is not None:
                self.analytics.start_event(True, score)
            
            self.bad_posture_start_time = None
            self.alert_active = False
            return False, 0.0
        
        else:
            # Track bad posture duration
            if self.bad_posture_start_time is None:
                self.bad_posture_start_time = current_time
                self.analytics.start_event(False, score)
            
            bad_duration = current_time - self.bad_posture_start_time
            
            # Check if alert should be triggered
            if bad_duration >= self.alert_duration_threshold:
                if not self.alert_active:
                    self.alert_active = True
                    print(f"⚠️ ALERT: Bad posture detected for {bad_duration:.1f}s")
                
                # Play sound alert
                if self.alert_sound.play():
                    self.analytics.increment_alert_count()
                
                return True, bad_duration
            
            return False, bad_duration
    
    def get_analytics(self) -> PostureAnalytics:
        """
        Get analytics object.
        
        Returns:
            PostureAnalytics object
        """
        return self.analytics
    
    def print_session_summary(self):
        """Print session statistics to console."""
        stats = self.analytics.get_statistics()
        
        print("\n" + "="*50)
        print("SESSION SUMMARY")
        print("="*50)
        print(f"Total Duration:        {stats['session_duration']}")
        print(f"Good Posture Time:     {stats['total_good_time']} ({stats['good_posture_percentage']}%)")
        print(f"Bad Posture Time:      {stats['total_bad_time']} ({stats['bad_posture_percentage']}%)")
        print(f"Longest Good Streak:   {stats['longest_good_streak']}")
        print(f"Longest Bad Streak:    {stats['longest_bad_streak']}")
        print(f"Total Alerts:          {stats['total_alerts']}")
        print("="*50 + "\n")