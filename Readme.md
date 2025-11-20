-Posture Detection System-
A real-time posture monitoring application built using Python, OpenCV, and MediaPipe Pose.
The system detects whether the user is sitting with good posture or bad posture based on the ear–shoulder–hip angle, displays alerts on-screen, and plays a warning sound when poor posture is maintained for too long.

Features-

✔ Real-time posture detection using MediaPipe Pose

✔ Calculates body alignment using geometric angle measurement

✔ Detects good posture vs bad posture

✔ Displays angle and on-screen visual warnings

✔ Plays alert sound when bad posture lasts > 5 seconds

✔ Easy to use — runs directly from your webcam

Tech Stack-

Python

OpenCV

MediaPipe

NumPy

PROJECT STRUCTURE
posture-detector/
│── posture.py        # Main posture detection script
│── README.md

Required Libraries -
pip install opencv-python mediapipe numpy

How It Works
🔸 1. Pose Detection

MediaPipe identifies key landmarks such as:

Ear

Shoulder

Hip

These points form the basis of posture evaluation.

🔸 2. Angle Calculation

The code computes the angle formed at the shoulder using:

ear → shoulder → hip


Angle ≈ 180° → Good posture

Angle < 160° → Bad posture

🔸 3. Bad Posture Alerts

If bad posture continues for more than 5 seconds:

“SIT UP STRAIGHT!” message appears on screen

System plays an alert sound

Timer resets when you correct your posture

📸 Screenshots (Optional)

Add screenshots of detection window here, e.g.:

![Screenshot](assets/screenshot.png)

🔔 Alert System

The script includes cross-platform audio alerts:

Uses winsound on Windows

Uses system sound on macOS/Linux

Falls back to terminal beep if sound is unavailable
