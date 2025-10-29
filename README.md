
# Head Direction Tracking using MediaPipe FaceMesh & OpenCV


A real-time head orientation tracking system that uses MediaPipe FaceMesh 
to analyze facial landmark distribution and classify head direction into: 
UP, DOWN, LEFT, RIGHT, and CENTER. The system supports calibration, smoothing, 
hysteresis, and colored visualization overlays for stable and intuitive tracking. 
It is suitable for human-computer interaction, accessibility interfaces, robotics 
control, and gesture-based applications.

------------------------------------------------------------
## KEY FEATURES
------------------------------------------------------------
• Real-time face tracking using webcam  
• Direction classification: `UP / DOWN / LEFT / RIGHT / CENTER  `
• 468 FaceMesh landmarks  
• Color-coded region visualization  
• Calibration for neutral center position  
• Smoothing + hysteresis to avoid flickering  
• Bounding box and grid overlays  
• Debug values for yaw/pitch and region counts  

------------------------------------------------------------
TECHNOLOGIES USED
------------------------------------------------------------
• Python 3  
• OpenCV  
• MediaPipe  
• NumPy  

------------------------------------------------------------
INSTALLATION
------------------------------------------------------------
Install required dependencies:

`pip install opencv-python mediapipe numpy`

------------------------------------------------------------
HOW TO USE
------------------------------------------------------------
1. Connect a webcam to your PC or use your laptop camera.  
2. Run the script:

   `python head_direction_tracking.py`

3. Position your face clearly inside the camera frame.  
4. Ensure proper lighting for better tracking accuracy.  
5. To calibrate:
   • Look straight toward the camera  
   • Press **C** to set the neutral CENTER position  
6. Move your head:
   • Left, Right → Horizontal rotation  
   • Up, Down   → Vertical tilt  
7. View output:
   • Colored mesh shows landmark regions  
   • Direction label shown on screen  
   • Debug text shows detection values  
8. Press **Q** to exit the application  

------------------------------------------------------------
DETECTION LOGIC (SUMMARY)
------------------------------------------------------------
• Facial landmarks are categorized into 5 zones:
  `LEFT / RIGHT / UP / DOWN / CENTER`
• Asymmetry scores:
 ` S_yaw   = (Right − Left) / (Right + Left)
  S_pitch = (Up − Down) / (Up + Down)`
• Calibration removes user bias  
• Smoothing reduces noise  
• Hysteresis avoids rapid switching  

Color codes:
*LEFT = Red | RIGHT = Yellow | UP = Blue | DOWN = Green | CENTER = White*

------------------------------------------------------------
FUTURE ENHANCEMENTS
------------------------------------------------------------
• Multi-face tracking  
• Auto-focus and dynamic face crop  
• ESP32 / Arduino serial control  
• Integration into Assistive and HCI systems  

------------------------------------------------------------
AUTHOR
------------------------------------------------------------
Mohammed Shehsin Thamarachalil Abdulresak  
Robotics & Automation Engineering  
Poznań University of Technology | Poland

GitHub Repository: https://github.com/Mohammed-Shehsin/head_direction_tracking

------------------------------------------------------------
PROJECT STATUS: STABLE & WORKING
------------------------------------------------------------
