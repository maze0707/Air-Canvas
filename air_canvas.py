import math
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
import os
import colorsys
from datetime import datetime
from collections import deque

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# 1. Set up the new MediaPipe Tasks HandLandmarker (replaces mp.solutions.hands)
# ---------------------------------------------------------------------------
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task model (one-time setup)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.85,
    min_hand_presence_confidence=0.8,
    min_tracking_confidence=0.8,
)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

# 2. Setup Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

# 3. Create a blank canvas to draw on (same size as video frame)
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

# Variables to keep track of previous pointer position
xp, yp = 0, 0

# Rolling buffer of raw fingertip points, used to smooth out per-frame jitter
# before the exponential smoothing step runs on top of it. Try 3-7.
point_buffer = deque(maxlen=5)

# FIERY GLOW PALETTE (BGR Format) matching your reference image
GLOW_COLOR = (0, 69, 255)    # Vibrant Neon Orange/Red for the bloom
CORE_COLOR = (150, 255, 255)  # Soft bright yellow/white for the inner filament

# Precompute the glow color's HSV so we can drift its hue slightly per-frame
_glow_hue, _glow_sat, _glow_val = colorsys.rgb_to_hsv(
    GLOW_COLOR[2] / 255, GLOW_COLOR[1] / 255, GLOW_COLOR[0] / 255
)

# The secret sauce: Lower = smoother/delayed curves, Higher = snappier/rougher lines
SMOOTHING = 0.10

# VIDEO mode requires monotonically increasing timestamps in milliseconds
_start_time = time.time()

print("Air Canvas Started! Controls: 'c' to Clear, 's' to Save, 'q' to Quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Flip the frame horizontally so it acts like a mirror
    frame = cv2.flip(frame, 1)
    
    # Convert the BGR image to RGB for Mediapipe processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Wrap the frame as a MediaPipe Image and run detection (new Tasks API)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    frame_timestamp_ms = int((time.time() - _start_time) * 1000)
    results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
    
    # Reset pointer if no hand is detected
    drawing_mode = False

    if results.hand_landmarks:
        for landmarks in results.hand_landmarks:
            # landmarks is a list of 21 NormalizedLandmark points (x, y, z in [0,1])
            # Same indices as before: 8 = index tip, 12 = middle tip, 0 = wrist
            
            # Convert normalized coordinates to pixel coordinates
            h, w, c = frame.shape
            x1, y1 = int(landmarks[8].x * w), int(landmarks[8].y * h) # Index
            x2, y2 = int(landmarks[12].x * w), int(landmarks[12].y * h) # Middle
            
            wrist = landmarks[0]
            
            # Helper function: Check distance from a point to the wrist
            def get_dist(point):
                return math.hypot(landmarks[point].x - wrist.x, landmarks[point].y - wrist.y)

            # SMOOTH CHECK: Is the tip (8/12) further from the wrist than the joint (6/10)?
            index_finger_up = get_dist(8) > get_dist(6)
            middle_finger_up = get_dist(12) > get_dist(10)

            # Case 1: Only Index finger is up -> DRAWING MODE
            if index_finger_up and not middle_finger_up:
                drawing_mode = True

                # STAGE 1 SMOOTHING: rolling average of raw fingertip points to kill
                # frame-to-frame landmark jitter before it reaches the exponential filter
                point_buffer.append((x1, y1))
                avg_x = int(sum(p[0] for p in point_buffer) / len(point_buffer))
                avg_y = int(sum(p[1] for p in point_buffer) / len(point_buffer))

                if xp == 0 and yp == 0:
                    xp, yp = avg_x, avg_y

                # STAGE 2 SMOOTHING: exponential moving average toward the rolling-averaged point
                smooth_x = int(xp + (avg_x - xp) * SMOOTHING)
                smooth_y = int(yp + (avg_y - yp) * SMOOTHING)

                # AUTHENTIC COLOR TOUCH: gently drift the glow's hue over time so long
                # strokes shimmer subtly instead of looking like one flat plastic color
                hue_shift = (datetime.now().microsecond % 1000) / 1000 * 0.03
                new_hue = (_glow_hue + hue_shift) % 1.0
                r, g, b = colorsys.hsv_to_rgb(new_hue, _glow_sat, _glow_val)
                dynamic_glow = (int(b * 255), int(g * 255), int(r * 255))  # back to BGR

                # Draw a subtle indicator circle on the live camera feed
                cv2.circle(frame, (smooth_x, smooth_y), 5, dynamic_glow, cv2.FILLED)
                
                # 1. Create a temporary layer just for this frame's stroke to handle the blur
                temp_stroke = np.zeros_like(canvas)
                
                # 2. Velocity-based thickness — faster movement = thinner line, like real ink.
                speed = math.hypot(smooth_x - xp, smooth_y - yp)
                outer_thick = int(np.clip(14 - speed * 0.7, 6, 14))
                core_thick = int(np.clip(4 - speed * 0.25, 1, 4))
                filament_thick = 1

                # 3. Soft glow backdrop using the SMOOTHED coordinates and drifting color
                cv2.line(temp_stroke, (xp, yp), (smooth_x, smooth_y), dynamic_glow,
                         thickness=outer_thick, lineType=cv2.LINE_AA)
                temp_stroke = cv2.GaussianBlur(temp_stroke, (15, 15), 0)
                
                # 4. Sharp neon core and razor-thin white filament using SMOOTHED coordinates
                cv2.line(temp_stroke, (xp, yp), (smooth_x, smooth_y), dynamic_glow,
                         thickness=core_thick, lineType=cv2.LINE_AA)
                cv2.line(temp_stroke, (xp, yp), (smooth_x, smooth_y), CORE_COLOR,
                         thickness=filament_thick, lineType=cv2.LINE_AA)
                
                # 5. Seamlessly blend this frame's glowing stroke into the permanent canvas
                canvas = cv2.addWeighted(canvas, 1.0, temp_stroke, 1.0, 0)
                
                # Update tracking coordinates to the smoothed position
                xp, yp = smooth_x, smooth_y
                
            # Case 2: Both Index and Middle fingers are up -> HOVER / PAUSE MODE
            else:
                xp, yp = 0, 0
                point_buffer.clear()  # don't drag stale points into the next stroke
                # Draw a neutral indicator showing you are hovering
                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), cv2.FILLED)

    else:
        xp, yp = 0, 0
        point_buffer.clear()  # Reset if hand leaves the screen

    # 4. Merge the Canvas and the Camera Frame
    # Create a binary mask of the drawing on the canvas
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    
    # Black out the area of the drawing on the real camera frame, then add the canvas colors
    frame = cv2.bitwise_and(frame, img_inv)
    final_output = cv2.bitwise_or(frame, canvas)

    # 5. Display the UI Instructions on screen
    cv2.putText(final_output, "Draw: 1 Finger | Hover: 2 Fingers", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(final_output, "[C] Clear  [S] Save  [Q] Quit", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show the combined window
    cv2.imshow("AI Glossy Air Canvas", final_output)
    
    # 6. Keyboard Event Listeners
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'): # Quit
        break
    elif key == ord('c'): # Clear Canvas
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        print("Canvas Cleared!")
    elif key == ord('s'): # Save Drawing
        if not os.path.exists("drawings"):
            os.makedirs("drawings")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"drawings/air_canvas_{timestamp}.png"
        cv2.imwrite(filename, final_output)
        print(f"Saved artwork to {filename}!")

# Cleanup
landmarker.close()
cap.release()
cv2.destroyAllWindows()
