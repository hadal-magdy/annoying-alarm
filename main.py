import cv2
import time
import argparse
import numpy as np

from landmarks import PoseDetector
from jumping_jacks import RepsCounter
from face_matching import FaceMatching

# 1. Set up argparse
parser = argparse.ArgumentParser(description="Jumping Jacks Alarm System")
parser.add_argument('-v', '--video', type=str, default=None, help='Path to video file')
args = parser.parse_args()

# 2. Determine Video Source based on arguments
if args.video:
    cap = cv2.VideoCapture(args.video)
    print(f"Loading video: {args.video}")
else:
    cap = cv2.VideoCapture(0)
    print("Starting webcam...")

detector = PoseDetector('pose_landmarker.task')
counter = RepsCounter()

window_name = "Alarm System"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL) 
cv2.resizeWindow(window_name, 800, 600) 

if not cap.isOpened():
    print("Cannot open camera or video file.")
    exit()

# Variables to safely calculate timestamps for pre-recorded videos
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or not args.video:
    fps = 30 # Fallback for webcams
frame_count = 0

# Calculate delay once before the loop starts
delay = int(1000 / fps) if args.video else 1

# State flag to prevent running heavy Face Matching every frame
is_user_verified = False 

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of stream. Exiting ...")
        break
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Define annotated_frame at the top of the loop so it's always available
    annotated_frame = frame.copy()
    
    # 3. Calculate a strictly increasing timestamp
    timestamp_ms = int((frame_count / fps) * 1000)
    frame_count += 1

    # Phase 1: Verification (Only runs until a match is found)
    if not is_user_verified:
        cv2.putText(annotated_frame, "Verify Your Face", (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4, cv2.LINE_AA)
        
        # Pass the rgb frame array directly to DeepFace
        # Note: Ensure your face_matching.py class uses self.is_match as discussed!
        matcher = FaceMatching(rgb_frame, "faces/face.jpeg")
        
        if getattr(matcher, 'is_match', False):
            is_user_verified = True
            print("Access Granted! Starting Workout Phase...")
        else:
            cv2.putText(annotated_frame, "Wrong Person", (30, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4, cv2.LINE_AA)

    # Phase 2: Workout Phase (Only runs after face is verified)
    else:
        landmarks = detector.get_landmarks(rgb_frame, timestamp_ms)

        if landmarks:
            count = counter.modified_jumping_jacks_counts(landmarks)
            annotated_frame = detector.draw_on_frame(annotated_frame, landmarks)
            
            # Add visual counter
            cv2.putText(annotated_frame, f"Reps: {count}/5", (30, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4, cv2.LINE_AA)

            if count >= 5:
                print("Alarm stopped!")
                break
        else:
            # Fallback if no person is detected while verified
            cv2.putText(annotated_frame, "Step into frame!", (30, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 4, cv2.LINE_AA)
            
    # Display the frame outside the logic blocks so it never freezes
    cv2.imshow(window_name, annotated_frame)
    
    if cv2.waitKey(delay) == ord('q'):
        break

# Clean up resources securely
cap.release()
cv2.destroyAllWindows()