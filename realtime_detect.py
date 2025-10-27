import cv2
import numpy as np
import pygame
import mediapipe as mp
import time
from ultralytics import YOLO

# For Windows console key detection
try:
    import msvcrt  
    WINDOWS = True
except ImportError:
    import sys, select, tty, termios
    WINDOWS = False

# Load YOLO model (optional but kept for completeness) 
model = YOLO(r"E:\academics\Drowsiness_dection_scratch\best.pt")

# Initialize alert sound 
pygame.mixer.init()
pygame.mixer.music.load(r"E:\academics\Drowsiness_dection_scratch\alert.wav")

# Initialize Mediapipe FaceMesh 
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

# Webcam feed 
cap = cv2.VideoCapture(0)

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def eye_aspect_ratio(landmarks, eye_indices):
    p1 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
    p2 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
    p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
    p4 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])
    p5 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
    p6 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4))

frame_count = 0
alert_on = False
prev_time = 0

print("▶️ Drowsiness detection started. Press 'q' in the terminal to stop.")

# If not Windows, set terminal to raw mode for non-blocking input
if not WINDOWS:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame from webcam.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        # FPS calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
                ear = (left_ear + right_ear) / 2.0

                if ear < 0.21:  # eyes closed
                    frame_count += 1
                else:
                    frame_count = 0
                    alert_on = False
                    pygame.mixer.music.stop()

                # Trigger alert if eyes closed for several frames
                if frame_count > 15:
                    # Draw red alert banner
                    cv2.rectangle(frame, (20, 20), (600, 100), (0, 0, 255), -1)
                    cv2.putText(frame, "DROWSY DETECTED!", (40, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                    if not alert_on:
                        pygame.mixer.music.play()
                        alert_on = True

        # Display FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Drowsiness Detection", frame)

        # small waitKey to update the window (does not rely on focus)
        cv2.waitKey(1)

        # Check for 'q' in console (non-blocking)
        if WINDOWS:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()  # returns unicode char
                if ch.lower() == 'q':
                    print("🛑 'q' detected in terminal. Exiting...")
                    break
        else:
            # POSIX fallback (Linux/Mac) — non-blocking read
            dr, dw, de = select.select([sys.stdin], [], [], 0)
            if dr:
                ch = sys.stdin.read(1)
                if ch.lower() == 'q':
                    print("🛑 'q' detected in terminal. Exiting...")
                    break

finally:
    # Restore terminal settings on POSIX
    if not WINDOWS:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
    print("✅ Drowsiness detection stopped.")
