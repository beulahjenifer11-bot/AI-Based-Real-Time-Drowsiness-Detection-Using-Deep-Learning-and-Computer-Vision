from ultralytics import YOLO
import cv2
from playsound import playsound
import threading

# Load trained YOLO model
model = YOLO("best.pt")  # change filename if needed

# Function to play alert sound
def play_alarm():
    playsound("alert.mp3")  # add a short mp3 file in your project folder

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("Running Drowsiness Detection... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Draw results on frame
    annotated_frame = results[0].plot()

    # Analyze detections
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]

        if label.lower() == "drowsy" and conf > 0.7:
            print("⚠️  Drowsiness Detected!")
            threading.Thread(target=play_alarm, daemon=True).start()

    # Display
    cv2.imshow("Drowsiness Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
