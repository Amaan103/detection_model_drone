import cv2
import csv
from ultralytics import YOLO
from datetime import datetime

# Load YOLOv8 model (use 'yolov8n.pt' for fastest)
model = YOLO("yolov8n.pt")
source = 0  # Replace 0 with video path ('drone_footage.mp4') if needed

# CSV log setup
csv_file = open("detections.csv", mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Timestamp", "Class", "Confidence", "X1", "Y1", "X2", "Y2"])

cap = cv2.VideoCapture(source)

while True:
    success, frame = cap.read()
    if not success:
        break

    results = model(frame)
    detections = results[0].boxes.data.cpu().numpy()

    for det in detections:
        x1, y1, x2, y2, conf, cls = det[:6]
        label = model.names[int(cls)]
        timestamp = datetime.now().strftime("%H:%M:%S")

        # Write detection to CSV
        csv_writer.writerow([timestamp, label, conf, int(x1), int(y1), int(x2), int(y2)])

        # Display on frame
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Drone Vision System", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()
