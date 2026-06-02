import cv2
from ultralytics import YOLO
from deepface import DeepFace
import threading
import os
import csv
from datetime import datetime

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

last_matches = []
is_processing = False
already_logged = set()  # prevents logging same person multiple times

# Create CSV file with headers if it doesn't exist
CSV_FILE = "detections.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Status', 'Date', 'Time'])

def log_detection(name):
    """Log a detected person to CSV, only once per session"""
    if name in already_logged:
        return
    already_logged.add(name)
    now = datetime.now()
    with open(CSV_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, 'Found!', now.strftime('%Y-%m-%d'), now.strftime('%H:%M:%S')])
    print(f"✅ Logged: {name} detected at {now.strftime('%H:%M:%S')}")

def run_face_recognition(frame):
    global last_matches, is_processing
    try:
        result = DeepFace.find(
            img_path=frame,
            db_path="faces/",
            model_name="GhostFaceNet",
            enforce_detection=False,
            silent=True
        )

        matches = []
        for df in result:
            if len(df) > 0:
                row = df.iloc[0]
                identity_path = row['identity']
                name = os.path.basename(os.path.dirname(identity_path))
                box = (int(row['source_x']), int(row['source_y']),
                       int(row['source_w']), int(row['source_h']))
                matches.append((box, name))
                log_detection(name)  # 👈 log to CSV when found

        last_matches = matches
    except Exception:
        last_matches = []
    finally:
        is_processing = False

frame_count = 0

COLORS = [
    (0, 0, 255),
    (255, 128, 0),
    (0, 255, 255),
    (255, 0, 255),
    (0, 255, 0),
]
name_color_map = {}

def get_color(name):
    if name not in name_color_map:
        name_color_map[name] = COLORS[len(name_color_map) % len(COLORS)]
    return name_color_map[name]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, classes=[0], verbose=False)
    count = len(results[0].boxes)
    annotated = results[0].plot()

    cv2.putText(annotated, f'People: {count}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    if frame_count % 20 == 0 and not is_processing:
        is_processing = True
        thread = threading.Thread(
            target=run_face_recognition,
            args=(frame.copy(),),
            daemon=True
        )
        thread.start()

    for (x, y, w, h), name in last_matches:
        color = get_color(name)
        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
        cv2.rectangle(annotated, (x, y - 35), (x + w, y), color, -1)
        cv2.putText(annotated, name, (x + 5, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    frame_count += 1
    cv2.imshow('Crowd Detector', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()