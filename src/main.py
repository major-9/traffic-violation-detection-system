import cv2
import os
import time
import math
from datetime import datetime
import tkinter as tk
from tkinter import filedialog
from threading import Thread
from yolo_detector import detect_vehicles

# ================== DEFAULT PATHS ==================
VIDEO_PATH = r"E:\TrafficSystem\data\traffic2.mp4"
OUTPUT_DIR = r"E:\TrafficSystem\output\violations"
LOG_DIR = r"E:\TrafficSystem\output\logs"
LOG_FILE = os.path.join(LOG_DIR, "violations.csv")

current_video_path = VIDEO_PATH

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ================== CONFIG ==================
STOP_LINE_Y = 520
RED_DURATION = 8
GREEN_DURATION = 8
DISTANCE_THRESHOLD = 50

running = False
violation_count = 0
tracked_vehicles = {}
next_vehicle_id = 0


def get_center(x1, y1, x2, y2):
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def run_detection():
    global running, violation_count, next_vehicle_id, tracked_vehicles

    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        print("Error opening video.")
        return

    signal_state = "RED"
    last_signal_switch = time.time()

    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w") as f:
            f.write("id,timestamp,vehicle_type,violation_type,image_file\n")

    tracked_vehicles.clear()
    violation_count = 0
    next_vehicle_id = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))

        # ---------------- SIGNAL LOGIC ----------------
        now = time.time()
        elapsed = now - last_signal_switch

        if signal_state == "RED":
            total_time = RED_DURATION
            if elapsed > RED_DURATION:
                signal_state = "GREEN"
                last_signal_switch = now
                elapsed = 0
        else:
            total_time = GREEN_DURATION
            if elapsed > GREEN_DURATION:
                signal_state = "RED"
                last_signal_switch = now
                elapsed = 0

        remaining_time = max(0, total_time - elapsed)

        # ---------------- STOP LINE ----------------
        cv2.line(frame, (0, STOP_LINE_Y), (1280, STOP_LINE_Y), (0, 0, 255), 2)

        # ---------------- TRAFFIC LIGHT (LEFT SIDE) ----------------
        light_x = 100
        light_y = 100
        radius = 30

        color = (0, 0, 255) if signal_state == "RED" else (0, 255, 0)
        cv2.circle(frame, (light_x, light_y), radius, color, -1)

        percentage = remaining_time / total_time
        end_angle = int(360 * percentage)

        cv2.ellipse(frame,
                    (light_x, light_y),
                    (radius + 8, radius + 8),
                    -90,
                    0,
                    end_angle,
                    (255, 255, 255),
                    4)

        cv2.putText(frame, f"{int(remaining_time)}",
                    (light_x - 12, light_y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2)

        # ---------------- YOLO DETECTION ----------------
        detections = detect_vehicles(frame)
        current_centers = []

        for obj in detections:
            x1, y1, x2, y2 = obj["box"]
            vehicle_type = obj["type"]
            center = get_center(x1, y1, x2, y2)
            current_centers.append((center, vehicle_type, x1, y1, x2, y2))

        for center, vehicle_type, x1, y1, x2, y2 in current_centers:

            matched_id = None

            for vid, data in tracked_vehicles.items():
                old_center = data["center"]
                distance = math.hypot(center[0] - old_center[0],
                                      center[1] - old_center[1])

                if distance < DISTANCE_THRESHOLD:
                    matched_id = vid
                    break

            if matched_id is None:
                matched_id = next_vehicle_id
                tracked_vehicles[matched_id] = {
                    "center": center,
                    "counted": False
                }
                next_vehicle_id += 1
            else:
                tracked_vehicles[matched_id]["center"] = center

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{vehicle_type} ID:{matched_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2)

            # ---------------- VIOLATION CHECK ----------------
            if y2 > STOP_LINE_Y and signal_state == "RED":
                if not tracked_vehicles[matched_id]["counted"]:

                    violation_count += 1
                    tracked_vehicles[matched_id]["counted"] = True

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    img_name = f"violation_{violation_count}_{timestamp}.jpg"
                    img_path = os.path.join(OUTPUT_DIR, img_name)

                    cv2.imwrite(img_path, frame)

                    with open(LOG_FILE, "a") as f:
                        f.write(f"{violation_count},{timestamp},{vehicle_type},Red Light Violation,{img_name}\n")

                    violation_list.insert(
                        0,
                        f"{violation_count} | {vehicle_type} | Red Light Violation"
                    )

        cv2.putText(frame, f"Violations: {violation_count}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

        cv2.imshow("Smart Traffic Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def start_detection():
    global running
    if not running:
        running = True
        Thread(target=run_detection).start()


def stop_detection():
    global running
    running = False


def close_app():
    global running
    running = False
    cv2.destroyAllWindows()
    root.destroy()


def select_video():
    global current_video_path
    file_path = filedialog.askopenfilename(
        title="Select Traffic Video",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )
    if file_path:
        current_video_path = file_path
        video_label.config(text=f"Selected: {os.path.basename(file_path)}")


# ================== GUI ==================
root = tk.Tk()
root.title("Smart Traffic Violation Detection System")
root.geometry("500x500")

tk.Label(root, text="Smart Traffic Monitoring System",
         font=("Arial", 14)).pack(pady=10)

tk.Button(root, text="Select Video",
          command=select_video, width=30).pack(pady=5)

video_label = tk.Label(root, text="Selected: traffic2.mp4")
video_label.pack(pady=5)

tk.Button(root, text="Start Detection",
          command=start_detection, width=30).pack(pady=5)

tk.Button(root, text="Stop Detection",
          command=stop_detection, width=30).pack(pady=5)

tk.Button(root, text="Close Application",
          command=close_app, width=30).pack(pady=5)

tk.Label(root, text="Live Violations:",
         font=("Arial", 12)).pack(pady=5)

violation_list = tk.Listbox(root, width=60, height=12)
violation_list.pack(pady=5)

root.mainloop()