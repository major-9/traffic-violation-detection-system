from ultralytics import YOLO

# Load YOLO model (nano version - lightweight)
model = YOLO("yolov8n.pt")

# Vehicle classes we care about
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

def detect_vehicles(frame):
    """
    Detect vehicles using YOLO.
    Returns list of dictionaries:
    [
        {
            "box": (x1, y1, x2, y2),
            "type": "car"
        }
    ]
    """
    results = model(frame)[0]
    detections = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            vehicle_type = VEHICLE_CLASSES[cls_id]

            detections.append({
                "box": (x1, y1, x2, y2),
                "type": vehicle_type
            })

    return detections