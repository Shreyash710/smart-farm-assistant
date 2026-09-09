from pathlib import Path
from ultralytics import YOLO

MODEL = Path(
    "models/pest_detector_v0_2/yolo11n_ip102_v2/weights/best.pt"
)

IMAGE_DIR = Path(
    "data/pests/ip102_yolo_v2/images/test"
)

LABEL_DIR = Path(
    "data/pests/ip102_yolo_v2/labels/test"
)

model = YOLO(str(MODEL))

found = 0

for label in LABEL_DIR.glob("*.txt"):

    has_class_22 = False

    for line in label.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if not parts:
            continue

        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue

        if class_id == 22:
            has_class_22 = True
            break

    if not has_class_22:
        continue

    image = IMAGE_DIR / f"{label.stem}.jpg"

    if not image.exists():
        continue

    results = model.predict(
        source=str(image),
        conf=0.25,
        device=0,
        verbose=False,
    )

    detections = []

    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())

            if cls_id == 22:
                detections.append(conf)

    if detections:
        print()
        print("FOUND POSITIVE DETECTION")
        print("Image:", image)
        print("Confidence:", max(detections))
        print("All class-22 detections:", detections)
        found += 1

        if found >= 3:
            break

if found == 0:
    print("No class-22 detections found at conf=0.25")
