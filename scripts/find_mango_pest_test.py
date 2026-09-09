from pathlib import Path

label_dir = Path(
    "data/pests/ip102_yolo_v2/labels/test"
)

image_dir = Path(
    "data/pests/ip102_yolo_v2/images/test"
)

for label in label_dir.glob("*.txt"):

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

            image = image_dir / (
                label.stem + ".jpg"
            )

            print("Label:", label)
            print("Image:", image)
            print(
                "Image exists:",
                image.exists(),
            )

            raise SystemExit
