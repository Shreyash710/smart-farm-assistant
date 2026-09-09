from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_yolo_v2"
    / "data.yaml"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "pest_detector_v0_2"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("========================================")
    print("IP102 PEST DETECTOR v0.2")
    print("========================================")

    print(
        f"Dataset: {DATA_YAML}"
    )

    model = YOLO(
        "yolo11n.pt"
    )

    results = model.train(
        data=str(DATA_YAML),

        # Slightly longer than V1 because
        # V2 has more classes and more data.
        epochs=40,

        # Appropriate for RTX 3050 4 GB.
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        pin_memory=False,

        # Early stopping.
        patience=10,

        pretrained=True,

        project=str(OUTPUT_DIR),
        name="yolo11n_ip102_v2",

        exist_ok=True,

        seed=42,

        # Augmentation.
        degrees=10.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,

        verbose=True,
    )

    print()
    print("========================================")
    print("IP102 V0.2 TRAINING COMPLETE")
    print("========================================")

    print(
        "Best checkpoint:"
    )

    print(
        OUTPUT_DIR
        / "yolo11n_ip102_v2"
        / "weights"
        / "best.pt"
    )

    return results


if __name__ == "__main__":
    main()
