from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_yolo"
    / "data.yaml"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "pest_detector_v0_1"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("========================================")
    print("IP102 PEST DETECTOR v0.1")
    print("========================================")
    print(
        f"Dataset: {DATA_YAML}"
    )

    # Lightweight model appropriate for the
    # RTX 3050 4 GB GPU and eventual edge use.
    model = YOLO(
        "yolo11n.pt"
    )

    results = model.train(
        data=str(DATA_YAML),
        epochs=30,
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        patience=7,
        pretrained=True,

        project=str(OUTPUT_DIR),
        name="yolo11n_ip102",

        exist_ok=True,

        # Reproducibility
        seed=42,

        # Dataset augmentation
        degrees=10.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,

        verbose=True,
    )

    print()
    print("========================================")
    print("TRAINING COMPLETE")
    print("========================================")

    print(
        "Best checkpoint:"
    )

    print(
        OUTPUT_DIR
        / "yolo11n_ip102"
        / "weights"
        / "best.pt"
    )

    return results


if __name__ == "__main__":
    main()