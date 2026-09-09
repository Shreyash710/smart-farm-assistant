from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "banana_pest"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "multi_crop_pest"
    / "banana"
)

MODEL_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

DATA_YAML = (
    DATASET_ROOT
    / "data.yaml"
)

BEST_MODEL_PATH = (
    MODEL_ROOT
    / "best.pt"
)

EVALUATION_PATH = (
    MODEL_ROOT
    / "evaluation.json"
)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_MODEL = "yolo11n.pt"

IMAGE_SIZE = 640

EPOCHS = 80

BATCH_SIZE = 8

PATIENCE = 15

WORKERS = 0

CONFIDENCE_THRESHOLD = 0.25


# =========================================================
# DATASET VALIDATION
# =========================================================

def validate_dataset() -> None:

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset directory not found:\n"
            f"{DATASET_ROOT}"
        )

    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"data.yaml not found:\n"
            f"{DATA_YAML}"
        )

    required_directories = [
        DATASET_ROOT
        / "train"
        / "images",

        DATASET_ROOT
        / "train"
        / "labels",

        DATASET_ROOT
        / "valid"
        / "images",

        DATASET_ROOT
        / "valid"
        / "labels",

        DATASET_ROOT
        / "test"
        / "images",

        DATASET_ROOT
        / "test"
        / "labels",
    ]

    for directory in required_directories:

        if not directory.exists():

            raise FileNotFoundError(
                f"Missing dataset directory:\n"
                f"{directory}"
            )

    print(
        "Dataset validation: OK"
    )


# =========================================================
# COUNT DATA
# =========================================================

def count_files() -> None:

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    print()
    print(
        "=" * 70
    )
    print(
        "DATASET COUNTS"
    )
    print(
        "=" * 70
    )

    for split in (
        "train",
        "valid",
        "test",
    ):

        image_dir = (
            DATASET_ROOT
            / split
            / "images"
        )

        label_dir = (
            DATASET_ROOT
            / split
            / "labels"
        )

        image_count = sum(
            1
            for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower()
            in image_extensions
        )

        label_count = sum(
            1
            for path in label_dir.iterdir()
            if path.is_file()
            and path.suffix.lower()
            == ".txt"
        )

        print(
            f"{split:6s} "
            f"images={image_count:4d} "
            f"labels={label_count:4d}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    validate_dataset()

    count_files()

    print()
    print(
        "=" * 70
    )
    print(
        "TRAINING BANANA PEST DETECTOR"
    )
    print(
        "=" * 70
    )

    print()
    print(
        f"Dataset: {DATA_YAML}"
    )

    print(
        f"Base model: {BASE_MODEL}"
    )

    print(
        f"Image size: {IMAGE_SIZE}"
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    # -----------------------------------------------------
    # Load YOLO11 nano
    # -----------------------------------------------------

    model = YOLO(
        BASE_MODEL
    )

    # -----------------------------------------------------
    # Train
    # -----------------------------------------------------

    results = model.train(
        data=str(
            DATA_YAML
        ),

        imgsz=IMAGE_SIZE,

        epochs=EPOCHS,

        batch=BATCH_SIZE,

        patience=PATIENCE,

        workers=WORKERS,

        device="cpu",

        project=str(
            PROJECT_ROOT
            / "runs"
            / "banana_pest"
        ),

        name="yolo11n_banana",

        exist_ok=True,

        pretrained=True,

        optimizer="AdamW",

        lr0=0.001,

        lrf=0.01,

        weight_decay=0.0005,

        warmup_epochs=3,

        cos_lr=True,

        hsv_h=0.015,

        hsv_s=0.5,

        hsv_v=0.3,

        degrees=10.0,

        translate=0.1,

        scale=0.5,

        fliplr=0.5,

        flipud=0.0,

        mosaic=1.0,

        mixup=0.0,

        close_mosaic=10,

        verbose=True,

    )

    # -----------------------------------------------------
    # Locate best checkpoint
    # -----------------------------------------------------

    run_dir = Path(
        results.save_dir
    )

    trained_best = (
        run_dir
        / "weights"
        / "best.pt"
    )

    if not trained_best.exists():

        raise FileNotFoundError(
            "Training completed but "
            "best.pt was not found:\n"
            f"{trained_best}"
        )

    # Copy to stable project location.
    import shutil

    shutil.copy2(
        trained_best,
        BEST_MODEL_PATH,
    )

    print()
    print(
        "Best model copied to:"
    )

    print(
        BEST_MODEL_PATH
    )

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "VALIDATION"
    )
    print(
        "=" * 70
    )

    validation_results = model.val(
        data=str(
            DATA_YAML
        ),

        split="val",

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device="cpu",

        workers=WORKERS,

        conf=CONFIDENCE_THRESHOLD,

        plots=True,

        verbose=True,
    )

    # -----------------------------------------------------
    # Test
    # -----------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "FINAL BANANA PEST TEST"
    )
    print(
        "=" * 70
    )

    test_results = model.val(
        data=str(
            DATA_YAML
        ),

        split="test",

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device="cpu",

        workers=WORKERS,

        conf=CONFIDENCE_THRESHOLD,

        plots=True,

        verbose=True,
    )

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    metrics = {
        "model":
            BASE_MODEL,

        "classes": [
            "Aphid",
            "Lacewing",
            "Leaf Caterpillar",
        ],

        "image_size":
            IMAGE_SIZE,

        "epochs":
            EPOCHS,

        "confidence_threshold":
            CONFIDENCE_THRESHOLD,

        "validation": {
            "mAP50": float(
                validation_results.box.map50
            ),

            "mAP50_95": float(
                validation_results.box.map
            ),

            "precision": float(
                validation_results.box.mp
            ),

            "recall": float(
                validation_results.box.mr
            ),
        },

        "test": {
            "mAP50": float(
                test_results.box.map50
            ),

            "mAP50_95": float(
                test_results.box.map
            ),

            "precision": float(
                test_results.box.mp
            ),

            "recall": float(
                test_results.box.mr
            ),
        },

        "best_model":
            str(BEST_MODEL_PATH),

        "run_directory":
            str(run_dir),
    }

    EVALUATION_PATH.write_text(
        json.dumps(
            metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print()

    print(
        "VALIDATION RESULTS"
    )

    print(
        f"mAP50: "
        f"{metrics['validation']['mAP50']:.4f}"
    )

    print(
        f"mAP50-95: "
        f"{metrics['validation']['mAP50_95']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['validation']['precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{metrics['validation']['recall']:.4f}"
    )

    print()

    print(
        "TEST RESULTS"
    )

    print(
        f"mAP50: "
        f"{metrics['test']['mAP50']:.4f}"
    )

    print(
        f"mAP50-95: "
        f"{metrics['test']['mAP50_95']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['test']['precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{metrics['test']['recall']:.4f}"
    )

    print()

    print(
        f"Evaluation saved → "
        f"{EVALUATION_PATH}"
    )


if __name__ == "__main__":
    main()