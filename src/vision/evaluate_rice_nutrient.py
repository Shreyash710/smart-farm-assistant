from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from vision.train_rice_nutrient import (
    CLASSES,
    IMAGE_SIZE,
    build_model,
)
from vision.nutrient_model import get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "rice_nutrient_v0_1"
    / "best_model.pth"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "nutrient_split"
    / "test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "rice_nutrient_v0_1"
    / "evaluation"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ])

    dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        num_classes=len(CLASSES)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    targets = []
    predictions = []
    confidences = []
    paths = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device
            )

            outputs = model(
                images
            )

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            confidence, prediction = (
                probabilities.max(
                    dim=1
                )
            )

            targets.extend(
                labels.tolist()
            )

            predictions.extend(
                prediction.cpu().tolist()
            )

            confidences.extend(
                confidence.cpu().tolist()
            )

    targets = np.array(
        targets
    )

    predictions = np.array(
        predictions
    )

    confidences = np.array(
        confidences
    )

    accuracy = accuracy_score(
        targets,
        predictions,
    )

    macro_precision = precision_score(
        targets,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        targets,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0,
    )

    print()
    print(
        "===== RICE NUTRIENT TEST ====="
    )

    print(
        f"Images: {len(targets)}"
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Macro Precision: {macro_precision:.4f}"
    )

    print(
        f"Macro Recall: {macro_recall:.4f}"
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    report = classification_report(
        targets,
        predictions,
        labels=list(
            range(len(CLASSES))
        ),
        target_names=CLASSES,
        digits=4,
        zero_division=0,
    )

    print()
    print(
        "===== PER-CLASS REPORT ====="
    )

    print(report)

    cm = confusion_matrix(
        targets,
        predictions,
        labels=list(
            range(len(CLASSES))
        ),
    )

    print(
        "===== CONFUSION MATRIX ====="
    )

    print(cm)

    correct = (
        targets == predictions
    )

    incorrect = ~correct

    print()
    print(
        "===== CONFIDENCE ====="
    )

    if correct.any():

        print(
            f"Mean correct confidence: "
            f"{confidences[correct].mean():.4f}"
        )

    if incorrect.any():

        print(
            f"Mean incorrect confidence: "
            f"{confidences[incorrect].mean():.4f}"
        )

    else:

        print(
            "Mean incorrect confidence: N/A"
        )

    print(
        f"Correct: {int(correct.sum())}"
    )

    print(
        f"Incorrect: {int(incorrect.sum())}"
    )

    (
        OUTPUT_DIR
        / "classification_report.txt"
    ).write_text(
        report,
        encoding="utf-8",
    )

    np.savetxt(
        OUTPUT_DIR
        / "confusion_matrix.csv",
        cm,
        fmt="%d",
        delimiter=",",
    )

    with (
        OUTPUT_DIR
        / "predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow([
            "image_path",
            "actual_class",
            "predicted_class",
            "confidence",
            "correct",
        ])

        for index in range(
            len(targets)
        ):

            writer.writerow([
                dataset.samples[index][0],
                CLASSES[
                    targets[index]
                ],
                CLASSES[
                    predictions[index]
                ],
                round(
                    float(
                        confidences[index]
                    ),
                    6,
                ),
                bool(
                    correct[index]
                ),
            ])

    print()
    print(
        f"Saved evaluation to: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()