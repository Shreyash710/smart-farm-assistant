from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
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
from torchvision import datasets

from vision.dataset import get_transforms
from vision.model import build_model, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DIR = PROJECT_ROOT / "data" / "tomato" / "splits" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "tomato_v0_1" / "best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "models" / "tomato_v0_1" / "evaluation"

BATCH_SIZE = 32


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print(f"Using device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DIR}"
        )

    _, eval_transform = get_transforms()

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=eval_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    classes = checkpoint["classes"]

    model = build_model(
        num_classes=len(classes),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    all_targets = []
    all_predictions = []
    all_confidences = []
    all_paths = []

    with torch.no_grad():
        start_index = 0

        for images, targets in test_loader:
            images = images.to(
                device,
                non_blocking=True,
            )

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            confidences, predictions = probabilities.max(
                dim=1
            )

            batch_size = images.size(0)

            batch_paths = [
                test_dataset.samples[i][0]
                for i in range(
                    start_index,
                    start_index + batch_size,
                )
            ]

            start_index += batch_size

            all_targets.extend(
                targets.numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_confidences.extend(
                confidences.cpu().numpy().tolist()
            )

            all_paths.extend(batch_paths)

    targets = np.array(all_targets)
    predictions = np.array(all_predictions)
    confidences = np.array(all_confidences)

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

    print("\n===== OVERALL TEST METRICS =====")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro Precision:  {macro_precision:.4f}")
    print(f"Macro Recall:     {macro_recall:.4f}")
    print(f"Macro F1:         {macro_f1:.4f}")

    # ---------------------------------------------------------
    # Classification report
    # ---------------------------------------------------------

    report = classification_report(
        targets,
        predictions,
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    report_path = OUTPUT_DIR / "classification_report.txt"

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print("\n===== PER-CLASS REPORT =====")
    print(report)

    # ---------------------------------------------------------
    # Confusion matrix
    # ---------------------------------------------------------

    cm = confusion_matrix(
        targets,
        predictions,
    )

    cm_csv = OUTPUT_DIR / "confusion_matrix.csv"

    with cm_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(
            ["Actual / Predicted"] + classes
        )

        for class_name, row in zip(classes, cm):
            writer.writerow(
                [class_name] + row.tolist()
            )

    # Plot confusion matrix.
    figure_size = max(
        10,
        len(classes) * 1.2,
    )

    plt.figure(
        figsize=(figure_size, figure_size)
    )

    plt.imshow(cm)

    plt.title(
        "Tomato Vision v0.1 - Confusion Matrix"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.xticks(
        range(len(classes)),
        classes,
        rotation=90,
    )

    plt.yticks(
        range(len(classes)),
        classes,
    )

    threshold = cm.max() / 2

    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            plt.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
            )

    plt.tight_layout()

    confusion_path = OUTPUT_DIR / "confusion_matrix.png"

    plt.savefig(
        confusion_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ---------------------------------------------------------
    # Misclassified images
    # ---------------------------------------------------------

    misclassified_path = (
        OUTPUT_DIR / "misclassified_images.csv"
    )

    with misclassified_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(
            [
                "image_path",
                "actual_class",
                "predicted_class",
                "confidence",
            ]
        )

        for index in range(len(targets)):
            if targets[index] != predictions[index]:
                writer.writerow(
                    [
                        all_paths[index],
                        classes[targets[index]],
                        classes[predictions[index]],
                        round(
                            float(confidences[index]),
                            6,
                        ),
                    ]
                )

    # ---------------------------------------------------------
    # Confidence analysis
    # ---------------------------------------------------------

    correct_mask = targets == predictions
    incorrect_mask = ~correct_mask

    mean_correct_confidence = float(
        confidences[correct_mask].mean()
    ) if correct_mask.any() else 0.0

    mean_incorrect_confidence = float(
        confidences[incorrect_mask].mean()
    ) if incorrect_mask.any() else 0.0

    print("\n===== CONFIDENCE ANALYSIS =====")
    print(
        f"Mean confidence on correct predictions: "
        f"{mean_correct_confidence:.4f}"
    )

    print(
        f"Mean confidence on incorrect predictions: "
        f"{mean_incorrect_confidence:.4f}"
    )

    confidence_path = (
        OUTPUT_DIR / "confidence_analysis.txt"
    )

    confidence_path.write_text(
        "\n".join(
            [
                f"Mean confidence on correct predictions: "
                f"{mean_correct_confidence:.6f}",
                f"Mean confidence on incorrect predictions: "
                f"{mean_incorrect_confidence:.6f}",
                f"Total test images: {len(targets)}",
                f"Correct predictions: {int(correct_mask.sum())}",
                f"Incorrect predictions: {int(incorrect_mask.sum())}",
            ]
        ),
        encoding="utf-8",
    )

    print("\nEvaluation files saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()