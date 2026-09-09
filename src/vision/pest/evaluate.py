from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision import transforms

from vision.pest.model import build_model, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tomato_pest_v0_1"
    / "best_model.pth"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "splits"
    / "test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "tomato_pest_v0_1"
    / "evaluation"
)

CLASSES = [
    "beet_armyworm",
    "fruit_borer",
    "green_peach_aphid",
    "melon_fruit_fly",
    "melon_thrips",
    "spider_mite",
    "tobacco_cutworm",
    "whitefly",
]


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        num_classes=len(CLASSES),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(
            (224, 224)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    targets = []
    predictions = []
    confidences = []
    paths = []

    for class_index, class_name in enumerate(CLASSES):

        class_dir = TEST_DIR / class_name

        image_paths = sorted(
            [
                p
                for p in class_dir.rglob("*")
                if (
                    p.is_file()
                    and p.suffix.lower()
                    in IMAGE_EXTENSIONS
                )
            ]
        )

        for image_path in image_paths:

            image = Image.open(
                image_path
            ).convert("RGB")

            tensor = (
                transform(image)
                .unsqueeze(0)
                .to(device)
            )

            with torch.no_grad():

                outputs = model(tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1,
                )

                confidence, prediction = (
                    probabilities.max(dim=1)
                )

            targets.append(class_index)
            predictions.append(
                prediction.item()
            )
            confidences.append(
                float(confidence.item())
            )
            paths.append(
                str(image_path)
            )

    targets = np.array(targets)
    predictions = np.array(predictions)
    confidences = np.array(confidences)

    print("\n===== PEST TEST =====")

    print(
        f"Images: {len(targets)}"
    )

    print(
        f"Accuracy: "
        f"{accuracy_score(targets, predictions):.4f}"
    )

    print(
        f"Macro Precision: "
        f"{precision_score(targets, predictions, average='macro', zero_division=0):.4f}"
    )

    print(
        f"Macro Recall: "
        f"{recall_score(targets, predictions, average='macro', zero_division=0):.4f}"
    )

    print(
        f"Macro F1: "
        f"{f1_score(targets, predictions, average='macro', zero_division=0):.4f}"
    )

    report = classification_report(
        targets,
        predictions,
        target_names=CLASSES,
        digits=4,
        zero_division=0,
    )

    print("\n===== PER-CLASS REPORT =====")
    print(report)

    cm = confusion_matrix(
        targets,
        predictions,
    )

    print("===== CONFUSION MATRIX =====")
    print(cm)

    correct = targets == predictions
    incorrect = ~correct

    print("\n===== CONFIDENCE =====")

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
        f"Correct:   {int(correct.sum())}"
    )

    print(
        f"Incorrect: {int(incorrect.sum())}"
    )

    (OUTPUT_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    np.savetxt(
        OUTPUT_DIR / "confusion_matrix.csv",
        cm,
        fmt="%d",
        delimiter=",",
    )

    with (
        OUTPUT_DIR / "predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "image_path",
            "actual_class",
            "predicted_class",
            "confidence",
            "correct",
        ])

        for i in range(len(targets)):

            writer.writerow([
                paths[i],
                CLASSES[targets[i]],
                CLASSES[predictions[i]],
                round(confidences[i], 6),
                bool(correct[i]),
            ])

    print(
        f"\nSaved evaluation to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()