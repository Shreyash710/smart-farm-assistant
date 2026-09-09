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

from vision.model import build_model, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tomato_v0_2"
    / "best_model.pth"
)

FIELD_TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "tomato"
    / "external_test"
    / "tomatovillage"
    / "Variant-a(Multiclass Classification)"
    / "test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "tomato_v0_2"
    / "evaluation"
)

CLASS_MAPPING = {
    "Early_blight": "Tomato___Early_blight",
    "Late_blight": "Tomato___Late_blight",
    "Healthy": "Tomato___healthy",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def main():
    device = get_device()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 224)

    model = build_model(
        num_classes=len(classes),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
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

    for external_class, model_class in CLASS_MAPPING.items():

        class_dir = FIELD_TEST_DIR / external_class

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}"
            )

        expected_index = classes.index(
            model_class
        )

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

            targets.append(expected_index)
            predictions.append(prediction.item())
            confidences.append(float(confidence.item()))
            paths.append(str(image_path))

    targets = np.array(targets)
    predictions = np.array(predictions)
    confidences = np.array(confidences)

    mapped_class_names = [
        classes.index(CLASS_MAPPING[name])
        for name in CLASS_MAPPING
    ]

    print("\n===== TOMATO v0.2 FIELD TEST =====")

    accuracy = accuracy_score(
        targets,
        predictions,
    )

    precision = precision_score(
        targets,
        predictions,
        labels=mapped_class_names,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        targets,
        predictions,
        labels=mapped_class_names,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=mapped_class_names,
        average="macro",
        zero_division=0,
    )

    print(f"Images:            {len(targets)}")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Macro Precision:    {precision:.4f}")
    print(f"Macro Recall:       {recall:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")

    report = classification_report(
        targets,
        predictions,
        labels=mapped_class_names,
        target_names=[
            "Early Blight",
            "Late Blight",
            "Healthy",
        ],
        digits=4,
        zero_division=0,
    )

    print("\n===== PER-CLASS REPORT =====")
    print(report)

    cm = confusion_matrix(
        targets,
        predictions,
        labels=mapped_class_names,
    )

    print("===== CONFUSION MATRIX =====")
    print(
        "Rows = Actual | Columns = Predicted"
    )

    print(
        "Classes:",
        ["Early Blight", "Late Blight", "Healthy"],
    )

    print(cm)

    correct = targets == predictions
    incorrect = ~correct

    print("\n===== CONFIDENCE =====")
    print(
        f"Mean correct confidence:   "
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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (OUTPUT_DIR / "field_classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    np.savetxt(
        OUTPUT_DIR / "field_confusion_matrix.csv",
        cm,
        fmt="%d",
        delimiter=",",
    )

    with (
        OUTPUT_DIR
        / "field_test_predictions.csv"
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
                classes[targets[i]],
                classes[predictions[i]],
                round(confidences[i], 6),
                bool(correct[i]),
            ])

    print(
        f"\nSaved evaluation to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()