from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from vision.model import build_model, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tomato_v0_1"
    / "best_model.pth"
)

EXTERNAL_TEST_DIR = (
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
    / "tomato_v0_1"
    / "evaluation"
)


# Only these classes have an exact semantic match
# between our trained model and Tomato-Village.
CLASS_MAPPING = {
    "Early_blight": "Tomato___Early_blight",
    "Late_blight": "Tomato___Late_blight",
    "Healthy": "Tomato___healthy",
}


def load_model():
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

    return model, classes, image_size, device


def get_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not EXTERNAL_TEST_DIR.exists():
        raise FileNotFoundError(
            f"External dataset not found: "
            f"{EXTERNAL_TEST_DIR}"
        )

    model, classes, image_size, device = (
        load_model()
    )

    transform = get_transform(image_size)

    class_to_index = {
        name: index
        for index, name in enumerate(classes)
    }

    results = []

    total = 0
    correct = 0

    print(f"Using device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print("\nEvaluating matching external classes...\n")

    for external_class, model_class in CLASS_MAPPING.items():

        class_dir = (
            EXTERNAL_TEST_DIR
            / external_class
        )

        if not class_dir.exists():
            print(
                f"WARNING: missing {external_class}"
            )
            continue

        expected_index = class_to_index[
            model_class
        ]

        images = [
            p
            for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]

        class_correct = 0

        for image_path in images:

            try:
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

                predicted_index = (
                    prediction.item()
                )

                predicted_class = classes[
                    predicted_index
                ]

                confidence_value = float(
                    confidence.item()
                )

                is_correct = (
                    predicted_index
                    == expected_index
                )

                if is_correct:
                    correct += 1
                    class_correct += 1

                total += 1

                results.append(
                    [
                        str(image_path),
                        external_class,
                        model_class,
                        predicted_class,
                        round(
                            confidence_value,
                            6,
                        ),
                        is_correct,
                    ]
                )

            except Exception as exc:
                print(
                    f"Could not process "
                    f"{image_path}: {exc}"
                )

        class_accuracy = (
            class_correct / len(images)
            if images
            else 0.0
        )

        print(
            f"{external_class}: "
            f"{class_correct}/{len(images)} "
            f"= {class_accuracy:.2%}"
        )

    overall_accuracy = (
        correct / total
        if total
        else 0.0
    )

    print("\n==============================")
    print("EXTERNAL VALIDATION RESULT")
    print("==============================")
    print(f"Images evaluated: {total}")
    print(f"Correct:          {correct}")
    print(f"Incorrect:        {total - correct}")
    print(f"Accuracy:         {overall_accuracy:.2%}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "tomatovillage_external_results.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "image_path",
            "external_actual_class",
            "mapped_model_class",
            "predicted_class",
            "confidence",
            "correct",
        ])

        writer.writerows(results)

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()