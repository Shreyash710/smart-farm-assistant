from __future__ import annotations

import argparse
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

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

DEFAULT_THRESHOLD = 0.80
DEFAULT_IMAGE_SIZE = 224


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    device = get_device()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    classes = checkpoint["classes"]
    image_size = checkpoint.get(
        "image_size",
        DEFAULT_IMAGE_SIZE,
    )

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


def predict_image(
    image_path: Path,
    model,
    classes,
    transform,
    device,
):
    try:
        image = Image.open(
            image_path
        ).convert("RGB")
    except Exception as exc:
        raise RuntimeError(
            f"Could not read image: {image_path}"
        ) from exc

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

    return (
        classes[prediction.item()],
        float(confidence.item()),
    )


def print_prediction(
    image_path: Path,
    predicted_class: str,
    confidence: float,
    threshold: float,
):
    status = (
        "CONFIDENT"
        if confidence >= threshold
        else "UNCERTAIN"
    )

    print(
        f"\nImage       : {image_path}"
    )
    print(
        f"Prediction  : {predicted_class}"
    )
    print(
        f"Confidence  : {confidence:.2%}"
    )
    print(
        f"Status      : {status}"
    )


def run_single_image(
    image_path: Path,
    threshold: float,
):
    model, classes, image_size, device = (
        load_model()
    )

    transform = get_transform(image_size)

    predicted_class, confidence = (
        predict_image(
            image_path,
            model,
            classes,
            transform,
            device,
        )
    )

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print_prediction(
        image_path,
        predicted_class,
        confidence,
        threshold,
    )


def run_folder(
    folder: Path,
    threshold: float,
):
    model, classes, image_size, device = (
        load_model()
    )

    transform = get_transform(image_size)

    image_paths = sorted(
        [
            path
            for path in folder.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )

    if not image_paths:
        print(
            f"No supported images found in: {folder}"
        )
        return

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(
        f"Found {len(image_paths)} image(s)."
    )

    rows = []

    for image_path in image_paths:
        predicted_class, confidence = (
            predict_image(
                image_path,
                model,
                classes,
                transform,
                device,
            )
        )

        status = (
            "CONFIDENT"
            if confidence >= threshold
            else "UNCERTAIN"
        )

        print(
            f"{image_path.name}: "
            f"{predicted_class} "
            f"({confidence:.2%}) "
            f"[{status}]"
        )

        rows.append(
            [
                str(image_path),
                predicted_class,
                round(confidence, 6),
                status,
            ]
        )

    output_path = (
        PROJECT_ROOT
        / "models"
        / "tomato_v0_1"
        / "evaluation"
        / "folder_inference_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(
            [
                "image_path",
                "prediction",
                "confidence",
                "status",
            ]
        )

        writer.writerows(rows)

    print(
        f"\nResults saved to: {output_path}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run Tomato Vision v0.1 "
            "on one image or a folder."
        )
    )

    parser.add_argument(
        "path",
        type=str,
        help="Image file or folder.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=(
            "Confidence threshold for "
            "CONFIDENT/UNCERTAIN."
        ),
    )

    args = parser.parse_args()

    path = Path(args.path)

    if path.is_file():
        if (
            path.suffix.lower()
            not in IMAGE_EXTENSIONS
        ):
            raise ValueError(
                f"Unsupported image type: {path.suffix}"
            )

        run_single_image(
            path,
            args.threshold,
        )

    elif path.is_dir():
        run_folder(
            path,
            args.threshold,
        )

    else:
        raise FileNotFoundError(
            f"Path does not exist: {path}"
        )


if __name__ == "__main__":
    main()