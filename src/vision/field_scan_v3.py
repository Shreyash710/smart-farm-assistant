from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from vision.crop_registry import get_crop
from vision.field_scan_v2 import (
    DISEASE_CONFIDENT_THRESHOLD,
    NUTRIENT_CONFIDENT_THRESHOLD,
    build_result,
    gated_prediction,
    get_device,
    image_quality,
    load_disease_model,
    load_nutrient_model,
    load_pest_model,
    predict_classifier,
    predict_pests,
    print_report,
)


def load_crop_disease_model(
    checkpoint_path: Path,
    device: torch.device,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Disease model not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    from vision.model import build_model

    classes = checkpoint["classes"]

    image_size = checkpoint.get(
        "image_size",
        224,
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

    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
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

    return model, classes, transform


def load_crop_nutrient_model(
    checkpoint_path: Path,
    device: torch.device,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Nutrient model not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    from vision.nutrient_model import (
        build_nutrient_model,
    )

    classes = [
        "Healthy",
        "Nitrogen Deficiency",
        "Magnesium Deficiency",
        "Potassium Deficiency",
    ]

    model = build_nutrient_model(
        num_classes=len(classes),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(
            (224, 224)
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

    return model, classes, transform


def load_crop_pest_model(
    checkpoint_path: Path,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Pest model not found:\n{checkpoint_path}"
        )

    from ultralytics import YOLO

    return YOLO(
        str(checkpoint_path)
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Crop-aware unified field scanner."
        )
    )

    parser.add_argument(
        "image",
        type=str,
        help="Plant image.",
    )

    parser.add_argument(
        "--crop",
        type=str,
        default="tomato",
        help="Crop name.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Simulator seed.",
    )

    parser.add_argument(
        "--soil-moisture",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--humidity",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--soil-temperature",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--ph",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--ec",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--pest-conf",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    image_path = Path(
        args.image
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    crop = get_crop(
        args.crop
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

    print()
    print(
        f"Selected crop: {crop.name}"
    )

    # ------------------------------------------------------
    # Image
    # ------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    quality = image_quality(
        image
    )

    # ------------------------------------------------------
    # Load models using registry
    # ------------------------------------------------------

    print(
        "Loading disease model..."
    )

    (
        disease_model,
        disease_classes,
        disease_transform,
    ) = load_crop_disease_model(
        crop.disease_model,
        device,
    )

    print(
        "Loading nutrient model..."
    )

    (
        nutrient_model,
        nutrient_classes,
        nutrient_transform,
    ) = load_crop_nutrient_model(
        crop.nutrient_model,
        device,
    )

    print(
        "Loading pest detector..."
    )

    pest_model = load_crop_pest_model(
        crop.pest_model
    )

    # ------------------------------------------------------
    # Disease
    # ------------------------------------------------------

    disease = predict_classifier(
        image,
        disease_model,
        disease_classes,
        disease_transform,
        device,
    )

    disease = gated_prediction(
        disease,
        DISEASE_CONFIDENT_THRESHOLD,
    )

    # ------------------------------------------------------
    # Nutrient
    # ------------------------------------------------------

    nutrient = predict_classifier(
        image,
        nutrient_model,
        nutrient_classes,
        nutrient_transform,
        device,
    )

    nutrient = gated_prediction(
        nutrient,
        NUTRIENT_CONFIDENT_THRESHOLD,
    )

    # ------------------------------------------------------
    # Pest
    # ------------------------------------------------------

    pests = predict_pests(
        image_path,
        pest_model,
        device,
        args.pest_conf,
    )

    # ------------------------------------------------------
    # Sensors
    # ------------------------------------------------------

    from sensors.simulator import (
        SensorReading,
        generate_reading,
    )

    values = [
        args.soil_moisture,
        args.temperature,
        args.humidity,
        args.soil_temperature,
        args.ph,
        args.ec,
    ]

    if all(
        value is None
        for value in values
    ):

        print(
            "Using simulated sensor reading..."
        )

        sensor = generate_reading(
            seed=args.seed
        )

        sensor_source = "simulator"

    else:

        if not all(
            value is not None
            for value in values
        ):
            raise ValueError(
                "Provide all six sensor values "
                "or none."
            )

        print(
            "Using manually supplied sensors..."
        )

        sensor = SensorReading(
            soil_moisture_pct=args.soil_moisture,
            air_temperature_c=args.temperature,
            relative_humidity_pct=args.humidity,
            soil_temperature_c=args.soil_temperature,
            soil_ph=args.ph,
            soil_ec_ms_cm=args.ec,
        )

        sensor_source = "manual"

    # ------------------------------------------------------
    # Build unified result
    # ------------------------------------------------------

    result = build_result(
        image_path,
        quality,
        disease,
        nutrient,
        pests,
        sensor,
    )

    result["crop"] = args.crop.lower()
    result["sensor_source"] = sensor_source

    print_report(
        result
    )

    # ------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "field_scan_v0_3"
        / "scans"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{image_path.stem}_field_scan.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    print()
    print(
        f"JSON saved to: {output_path}"
    )


if __name__ == "__main__":
    main()