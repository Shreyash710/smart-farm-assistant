from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from sensors.simulator import SensorReading
from vision.field_scan_v2 import (
    build_result,
    get_device,
    image_quality,
    load_disease_model,
    load_nutrient_model,
    load_pest_model,
    predict_classifier,
    predict_pests,
    gated_prediction,
    DISEASE_CONFIDENT_THRESHOLD,
    NUTRIENT_CONFIDENT_THRESHOLD,
)


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def get_images(folder: Path) -> list[Path]:
    return sorted(
        [
            p
            for p in folder.rglob("*")
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


def make_sensor(
    soil_moisture: float,
    temperature: float,
    humidity: float,
    soil_temperature: float,
    ph: float,
    ec: float,
) -> SensorReading:

    return SensorReading(
        soil_moisture_pct=soil_moisture,
        air_temperature_c=temperature,
        relative_humidity_pct=humidity,
        soil_temperature_c=soil_temperature,
        soil_ph=ph,
        soil_ec_ms_cm=ec,
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Batch field testing for the "
            "Tomato vision pipeline."
        )
    )

    parser.add_argument(
        "folder",
        type=str,
        help="Folder containing test images.",
    )

    parser.add_argument(
        "--soil-moisture",
        type=float,
        default=40.0,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=27.0,
    )

    parser.add_argument(
        "--humidity",
        type=float,
        default=55.0,
    )

    parser.add_argument(
        "--soil-temperature",
        type=float,
        default=25.0,
    )

    parser.add_argument(
        "--ph",
        type=float,
        default=6.5,
    )

    parser.add_argument(
        "--ec",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--pest-conf",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    folder = Path(
        args.folder
    )

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    if not folder.is_dir():
        raise ValueError(
            f"Not a folder: {folder}"
        )

    images = get_images(
        folder
    )

    if not images:
        raise RuntimeError(
            f"No supported images found in: "
            f"{folder}"
        )

    print(
        f"Found {len(images)} image(s)."
    )

    device = get_device()

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":
        print(
            "GPU:",
            device,
        )

    print(
        "Loading disease model..."
    )

    (
        disease_model,
        disease_classes,
        disease_transform,
    ) = load_disease_model(
        device
    )

    print(
        "Loading nutrient model..."
    )

    (
        nutrient_model,
        nutrient_transform,
    ) = load_nutrient_model(
        device
    )

    print(
        "Loading pest detector..."
    )

    pest_model = load_pest_model()

    sensor = make_sensor(
        args.soil_moisture,
        args.temperature,
        args.humidity,
        args.soil_temperature,
        args.ph,
        args.ec,
    )

    results = []

    for index, image_path in enumerate(
        images,
        start=1,
    ):

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name}"
        )

        from PIL import Image

        image = Image.open(
            image_path
        ).convert("RGB")

        quality = image_quality(
            image
        )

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

        nutrient = predict_classifier(
            image,
            nutrient_model,
            [
                "Healthy",
                "Nitrogen Deficiency",
                "Magnesium Deficiency",
                "Potassium Deficiency",
            ],
            nutrient_transform,
            device,
        )

        nutrient = gated_prediction(
            nutrient,
            NUTRIENT_CONFIDENT_THRESHOLD,
        )

        pests = predict_pests(
            image_path,
            pest_model,
            device,
            args.pest_conf,
        )

        result = build_result(
            image_path,
            quality,
            disease,
            nutrient,
            pests,
            sensor,
        )

        results.append(
            result
        )

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "field_scan_v0_2"
        / "batch_tests"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "field_test_results.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow([
            "image",
            "disease",
            "disease_confidence",
            "disease_status",
            "nutrient",
            "nutrient_confidence",
            "nutrient_status",
            "pest_count",
            "pest_classes",
            "environmental_risk",
            "overall_score",
            "overall_level",
            "image_quality",
            "warnings",
            "recommendation",
        ])

        for result in results:

            vision = result[
                "vision"
            ]

            disease = vision[
                "disease"
            ]

            nutrient = vision[
                "nutrient"
            ]

            pests = vision[
                "pests"
            ]

            pest_classes = ";".join(
                pest["class"]
                for pest in pests
            )

            writer.writerow([
                result["image"],
                disease["class"],
                disease["confidence"],
                disease["status"],
                nutrient["class"],
                nutrient["confidence"],
                nutrient["status"],
                len(pests),
                pest_classes,
                result[
                    "evidence_summary"
                ]["environmental_risk"],
                result[
                    "overall_risk"
                ]["score"],
                result[
                    "overall_risk"
                ]["level"],
                (
                    "ACCEPTABLE"
                    if result[
                        "image_quality"
                    ]["acceptable"]
                    else "POOR"
                ),
                "; ".join(
                    result["warnings"]
                ),
                result[
                    "recommendation"
                ],
            ])

    print()
    print("=" * 70)
    print("BATCH FIELD TEST COMPLETE")
    print("=" * 70)

    print(
        f"Images tested: {len(results)}"
    )

    print(
        f"CSV saved to:\n{csv_path}"
    )


if __name__ == "__main__":
    main()