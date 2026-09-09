from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from sensors.simulator import SensorReading
from vision.crop_router import route_crop
from vision.field_scan_v3 import (
    build_result,
    get_device,
    image_quality,
    load_crop_disease_model,
    load_crop_nutrient_model,
    load_crop_pest_model,
    predict_classifier,
    predict_pests,
    gated_prediction,
    DISEASE_CONFIDENT_THRESHOLD,
    NUTRIENT_CONFIDENT_THRESHOLD,
)


class FieldScanService:
    """
    Reusable application-level wrapper around the
    existing vision pipeline.

    This is intentionally kept independent from
    FastAPI/Flask so a CLI, REST API, desktop UI,
    or future mobile client can use the same service.
    """

    def __init__(
        self,
        crop: str = "tomato",
    ):
        self.crop = route_crop(crop)
        self.crop_key = crop.strip().lower()

        self.device = get_device()

        self.disease_model = None
        self.disease_classes = None
        self.disease_transform = None

        self.nutrient_model = None
        self.nutrient_classes = None
        self.nutrient_transform = None

        self.pest_model = None

        self._load_models()

    def _load_models(self):
        print(
            f"Loading models for crop: "
            f"{self.crop.name}"
        )

        (
            self.disease_model,
            self.disease_classes,
            self.disease_transform,
        ) = load_crop_disease_model(
            self.crop.disease_model,
            self.device,
        )

        (
            self.nutrient_model,
            self.nutrient_classes,
            self.nutrient_transform,
        ) = load_crop_nutrient_model(
            self.crop.nutrient_model,
            self.device,
        )

        self.pest_model = load_crop_pest_model(
            self.crop.pest_model
        )

    def scan(
        self,
        image_path: str | Path,
        sensor: SensorReading,
        pest_confidence: float = 0.70,
    ) -> dict:

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not image_path.is_file():
            raise ValueError(
                f"Not a file: {image_path}"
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
            self.disease_model,
            self.disease_classes,
            self.disease_transform,
            self.device,
        )

        disease = gated_prediction(
            disease,
            DISEASE_CONFIDENT_THRESHOLD,
        )

        nutrient = predict_classifier(
            image,
            self.nutrient_model,
            self.nutrient_classes,
            self.nutrient_transform,
            self.device,
        )

        nutrient = gated_prediction(
            nutrient,
            NUTRIENT_CONFIDENT_THRESHOLD,
        )

        pests = predict_pests(
            image_path,
            self.pest_model,
            self.device,
            pest_confidence,
        )

        result = build_result(
            image_path,
            quality,
            disease,
            nutrient,
            pests,
            sensor,
        )

        result["crop"] = self.crop_key
        result["sensor_source"] = "service"

        return result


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


def print_service_result(
    result: dict,
):
    print(
        f"\nCrop: "
        f"{result['crop']}"
    )

    vision = result["vision"]

    disease = vision["disease"]
    nutrient = vision["nutrient"]

    print(
        f"Disease: "
        f"{disease['class']} "
        f"({disease['confidence']:.2%}) "
        f"[{disease['status']}]"
    )

    print(
        f"Nutrient: "
        f"{nutrient['class']} "
        f"({nutrient['confidence']:.2%}) "
        f"[{nutrient['status']}]"
    )

    print(
        f"Pest detections: "
        f"{len(vision['pests'])}"
    )

    for pest in vision["pests"]:
        print(
            f"  - {pest['class']} "
            f"({pest['confidence']:.2%})"
        )

    risk = result["overall_risk"]

    print(
        f"Overall: "
        f"{risk['level']} "
        f"({risk['score']}/100)"
    )


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        type=str,
    )

    parser.add_argument(
        "--crop",
        default="tomato",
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

    args = parser.parse_args()

    sensor = make_sensor(
        args.soil_moisture,
        args.temperature,
        args.humidity,
        args.soil_temperature,
        args.ph,
        args.ec,
    )

    service = FieldScanService(
        args.crop
    )

    result = service.scan(
        args.image,
        sensor,
    )

    print_service_result(
        result
    )