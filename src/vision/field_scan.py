from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from fusion.risk_engine import recommendation, score_risks
from sensors.simulator import SensorReading, generate_reading
from vision.model import build_model as build_disease_model
from vision.nutrient_model import build_nutrient_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------
# Model paths
# ---------------------------------------------------------

DISEASE_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tomato_v0_1"
    / "best_model.pth"
)

NUTRIENT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tomato_nutrient_v0_1"
    / "best_model.pth"
)

PEST_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "pest_detector_v0_1"
    / "yolo11n_ip102"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "field_scan_v0_1"
    / "scans"
)

# ---------------------------------------------------------
# Class definitions
# ---------------------------------------------------------

NUTRIENT_CLASSES = [
    "Healthy",
    "Nitrogen Deficiency",
    "Magnesium Deficiency",
    "Potassium Deficiency",
]

# Detector classes must exactly match data.yaml.
PEST_CLASSES = [
    "aphids",
    "beet_armyworm",
    "whitefly",
    "red_spider",
    "prodenia_litura",
]

IMAGE_SIZE = 224


def get_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def load_disease_model(device):
    if not DISEASE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Disease checkpoint not found:\n"
            f"{DISEASE_MODEL_PATH}"
        )

    checkpoint = torch.load(
        DISEASE_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    classes = checkpoint["classes"]

    image_size = checkpoint.get(
        "image_size",
        IMAGE_SIZE,
    )

    model = build_disease_model(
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

    return model, classes, transform


def load_nutrient_model(device):
    if not NUTRIENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Nutrient checkpoint not found:\n"
            f"{NUTRIENT_MODEL_PATH}"
        )

    checkpoint = torch.load(
        NUTRIENT_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = build_nutrient_model(
        num_classes=len(NUTRIENT_CLASSES),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return model, transform


def load_pest_model():
    if not PEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pest detector checkpoint not found:\n"
            f"{PEST_MODEL_PATH}"
        )

    model = YOLO(
        str(PEST_MODEL_PATH)
    )

    return model


def predict_disease(
    image: Image.Image,
    model,
    classes,
    transform,
    device,
):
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

    return {
        "class": classes[prediction.item()],
        "confidence": round(
            float(confidence.item()),
            6,
        ),
    }


def predict_nutrient(
    image: Image.Image,
    model,
    transform,
    device,
):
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

    return {
        "class": NUTRIENT_CLASSES[
            prediction.item()
        ],
        "confidence": round(
            float(confidence.item()),
            6,
        ),
    }


def predict_pests(
    image_path: Path,
    model,
    device,
    confidence_threshold: float = 0.35,
):
    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=confidence_threshold,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )

    result = results[0]

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:

        class_id = int(
            box.cls.item()
        )

        confidence = float(
            box.conf.item()
        )

        coordinates = (
            box.xyxy[0]
            .detach()
            .cpu()
            .tolist()
        )

        detections.append(
            {
                "class": PEST_CLASSES[class_id],
                "confidence": round(
                    confidence,
                    6,
                ),
                "bbox": [
                    round(float(value), 2)
                    for value in coordinates
                ],
            }
        )

    return detections


def pest_summary(
    detections,
):
    counts = {}

    for detection in detections:

        class_name = detection["class"]

        counts[class_name] = (
            counts.get(
                class_name,
                0,
            )
            + 1
        )

    return {
        "total_detections": len(
            detections
        ),
        "counts_by_class": counts,
    }


def classify_risk_level(value: float):
    if value >= 70:
        return "HIGH"

    if value >= 40:
        return "MODERATE"

    return "LOW"


def build_output(
    image_path: Path,
    disease,
    nutrient,
    pests,
    sensor: SensorReading,
):
    environmental_risk = score_risks(
        asdict(sensor)
    )

    action = recommendation(
        environmental_risk
    )

    pest_info = pest_summary(
        pests
    )

    disease_confidence = (
        disease["confidence"]
    )

    nutrient_confidence = (
        nutrient["confidence"]
    )

    # Prototype combined scores.
    # These are NOT validated agronomic risk models.
    disease_risk = round(
        disease_confidence * 100,
        1,
    )

    nutrient_risk = round(
        nutrient_confidence * 100,
        1,
    )

    pest_risk = (
        min(
            100.0,
            30.0
            + 15.0
            * pest_info["total_detections"],
        )
        if pest_info["total_detections"] > 0
        else 0.0
    )

    environmental_overall = (
        environmental_risk["overall_risk"]
    )

    overall = round(
        0.35 * disease_risk
        + 0.20 * nutrient_risk
        + 0.20 * pest_risk
        + 0.25 * environmental_overall,
        1,
    )

    return {
        "image": str(
            image_path.resolve()
        ),
        "crop": "tomato",

        "vision": {
            "disease": disease,
            "nutrient": nutrient,
            "pests": pests,
            "pest_summary": pest_info,
        },

        "sensors": asdict(
            sensor
        ),

        "risk": {
            "environment": environmental_risk,

            "disease_risk": disease_risk,
            "nutrient_risk": nutrient_risk,
            "pest_risk": pest_risk,

            "overall_risk": overall,
            "overall_level": classify_risk_level(
                overall
            ),
        },

        "recommendation": action,

        "notes": [
            "Environmental risk uses prototype "
            "heuristic rules.",
            "Vision outputs are model predictions, "
            "not guaranteed diagnoses.",
            "Pest detections use the IP102-derived "
            "object detector."
        ],
    }


def print_report(result):
    disease = result["vision"]["disease"]
    nutrient = result["vision"]["nutrient"]
    pests = result["vision"]["pests"]
    sensors = result["sensors"]
    risk = result["risk"]

    print()
    print("=" * 60)
    print("             SMART FARM FIELD SCAN")
    print("=" * 60)

    print()
    print("CROP")
    print("-" * 60)
    print("Tomato")

    print()
    print("VISION")
    print("-" * 60)

    print(
        f"Disease:     "
        f"{disease['class']}"
    )

    print(
        f"Confidence:  "
        f"{disease['confidence']:.2%}"
    )

    print()

    print(
        f"Nutrient:    "
        f"{nutrient['class']}"
    )

    print(
        f"Confidence:  "
        f"{nutrient['confidence']:.2%}"
    )

    print()

    print(
        f"Pest detections: "
        f"{len(pests)}"
    )

    if pests:

        for index, pest in enumerate(
            pests,
            start=1,
        ):

            print(
                f"  {index}. "
                f"{pest['class']} "
                f"({pest['confidence']:.2%}) "
                f"bbox={pest['bbox']}"
            )

    else:

        print(
            "  No pests detected."
        )

    print()
    print("ENVIRONMENT")
    print("-" * 60)

    print(
        f"Soil moisture:    "
        f"{sensors['soil_moisture_pct']} %"
    )

    print(
        f"Air temperature:  "
        f"{sensors['air_temperature_c']} °C"
    )

    print(
        f"Relative humidity:"
        f" {sensors['relative_humidity_pct']} %"
    )

    print(
        f"Soil temperature: "
        f"{sensors['soil_temperature_c']} °C"
    )

    print(
        f"Soil pH:           "
        f"{sensors['soil_ph']}"
    )

    print(
        f"Soil EC:           "
        f"{sensors['soil_ec_ms_cm']} mS/cm"
    )

    print()
    print("RISK")
    print("-" * 60)

    print(
        f"Water stress:     "
        f"{risk['environment']['water_stress']}"
    )

    print(
        f"Heat stress:      "
        f"{risk['environment']['heat_stress']}"
    )

    print(
        f"Waterlogging:     "
        f"{risk['environment']['waterlogging']}"
    )

    print(
        f"Disease score:    "
        f"{risk['disease_risk']}"
    )

    print(
        f"Nutrient score:   "
        f"{risk['nutrient_risk']}"
    )

    print(
        f"Pest score:       "
        f"{risk['pest_risk']}"
    )

    print()

    print(
        f"OVERALL RISK:     "
        f"{risk['overall_level']} "
        f"({risk['overall_risk']}/100)"
    )

    print()
    print("RECOMMENDATION")
    print("-" * 60)
    print(
        result["recommendation"]
    )

    print()
    print("=" * 60)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the unified tomato field "
            "scan pipeline."
        )
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to a plant image.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Seed for simulated sensor "
            "readings."
        ),
    )

    parser.add_argument(
        "--pest-conf",
        type=float,
        default=0.35,
        help=(
            "Pest detector confidence "
            "threshold."
        ),
    )

    args = parser.parse_args()

    image_path = Path(
        args.image
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: "
            f"{image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Not a file: {image_path}"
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

    # ------------------------------------------------------
    # Load image
    # ------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    # ------------------------------------------------------
    # Load all models
    # ------------------------------------------------------

    print(
        "Loading disease model..."
    )

    disease_model, disease_classes, disease_transform = (
        load_disease_model(device)
    )

    print(
        "Loading nutrient model..."
    )

    nutrient_model, nutrient_transform = (
        load_nutrient_model(device)
    )

    print(
        "Loading pest detector..."
    )

    pest_model = load_pest_model()

    # ------------------------------------------------------
    # Run inference
    # ------------------------------------------------------

    disease = predict_disease(
        image,
        disease_model,
        disease_classes,
        disease_transform,
        device,
    )

    nutrient = predict_nutrient(
        image,
        nutrient_model,
        nutrient_transform,
        device,
    )

    pests = predict_pests(
        image_path,
        pest_model,
        device,
        confidence_threshold=args.pest_conf,
    )

    # ------------------------------------------------------
    # Generate simulated sensor reading
    # ------------------------------------------------------

    sensor = generate_reading(
        seed=args.seed
    )

    result = build_output(
        image_path,
        disease,
        nutrient,
        pests,
        sensor,
    )

    # ------------------------------------------------------
    # Display
    # ------------------------------------------------------

    print_report(
        result
    )

    # ------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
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