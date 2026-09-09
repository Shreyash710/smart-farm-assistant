from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from ultralytics import YOLO

from fusion.risk_engine import recommendation, score_risks
from sensors.simulator import (
    SensorReading,
    generate_reading,
)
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
    / "field_scan_v0_2"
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

PEST_CLASSES = [
    "aphids",
    "beet_armyworm",
    "whitefly",
    "red_spider",
    "prodenia_litura",
]

IMAGE_SIZE = 224

DISEASE_CONFIDENT_THRESHOLD = 0.80
NUTRIENT_CONFIDENT_THRESHOLD = 0.80
PEST_CONFIDENT_THRESHOLD = 0.70

# Ignore extremely tiny boxes that are likely to be
# accidental detections.
PEST_MIN_AREA_RATIO = 0.001


# ---------------------------------------------------------
# Device
# ---------------------------------------------------------

def get_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# ---------------------------------------------------------
# Image quality
# ---------------------------------------------------------

def image_quality(
    image: Image.Image,
) -> dict:
    """
    Prototype image-quality gate.

    This is not a validated image-quality model.
    """

    gray = image.convert("L")

    array = np.asarray(
        gray,
        dtype=np.float32,
    )

    brightness = float(
        array.mean()
    )

    contrast = float(
        array.std()
    )

    edges = gray.filter(
        ImageFilter.FIND_EDGES
    )

    edge_array = np.asarray(
        edges,
        dtype=np.float32,
    )

    sharpness = float(
        edge_array.var()
    )

    problems = []

    if brightness < 35:
        problems.append(
            "image is too dark"
        )

    if brightness > 230:
        problems.append(
            "image is overexposed"
        )

    if contrast < 20:
        problems.append(
            "image has very low contrast"
        )

    if sharpness < 20:
        problems.append(
            "image may be blurry"
        )

    return {
        "acceptable": len(problems) == 0,
        "brightness": round(
            brightness,
            2,
        ),
        "contrast": round(
            contrast,
            2,
        ),
        "sharpness_proxy": round(
            sharpness,
            2,
        ),
        "problems": problems,
    }


# ---------------------------------------------------------
# Disease model
# ---------------------------------------------------------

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

    return (
        model,
        classes,
        transform,
    )


# ---------------------------------------------------------
# Nutrient model
# ---------------------------------------------------------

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
        num_classes=len(
            NUTRIENT_CLASSES
        ),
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

    return (
        model,
        transform,
    )


# ---------------------------------------------------------
# Pest detector
# ---------------------------------------------------------

def load_pest_model():

    if not PEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pest detector checkpoint not found:\n"
            f"{PEST_MODEL_PATH}"
        )

    return YOLO(
        str(PEST_MODEL_PATH)
    )


# ---------------------------------------------------------
# Generic classifier inference
# ---------------------------------------------------------

def predict_classifier(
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

        outputs = model(
            tensor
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

    confidence_value = float(
        confidence.item()
    )

    predicted_class = classes[
        prediction.item()
    ]

    return {
        "class": predicted_class,
        "confidence": round(
            confidence_value,
            6,
        ),
    }


# ---------------------------------------------------------
# Pest inference
# ---------------------------------------------------------

def predict_pests(
    image_path: Path,
    model,
    device,
    threshold: float,
):
    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=threshold,
        device=(
            0
            if device.type == "cuda"
            else "cpu"
        ),
        verbose=False,
    )

    result = results[0]

    detections = []

    if result.boxes is None:
        return detections

    image_width = result.orig_shape[1]
    image_height = result.orig_shape[0]

    image_area = (
        image_width
        * image_height
    )

    for box in result.boxes:

        class_id = int(
            box.cls.item()
        )

        confidence = float(
            box.conf.item()
        )

        xyxy = (
            box.xyxy[0]
            .detach()
            .cpu()
            .tolist()
        )

        x1, y1, x2, y2 = xyxy

        box_area = (
            max(
                0.0,
                x2 - x1,
            )
            * max(
                0.0,
                y2 - y1,
            )
        )

        area_ratio = (
            box_area / image_area
            if image_area > 0
            else 0.0
        )

        if area_ratio < PEST_MIN_AREA_RATIO:
            continue

        if not (
            0 <= class_id
            < len(PEST_CLASSES)
        ):
            continue

        detections.append({
            "class": PEST_CLASSES[
                class_id
            ],
            "confidence": round(
                confidence,
                6,
            ),
            "bbox": [
                round(
                    float(value),
                    2,
                )
                for value in xyxy
            ],
            "area_ratio": round(
                area_ratio,
                6,
            ),
        })

    return detections


# ---------------------------------------------------------
# Confidence gates
# ---------------------------------------------------------

def gated_prediction(
    prediction: dict,
    threshold: float,
):
    confidence = prediction[
        "confidence"
    ]

    prediction["status"] = (
        "CONFIDENT"
        if confidence >= threshold
        else "UNCERTAIN"
    )

    return prediction


# ---------------------------------------------------------
# Risk helpers
# ---------------------------------------------------------

def classify_risk_level(
    value: float,
) -> str:

    if value >= 70:
        return "HIGH"

    if value >= 40:
        return "MODERATE"

    return "LOW"


def build_result(
    image_path: Path,
    quality: dict,
    disease: dict,
    nutrient: dict,
    pests: list[dict],
    sensor: SensorReading,
):
    environment = score_risks(
        asdict(sensor)
    )

    environmental_score = float(
        environment[
            "overall_risk"
        ]
    )

    # IMPORTANT:
    # These are evidence scores, not disease severity.
    if disease["status"] == "CONFIDENT":
        disease_evidence = round(
            disease["confidence"] * 100,
            1,
        )
    else:
        disease_evidence = round(
            disease["confidence"] * 70,
            1,
        )

    # Nutrient evidence is only meaningful as
    # a non-healthy prediction. Confidence itself
    # is NOT severity.
    if (
        nutrient["status"] == "CONFIDENT"
        and nutrient["class"] != "Healthy"
    ):
        nutrient_evidence = round(
            nutrient["confidence"] * 100,
            1,
        )
    else:
        nutrient_evidence = 0.0

    # Simple prototype pest evidence score.
    # It represents detected pest activity,
    # not biological severity.
    pest_evidence = min(
        100.0,
        25.0 * len(pests),
    )

    overall = round(
        0.30 * disease_evidence
        + 0.15 * nutrient_evidence
        + 0.15 * pest_evidence
        + 0.40 * environmental_score,
        1,
    )

    warnings = []

    if not quality["acceptable"]:
        warnings.append(
            "Image quality is insufficient "
            "for reliable field interpretation."
        )

    if disease["status"] == "UNCERTAIN":
        warnings.append(
            "Disease prediction is uncertain."
        )

    if nutrient["status"] == "UNCERTAIN":
        warnings.append(
            "Nutrient prediction is uncertain."
        )

    if any(
        pest["confidence"]
        < PEST_CONFIDENT_THRESHOLD
        for pest in pests
    ):
        warnings.append(
            "Some pest detections have low confidence."
        )

    if warnings:
        action = (
            "Retake a closer, well-lit image "
            "of the affected plant or leaf "
            "before making a targeted intervention."
        )
    else:
        action = recommendation(
            environment
        )

    return {
        "image": str(
            image_path.resolve()
        ),

        "crop": "tomato",

        "image_quality": quality,

        "vision": {
            "disease": disease,
            "nutrient": nutrient,
            "pests": pests,
            "pest_count": len(pests),
        },

        "sensors": asdict(
            sensor
        ),

        "environmental_risk": environment,

        "evidence_summary": {
            "disease_evidence": disease_evidence,
            "nutrient_evidence": nutrient_evidence,
            "pest_evidence": pest_evidence,
            "environmental_risk": round(
                environmental_score,
                1,
            ),
        },

        "overall_risk": {
            "score": overall,
            "level": classify_risk_level(
                overall
            ),
        },

        "warnings": warnings,

        "recommendation": action,

        "prototype_disclaimer": (
            "This is an engineering prototype. "
            "Vision confidence is not equivalent "
            "to disease severity or agronomic risk. "
            "Environmental risk uses prototype "
            "heuristic rules."
        ),
    }


# ---------------------------------------------------------
# Human-readable report
# ---------------------------------------------------------

def print_report(
    result: dict,
):

    disease = result[
        "vision"
    ]["disease"]

    nutrient = result[
        "vision"
    ]["nutrient"]

    pests = result[
        "vision"
    ]["pests"]

    sensors = result[
        "sensors"
    ]

    quality = result[
        "image_quality"
    ]

    evidence = result[
        "evidence_summary"
    ]

    overall = result[
        "overall_risk"
    ]

    print()
    print("=" * 64)
    print(
        "              SMART FARM FIELD SCAN v0.2"
    )
    print("=" * 64)

    print()
    print("IMAGE QUALITY")
    print("-" * 64)

    print(
        "Status:",
        (
            "ACCEPTABLE"
            if quality["acceptable"]
            else "POOR"
        ),
    )

    print(
        f"Brightness: {quality['brightness']}"
    )

    print(
        f"Contrast:   {quality['contrast']}"
    )

    print(
        f"Sharpness:  {quality['sharpness_proxy']}"
    )

    for problem in quality["problems"]:
        print(
            f"  - {problem}"
        )

    print()
    print("DISEASE")
    print("-" * 64)

    print(
        f"{disease['class']} "
        f"({disease['confidence']:.2%}) "
        f"[{disease['status']}]"
    )

    print()
    print("NUTRIENT")
    print("-" * 64)

    print(
        f"{nutrient['class']} "
        f"({nutrient['confidence']:.2%}) "
        f"[{nutrient['status']}]"
    )

    print()
    print("PESTS")
    print("-" * 64)

    if pests:

        for index, pest in enumerate(
            pests,
            start=1,
        ):

            print(
                f"{index}. "
                f"{pest['class']} "
                f"({pest['confidence']:.2%}) "
                f"bbox={pest['bbox']}"
            )

    else:

        print(
            "No pest detections above threshold."
        )

    print()
    print("ENVIRONMENT")
    print("-" * 64)

    print(
        f"Soil moisture:     "
        f"{sensors['soil_moisture_pct']}%"
    )

    print(
        f"Air temperature:   "
        f"{sensors['air_temperature_c']}°C"
    )

    print(
        f"Relative humidity: "
        f"{sensors['relative_humidity_pct']}%"
    )

    print(
        f"Soil temperature:  "
        f"{sensors['soil_temperature_c']}°C"
    )

    print(
        f"Soil pH:            "
        f"{sensors['soil_ph']}"
    )

    print(
        f"Soil EC:            "
        f"{sensors['soil_ec_ms_cm']} mS/cm"
    )

    print()
    print("EVIDENCE")
    print("-" * 64)

    print(
        f"Disease evidence:   "
        f"{evidence['disease_evidence']}"
    )

    print(
        f"Nutrient evidence:  "
        f"{evidence['nutrient_evidence']}"
    )

    print(
        f"Pest evidence:      "
        f"{evidence['pest_evidence']}"
    )

    print(
        f"Environmental risk: "
        f"{evidence['environmental_risk']}"
    )

    print()
    print("OVERALL")
    print("-" * 64)

    print(
        f"{overall['level']} "
        f"({overall['score']}/100)"
    )

    if result["warnings"]:

        print()
        print("WARNINGS")
        print("-" * 64)

        for warning in result[
            "warnings"
        ]:

            print(
                f"⚠ {warning}"
            )

    print()
    print("RECOMMENDATION")
    print("-" * 64)

    print(
        result["recommendation"]
    )

    print()
    print(
        "NOTE: Model confidence ≠ disease severity."
    )

    print("=" * 64)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Unified Tomato Field Scan v0.2"
        )
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to a tomato plant image.",
    )

    # Simulator fallback.
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Seed for simulated sensors "
            "when manual sensor values "
            "are not supplied."
        ),
    )

    # Manual sensor inputs.
    parser.add_argument(
        "--soil-moisture",
        type=float,
        default=None,
        help="Soil moisture percentage.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Air temperature in Celsius.",
    )

    parser.add_argument(
        "--humidity",
        type=float,
        default=None,
        help="Relative humidity percentage.",
    )

    parser.add_argument(
        "--soil-temperature",
        type=float,
        default=None,
        help="Soil temperature in Celsius.",
    )

    parser.add_argument(
        "--ph",
        type=float,
        default=None,
        help="Soil pH.",
    )

    parser.add_argument(
        "--ec",
        type=float,
        default=None,
        help="Soil electrical conductivity in mS/cm.",
    )

    parser.add_argument(
        "--pest-conf",
        type=float,
        default=0.35,
        help=(
            "Minimum YOLO confidence for "
            "a pest detection."
        ),
    )

    args = parser.parse_args()

    image_path = Path(
        args.image
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Not a file:\n{image_path}"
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

    try:
        image = Image.open(
            image_path
        ).convert("RGB")
    except Exception as exc:
        raise RuntimeError(
            f"Could not read image: "
            f"{image_path}"
        ) from exc

    quality = image_quality(
        image
    )

    # ------------------------------------------------------
    # Load models
    # ------------------------------------------------------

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
        NUTRIENT_CLASSES,
        nutrient_transform,
        device,
    )

    nutrient = gated_prediction(
        nutrient,
        NUTRIENT_CONFIDENT_THRESHOLD,
    )

    # ------------------------------------------------------
    # Pests
    # ------------------------------------------------------

    pests = predict_pests(
        image_path,
        pest_model,
        device,
        args.pest_conf,
    )

    # ------------------------------------------------------
    # Sensor input
    # ------------------------------------------------------

    manual_values = [
        args.soil_moisture,
        args.temperature,
        args.humidity,
        args.soil_temperature,
        args.ph,
        args.ec,
    ]

    if all(
        value is None
        for value in manual_values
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
            for value in manual_values
        ):

            raise ValueError(
                "Either provide ALL six sensor "
                "values or provide NONE of them."
            )

        sensor = SensorReading(
            soil_moisture_pct=(
                args.soil_moisture
            ),
            air_temperature_c=(
                args.temperature
            ),
            relative_humidity_pct=(
                args.humidity
            ),
            soil_temperature_c=(
                args.soil_temperature
            ),
            soil_ph=args.ph,
            soil_ec_ms_cm=args.ec,
        )

        sensor_source = "manual"

        print(
            "Using manually supplied sensors..."
        )

    # ------------------------------------------------------
    # Build final result
    # ------------------------------------------------------

    result = build_result(
        image_path,
        quality,
        disease,
        nutrient,
        pests,
        sensor,
    )

    # Add source metadata.
    result["sensor_source"] = (
        sensor_source
    )

    # ------------------------------------------------------
    # Print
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