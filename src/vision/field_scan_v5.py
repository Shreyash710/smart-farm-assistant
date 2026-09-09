from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from fusion.risk_engine import (
    recommendation,
    score_risks,
)

from sensors.simulator import (
    SensorReading,
    generate_reading,
)

from vision.crop_registry import (
    get_crop,
)

from vision.model import (
    build_model,
    get_device,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DISEASE_THRESHOLD = 0.80
NUTRIENT_THRESHOLD = 0.80

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =========================================================
# Classification transform
# =========================================================

def classifier_transform(
    image_size: int,
):

    return transforms.Compose([
        transforms.Resize(
            (
                image_size,
                image_size,
            )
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


# =========================================================
# Classifier loading
# =========================================================

def load_classifier(
    checkpoint_path: Path,
    device: torch.device,
):

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    classes = checkpoint.get(
        "classes"
    )

    if not classes:

        raise ValueError(
            f"Checkpoint contains no class list:\n"
            f"{checkpoint_path}"
        )

    image_size = int(
        checkpoint.get(
            "image_size",
            224,
        )
    )

    model = build_model(
        num_classes=len(classes),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        device
    )

    model.eval()

    transform = classifier_transform(
        image_size
    )

    return (
        model,
        classes,
        transform,
    )


# =========================================================
# Classifier prediction
# =========================================================

def predict_classifier(
    image,
    model,
    classes,
    transform,
    device,
    threshold,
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

    prediction_index = int(
        prediction.item()
    )

    return {
        "class": classes[
            prediction_index
        ],

        "confidence": round(
            confidence_value,
            6,
        ),

        "status": (
            "CONFIDENT"
            if confidence_value >= threshold
            else "UNCERTAIN"
        ),
    }


# =========================================================
# Pest detector
# =========================================================

def load_pest_model(
    checkpoint_path: Path,
):

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Pest model not found:\n"
            f"{checkpoint_path}"
        )

    return YOLO(
        str(
            checkpoint_path
        )
    )


def predict_pests(
    image_path: Path,
    model,
    confidence_threshold: float,
):

    results = model.predict(
        source=str(
            image_path
        ),

        conf=confidence_threshold,

        verbose=False,
    )

    detections = []

    if not results:

        return detections

    result = results[0]

    if result.boxes is None:

        return detections

    names = result.names

    boxes = result.boxes

    for index in range(
        len(boxes)
    ):

        class_id = int(
            boxes.cls[
                index
            ].item()
        )

        confidence = float(
            boxes.conf[
                index
            ].item()
        )

        bbox = boxes.xyxy[
            index
        ].tolist()

        class_name = names.get(
            class_id,
            str(class_id),
        )

        detections.append({
            "class":
                class_name,

            "confidence":
                round(
                    confidence,
                    6,
                ),

            "bbox": [
                round(
                    float(value),
                    2,
                )
                for value in bbox
            ],
        })

    return detections


# =========================================================
# Image quality
# =========================================================

def image_quality(
    image: Image.Image,
):

    grayscale = image.convert(
        "L"
    )

    array = np.asarray(
        grayscale,
        dtype=np.float32,
    )

    brightness = float(
        array.mean()
    )

    contrast = float(
        array.std()
    )

    dx = np.diff(
        array,
        axis=1,
    )

    dy = np.diff(
        array,
        axis=0,
    )

    sharpness = float(
        np.var(dx)
        + np.var(dy)
    )

    problems = []

    if brightness < 35:

        problems.append(
            "Image is too dark."
        )

    elif brightness > 225:

        problems.append(
            "Image is too bright."
        )

    if contrast < 15:

        problems.append(
            "Image has low contrast."
        )

    if sharpness < 100:

        problems.append(
            "Image may be blurry."
        )

    return {
        "acceptable":
            len(problems) == 0,

        "brightness":
            round(
                brightness,
                2,
            ),

        "contrast":
            round(
                contrast,
                2,
            ),

        "sharpness_proxy":
            round(
                sharpness,
                2,
            ),

        "problems":
            problems,
    }


# =========================================================
# Build combined result
# =========================================================

def build_result(
    image_path: Path,
    crop_name: str,
    quality,
    disease,
    nutrient,
    pests,
    sensor,
):

    risk = score_risks(
        sensor=sensor.__dict__,

        disease=disease,

        nutrient=nutrient,

        pests=pests,
    )

    action = recommendation(
        risk=risk,

        disease=disease,

        nutrient=nutrient,

        pests=pests,
    )

    warnings = []

    if (
        disease["status"]
        == "UNCERTAIN"
    ):

        warnings.append(
            "Disease prediction is uncertain."
        )

    if (
        nutrient["status"]
        == "UNCERTAIN"
    ):

        warnings.append(
            "Nutrient prediction is uncertain."
        )

    if any(
        pest["confidence"] < 0.80
        for pest in pests
    ):

        warnings.append(
            "Some pest detections have low confidence."
        )

    if (
        quality["acceptable"]
        is False
    ):

        warnings.append(
            "Image quality may affect prediction reliability."
        )

    return {
        "crop":
            crop_name,

        "image":
            image_path.name,

        "image_quality":
            quality,

        "vision": {
            "disease":
                disease,

            "nutrient":
                nutrient,

            "pests":
                pests,

            "pest_count":
                len(pests),
        },

        "sensors": {
            "soil_moisture_pct":
                sensor.soil_moisture_pct,

            "air_temperature_c":
                sensor.air_temperature_c,

            "relative_humidity_pct":
                sensor.relative_humidity_pct,

            "soil_temperature_c":
                sensor.soil_temperature_c,

            "soil_ph":
                sensor.soil_ph,

            "soil_ec_ms_cm":
                sensor.soil_ec_ms_cm,
        },

        "environmental_risk": {
            "water_stress":
                risk["water_stress"],

            "heat_stress":
                risk["heat_stress"],

            "waterlogging":
                risk["waterlogging"],

            "overall_risk":
                risk["overall_risk"],

            "fungal_environment":
                risk[
                    "fungal_environment"
                ],
        },

        "diagnostic_attention": {
            "disease":
                risk["disease_attention"],

            "nutrient":
                risk["nutrient_attention"],

            "pest":
                risk["pest_attention"],

            "combined":
                risk["diagnostic_attention"],
        },

        "overall_risk": {
            "score":
                risk["overall_risk"],

            "level":
                risk["overall_level"],
        },

        "warnings":
            warnings,

        "recommendation":
            action,

        "prototype_disclaimer": (
            "This is an engineering prototype. "
            "Model confidence indicates classifier "
            "certainty, not disease severity, nutrient "
            "severity, pest population, or crop-loss risk. "
            "Overall risk is a prototype operational-priority "
            "score based on environmental heuristics and "
            "detected findings."
        ),

        "sensor_source":
            "service",
    }


# =========================================================
# Main scan
# =========================================================

def run_scan(
    image_path: Path,
    crop_name: str,
    sensor: SensorReading,
    pest_confidence: float,
):

    crop = get_crop(
        crop_name
    )

    device = get_device()

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    print()

    print(
        f"Selected crop: "
        f"{crop.name}"
    )

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    quality = image_quality(
        image
    )

    # ------------------------------------------------------
    # Disease
    # ------------------------------------------------------

    print(
        "Loading disease model..."
    )

    (
        disease_model,
        disease_classes,
        disease_transform,
    ) = load_classifier(
        crop.disease_model,
        device,
    )

    # ------------------------------------------------------
    # Nutrient
    # ------------------------------------------------------

    print(
        "Loading nutrient model..."
    )

    (
        nutrient_model,
        nutrient_classes,
        nutrient_transform,
    ) = load_classifier(
        crop.nutrient_model,
        device,
    )

    # ------------------------------------------------------
    # Pest
    # ------------------------------------------------------

    print(
        "Loading pest detector..."
    )

    pest_model = load_pest_model(
        crop.pest_model
    )

    disease = predict_classifier(
        image,
        disease_model,
        disease_classes,
        disease_transform,
        device,
        DISEASE_THRESHOLD,
    )

    nutrient = predict_classifier(
        image,
        nutrient_model,
        nutrient_classes,
        nutrient_transform,
        device,
        NUTRIENT_THRESHOLD,
    )

    pests = predict_pests(
        image_path,
        pest_model,
        pest_confidence,
    )

    return build_result(
        image_path=image_path,

        crop_name=crop_name,

        quality=quality,

        disease=disease,

        nutrient=nutrient,

        pests=pests,

        sensor=sensor,
    )


# =========================================================
# Console report
# =========================================================

def print_report(
    result,
):

    disease = result[
        "vision"
    ][
        "disease"
    ]

    nutrient = result[
        "vision"
    ][
        "nutrient"
    ]

    pests = result[
        "vision"
    ][
        "pests"
    ]

    quality = result[
        "image_quality"
    ]

    sensors = result[
        "sensors"
    ]

    env = result[
        "environmental_risk"
    ]

    attention = result[
        "diagnostic_attention"
    ]

    overall = result[
        "overall_risk"
    ]

    print()
    print("=" * 70)
    print(
        "              SMART FARM FIELD SCAN v0.5"
    )
    print("=" * 70)

    print()

    print(
        "CROP"
    )

    print("-" * 70)

    print(
        result["crop"]
    )

    print()

    print(
        "IMAGE QUALITY"
    )

    print("-" * 70)

    print(
        f"Status:    "
        f"{'ACCEPTABLE' if quality['acceptable'] else 'REVIEW'}"
    )

    print(
        f"Brightness: "
        f"{quality['brightness']}"
    )

    print(
        f"Contrast:   "
        f"{quality['contrast']}"
    )

    print(
        f"Sharpness:  "
        f"{quality['sharpness_proxy']}"
    )

    print()

    print(
        "MODEL FINDINGS"
    )

    print("-" * 70)

    print(
        f"Disease:  "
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

    print()

    print(
        "Pests:"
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
            "  No pest detections above threshold."
        )

    print()

    print(
        "ENVIRONMENT"
    )

    print("-" * 70)

    print(
        f"Soil moisture:    "
        f"{sensors['soil_moisture_pct']:.1f}%"
    )

    print(
        f"Air temperature:  "
        f"{sensors['air_temperature_c']:.1f}°C"
    )

    print(
        f"Relative humidity:"
        f" {sensors['relative_humidity_pct']:.1f}%"
    )

    print(
        f"Soil temperature: "
        f"{sensors['soil_temperature_c']:.1f}°C"
    )

    print(
        f"Soil pH:           "
        f"{sensors['soil_ph']:.2f}"
    )

    print(
        f"Soil EC:           "
        f"{sensors['soil_ec_ms_cm']:.2f} mS/cm"
    )

    print()

    print(
        "RISK"
    )

    print("-" * 70)

    print(
        f"Environmental risk: "
        f"{env['overall_risk']:.1f}"
    )

    print(
        f"Disease attention:   "
        f"{attention['disease']:.1f}"
    )

    print(
        f"Nutrient attention:  "
        f"{attention['nutrient']:.1f}"
    )

    print(
        f"Pest attention:      "
        f"{attention['pest']:.1f}"
    )

    print(
        f"Diagnostic attention:"
        f" {attention['combined']:.1f}"
    )

    print()

    print(
        f"OVERALL: "
        f"{overall['level']} "
        f"({overall['score']:.1f}/100)"
    )

    if result["warnings"]:

        print()

        print(
            "WARNINGS"
        )

        print("-" * 70)

        for warning in result[
            "warnings"
        ]:

            print(
                f"⚠ {warning}"
            )

    print()

    print(
        "RECOMMENDATION"
    )

    print("-" * 70)

    print(
        result[
            "recommendation"
        ]
    )

    print()

    print(
        "NOTE"
    )

    print("-" * 70)

    print(
        "Model confidence ≠ agronomic severity."
    )

    print(
        "Overall risk is an operational-priority prototype score."
    )

    print("=" * 70)


# =========================================================
# CLI
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Crop-aware Smart Farm field scanner v0.5."
        )
    )

    parser.add_argument(
        "image",
        type=str,
    )

    parser.add_argument(
        "--crop",
        type=str,
        default="tomato",
        choices=[
            "tomato",
            "rice",
        ],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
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
            f"Image not found:\n"
            f"{image_path}"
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

        sensor_source = (
            "simulator"
        )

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
            soil_moisture_pct=
                args.soil_moisture,

            air_temperature_c=
                args.temperature,

            relative_humidity_pct=
                args.humidity,

            soil_temperature_c=
                args.soil_temperature,

            soil_ph=
                args.ph,

            soil_ec_ms_cm=
                args.ec,
        )

        sensor_source = (
            "manual"
        )

    result = run_scan(
        image_path=image_path,

        crop_name=args.crop,

        sensor=sensor,

        pest_confidence=
            args.pest_conf,
    )

    result["sensor_source"] = (
        sensor_source
    )

    print_report(
        result
    )

    output_dir = (
        PROJECT_ROOT
        / "models"
        / "field_scan_v0_5"
        / "scans"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / (
            f"{image_path.stem}_"
            f"{args.crop}_field_scan.json"
        )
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
        f"JSON saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()