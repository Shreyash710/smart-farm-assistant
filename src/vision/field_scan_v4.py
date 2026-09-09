from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageStat
from torchvision import transforms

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

from ultralytics import YOLO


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
# Image preprocessing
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
# Generic classifier loader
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
            f"Checkpoint has no class list:\n"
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
# Generic classifier prediction
# =========================================================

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

    predicted_index = (
        prediction.item()
    )

    return {
        "class": classes[
            predicted_index
        ],

        "confidence": round(
            float(
                confidence.item()
            ),
            6,
        ),

        "status": (
            "CONFIDENT"
            if float(
                confidence.item()
            ) >= NUTRIENT_THRESHOLD
            else "UNCERTAIN"
        ),
    }


def predict_disease(
    image: Image.Image,
    model,
    classes,
    transform,
    device,
):

    result = predict_classifier(
        image,
        model,
        classes,
        transform,
        device,
    )

    result["status"] = (
        "CONFIDENT"
        if result["confidence"]
        >= DISEASE_THRESHOLD
        else "UNCERTAIN"
    )

    return result


def predict_nutrient(
    image: Image.Image,
    model,
    classes,
    transform,
    device,
):

    result = predict_classifier(
        image,
        model,
        classes,
        transform,
        device,
    )

    result["status"] = (
        "CONFIDENT"
        if result["confidence"]
        >= NUTRIENT_THRESHOLD
        else "UNCERTAIN"
    )

    return result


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

        cls_id = int(
            boxes.cls[index].item()
        )

        confidence = float(
            boxes.conf[index].item()
        )

        xyxy = boxes.xyxy[
            index
        ].tolist()

        class_name = names.get(
            cls_id,
            str(cls_id),
        )

        detections.append({
            "class": class_name,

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

    # Laplacian-like sharpness proxy.
    # Uses finite differences so OpenCV is not required.
    dx = np.diff(
        array,
        axis=1,
    )

    dy = np.diff(
        array,
        axis=0,
    )

    sharpness = float(
        (
            np.var(dx)
            + np.var(dy)
        )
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
        "acceptable": (
            len(problems) == 0
        ),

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


# =========================================================
# Result builder
# =========================================================

def build_result(
    image_path: Path,
    quality,
    disease,
    nutrient,
    pests,
    sensor,
):

    environmental = score_risks(
        sensor.__dict__
    )

    # Keep evidence semantics conservative:
    # confidence is not severity.
    disease_evidence = round(
        disease["confidence"]
        * 100
        if disease["status"]
        == "CONFIDENT"
        else 50.0,
        1,
    )

    nutrient_evidence = round(
        nutrient["confidence"]
        * 100
        if nutrient["status"]
        == "CONFIDENT"
        else 50.0,
        1,
    )

    if pests:

        best_pest_confidence = max(
            pest[
                "confidence"
            ]
            for pest in pests
        )

        pest_evidence = round(
            best_pest_confidence
            * 100,
            1,
        )

    else:

        pest_evidence = 0.0

    environmental_risk = float(
        environmental[
            "overall_risk"
        ]
    )

    # Risk is deliberately conservative.
    # It is an engineering prototype score,
    # not an agronomic severity estimate.
    overall_score = round(
        (
            0.30 * disease_evidence
            + 0.30 * nutrient_evidence
            + 0.15 * pest_evidence
            + 0.25 * environmental_risk
        ),
        1,
    )

    if overall_score >= 70:

        overall_level = "HIGH"

    elif overall_score >= 40:

        overall_level = "MODERATE"

    else:

        overall_level = "LOW"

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

    low_pest_confidence = any(
        pest["confidence"] < 0.80
        for pest in pests
    )

    if low_pest_confidence:

        warnings.append(
            "Some pest detections have low confidence."
        )

    environmental_warning = (
        environmental_risk >= 60
    )

    if environmental_warning:

        warnings.append(
            "Environmental conditions indicate elevated risk."
        )

    action = recommendation(
        environmental
    )

    if (
        disease["status"]
        == "UNCERTAIN"
        or nutrient["status"]
        == "UNCERTAIN"
    ):

        action = (
            "Retake a closer, well-lit image "
            "of the affected plant or leaf "
            "before making a targeted intervention."
        )

    return {
        "image": image_path.name,

        "image_quality": quality,

        "vision": {
            "disease": disease,
            "nutrient": nutrient,
            "pests": pests,
            "pest_count": len(
                pests
            ),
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
            **environmental
        },

        "evidence_summary": {
            "disease_evidence":
                disease_evidence,

            "nutrient_evidence":
                nutrient_evidence,

            "pest_evidence":
                pest_evidence,

            "environmental_risk":
                environmental_risk,
        },

        "overall_risk": {
            "score":
                overall_score,

            "level":
                overall_level,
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


# =========================================================
# Report
# =========================================================

def print_report(
    result,
):

    vision = result[
        "vision"
    ]

    disease = vision[
        "disease"
    ]

    nutrient = vision[
        "nutrient"
    ]

    overall = result[
        "overall_risk"
    ]

    print()
    print("=" * 70)
    print(
        f"              SMART FARM FIELD SCAN v0.4"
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

    quality = result[
        "image_quality"
    ]

    print(
        f"Status:    "
        f"{'ACCEPTABLE' if quality['acceptable'] else 'REVIEW'}"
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

    print()
    print(
        "DISEASE"
    )
    print("-" * 70)

    print(
        f"{disease['class']} "
        f"({disease['confidence']:.2%}) "
        f"[{disease['status']}]"
    )

    print()
    print(
        "NUTRIENT"
    )
    print("-" * 70)

    print(
        f"{nutrient['class']} "
        f"({nutrient['confidence']:.2%}) "
        f"[{nutrient['status']}]"
    )

    print()
    print(
        "PESTS"
    )
    print("-" * 70)

    if vision["pests"]:

        for index, pest in enumerate(
            vision["pests"],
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
    print(
        "ENVIRONMENT"
    )
    print("-" * 70)

    sensors = result[
        "sensors"
    ]

    print(
        f"Soil moisture:   "
        f"{sensors['soil_moisture_pct']:.1f}%"
    )

    print(
        f"Air temperature: "
        f"{sensors['air_temperature_c']:.1f}°C"
    )

    print(
        f"Humidity:        "
        f"{sensors['relative_humidity_pct']:.1f}%"
    )

    print(
        f"Soil temperature:"
        f" {sensors['soil_temperature_c']:.1f}°C"
    )

    print(
        f"Soil pH:         "
        f"{sensors['soil_ph']:.2f}"
    )

    print(
        f"Soil EC:         "
        f"{sensors['soil_ec_ms_cm']:.2f} mS/cm"
    )

    print()
    print(
        "OVERALL"
    )
    print("-" * 70)

    print(
        f"{overall['level']} "
        f"({overall['score']}/100)"
    )

    print()
    print(
        "RECOMMENDATION"
    )
    print("-" * 70)

    print(
        result["recommendation"]
    )

    print()
    print(
        "NOTE"
    )
    print("-" * 70)

    print(
        result[
            "prototype_disclaimer"
        ]
    )

    print(
        "=" * 70
    )


# =========================================================
# Scanner
# =========================================================

def scan(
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
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print()
    print(
        f"Selected crop: {crop.name}"
    )

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    quality = image_quality(
        image
    )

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

    print(
        "Loading pest detector..."
    )

    pest_model = load_pest_model(
        crop.pest_model
    )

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
        nutrient_classes,
        nutrient_transform,
        device,
    )

    pests = predict_pests(
        image_path,
        pest_model,
        pest_confidence,
    )

    return build_result(
        image_path,
        quality,
        disease,
        nutrient,
        pests,
        sensor,
    )


# =========================================================
# CLI
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Crop-aware Smart Farm field scanner."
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

    # -----------------------------------------------------
    # Sensor selection
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # Run scan
    # -----------------------------------------------------

    result = scan(
        image_path=image_path,
        crop_name=args.crop,
        sensor=sensor,
        pest_confidence=args.pest_conf,
    )

    result["crop"] = (
        args.crop.lower()
    )

    result["sensor_source"] = (
        "simulator"
        if all(
            value is None
            for value in values
        )
        else "manual"
    )

    print_report(
        result
    )

    # -----------------------------------------------------
    # Save JSON
    # -----------------------------------------------------

    output_dir = (
        PROJECT_ROOT
        / "models"
        / "field_scan_v0_4"
        / "scans"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{image_path.stem}_"
          f"{args.crop}_field_scan.json"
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