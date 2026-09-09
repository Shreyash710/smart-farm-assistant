from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V3_Small_Weights

from ultralytics import YOLO

from vision.crop_registry import (
    available_components,
    get_crop,
)

from field.irrigation import (
    calculate_irrigation,
    irrigation_to_dict,
)


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_PEST_CONFIDENCE = 0.70

DEFAULT_CLASSIFIER_CONFIDENCE = 0.70

IMAGE_SIZE = 224

NORMALIZE_MEAN = [
    0.485,
    0.456,
    0.406,
]

NORMALIZE_STD = [
    0.229,
    0.224,
    0.225,
]

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


# =========================================================
# SENSOR READING
# =========================================================

@dataclass
class SensorReading:
    soil_moisture_pct: float
    air_temperature_c: float
    relative_humidity_pct: float
    soil_temperature_c: float
    soil_ph: float
    soil_ec_ms_cm: float


# =========================================================
# DEVICE
# =========================================================

def get_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# =========================================================
# IMAGE QUALITY
# =========================================================

def image_quality(
    image: Image.Image,
) -> dict[str, Any]:
    """
    Lightweight image-quality analysis.

    Returns:
        acceptable
        brightness
        contrast
        sharpness_proxy
        problems
    """

    rgb = image.convert("RGB")

    gray_pil = rgb.convert("L")

    # Convert to NumPy only after all PIL operations.
    gray = np.asarray(
        gray_pil,
        dtype=np.float32,
    )

    brightness = float(
        gray.mean()
    )

    contrast = float(
        gray.std()
    )

    # PIL edge detection first, then NumPy conversion.
    edge_pil = gray_pil.filter(
        ImageFilter.FIND_EDGES
    )

    edges = np.asarray(
        edge_pil,
        dtype=np.float32,
    )

    sharpness_proxy = float(
        edges.var()
    )

    problems: list[str] = []

    if brightness < 45:
        problems.append(
            "Image may be too dark."
        )

    if brightness > 220:
        problems.append(
            "Image may be too bright."
        )

    if contrast < 12:
        problems.append(
            "Image contrast is low."
        )

    if sharpness_proxy < 45:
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
                sharpness_proxy,
                2,
            ),

        "problems":
            problems,
    }

# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def classifier_transform(
    image_size: int = IMAGE_SIZE,
):
    return transforms.Compose(
        [
            transforms.Resize(
                (
                    image_size,
                    image_size,
                )
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=NORMALIZE_MEAN,
                std=NORMALIZE_STD,
            ),
        ]
    )


# =========================================================
# MOBILENET CLASSIFIER
# =========================================================

def build_classifier(
    num_classes: int,
) -> nn.Module:
    """
    The multi-crop classification models used in this
    project are MobileNetV3-Small models with the final
    classifier layer replaced for the dataset classes.
    """

    model = models.mobilenet_v3_small(
        weights=None
    )

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        num_classes,
    )

    return model


# =========================================================
# LOAD PYTORCH CLASSIFIER
# =========================================================

def load_pytorch_classifier(
    model_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], int]:
    """
    Load a project .pth classification checkpoint.

    Expected checkpoint format:

        {
            "model_state_dict": ...,
            "classes": [...],
            "image_size": 224
        }
    """

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(
        checkpoint,
        dict,
    ):
        raise RuntimeError(
            "Unsupported PyTorch checkpoint format:\n"
            f"{model_path}"
        )

    state_dict = checkpoint.get(
        "model_state_dict"
    )

    if state_dict is None:
        state_dict = checkpoint

    classes = checkpoint.get(
        "classes"
    )

    if not classes:
        raise RuntimeError(
            "Checkpoint does not contain "
            "'classes':\n"
            f"{model_path}"
        )

    classes = [
        str(item)
        for item in classes
    ]

    image_size = checkpoint.get(
        "image_size",
        IMAGE_SIZE,
    )

    try:
        image_size = int(
            image_size
        )
    except (
        TypeError,
        ValueError,
    ):
        image_size = IMAGE_SIZE

    model = build_classifier(
        len(classes)
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model = model.to(
        device
    )

    model.eval()

    return (
        model,
        classes,
        image_size,
    )


# =========================================================
# CLASSIFICATION INFERENCE
# =========================================================

def classify_image(
    image: Image.Image,
    model_path: Path,
    device: torch.device,
    confidence_threshold: float = DEFAULT_CLASSIFIER_CONFIDENCE,
    top_k: int = 2,
) -> dict[str, Any]:
    """
    Run a MobileNet classification checkpoint and return
    a standardized result.
    """

    if not model_path.exists():
        return {
            "available":
                False,

            "class":
                None,

            "confidence":
                None,

            "status":
                "NOT_AVAILABLE",

            "reason":
                (
                    "Model file not found: "
                    f"{model_path}"
                ),

            "top_predictions":
                [],
        }

    model, classes, image_size = (
        load_pytorch_classifier(
            model_path,
            device,
        )
    )

    transform = classifier_transform(
        image_size
    )

    tensor = transform(
        image.convert("RGB")
    )

    tensor = tensor.unsqueeze(
        0
    ).to(
        device
    )

    with torch.no_grad():

        logits = model(
            tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

    max_k = min(
        top_k,
        len(classes),
    )

    values, indices = torch.topk(
        probabilities,
        k=max_k,
    )

    top_predictions: list[
        dict[str, Any]
    ] = []

    for value, index in zip(
        values,
        indices,
    ):

        class_index = int(
            index.item()
        )

        confidence = float(
            value.item()
        )

        top_predictions.append(
            {
                "class":
                    classes[
                        class_index
                    ],

                "confidence":
                    confidence,
            }
        )

    top_class = top_predictions[0][
        "class"
    ]

    top_confidence = top_predictions[0][
        "confidence"
    ]

    if (
        top_confidence
        >= confidence_threshold
    ):
        status = "CONFIDENT"
    else:
        status = "UNCERTAIN"

    return {
        "available":
            True,

        "class":
            top_class,

        "confidence":
            top_confidence,

        "status":
            status,

        "top_predictions":
            top_predictions,
    }


# =========================================================
# DISEASE
# =========================================================

def predict_disease(
    image: Image.Image,
    crop_name: str,
    device: torch.device,
) -> dict[str, Any]:

    crop = get_crop(
        crop_name
    )

    model_path = crop.disease_model

    if model_path is None:

        return {
            "available":
                False,

            "class":
                None,

            "confidence":
                None,

            "status":
                "NOT_AVAILABLE",

            "reason":
                (
                    "Disease model is not "
                    "configured for this crop."
                ),

            "top_predictions":
                [],
        }

    return classify_image(
        image=image,
        model_path=model_path,
        device=device,
        confidence_threshold=0.70,
        top_k=2,
    )


# =========================================================
# NUTRIENT
# =========================================================

def predict_nutrient(
    image: Image.Image,
    crop_name: str,
    device: torch.device,
) -> dict[str, Any]:

    crop = get_crop(
        crop_name
    )

    model_path = crop.nutrient_model

    if model_path is None:

        return {
            "available":
                False,

            "class":
                None,

            "confidence":
                None,

            "status":
                "NOT_AVAILABLE",

            "reason":
                (
                    "Nutrient model is not "
                    "currently available for "
                    "this crop."
                ),

            "top_predictions":
                [],
        }

    # Keep the nutrient confidence threshold aligned with
    # the application's existing behavior.
    return classify_image(
        image=image,
        model_path=model_path,
        device=device,
        confidence_threshold=0.70,
        top_k=2,
    )


# =========================================================
# YOLO PEST DETECTION
# =========================================================

def predict_yolo_pests(
    image_path: Path,
    model_path: Path,
    confidence_threshold: float,
) -> list[dict[str, Any]]:

    detector = YOLO(
        str(model_path)
    )

    device: int | str = (
        0
        if torch.cuda.is_available()
        else "cpu"
    )

    results = detector.predict(
        source=str(image_path),
        conf=float(
            confidence_threshold
        ),
        device=device,
        verbose=False,
    )

    pests: list[
        dict[str, Any]
    ] = []

    if not results:
        return pests

    result = results[0]

    if result.boxes is None:
        return pests

    names = result.names

    boxes = result.boxes

    for index in range(
        len(boxes)
    ):

        confidence = float(
            boxes.conf[index]
            .detach()
            .cpu()
            .item()
        )

        if confidence < confidence_threshold:
            continue

        class_id = int(
            boxes.cls[index]
            .detach()
            .cpu()
            .item()
        )

        if isinstance(
            names,
            dict,
        ):
            class_name = names.get(
                class_id,
                str(class_id),
            )
        else:
            class_name = names[
                class_id
            ]

        xyxy = (
            boxes.xyxy[index]
            .detach()
            .cpu()
            .tolist()
        )

        pests.append(
            {
                "class":
                    str(class_name),

                "confidence":
                    confidence,

                "bbox": [
                    round(
                        float(
                            xyxy[0]
                        ),
                        2,
                    ),
                    round(
                        float(
                            xyxy[1]
                        ),
                        2,
                    ),
                    round(
                        float(
                            xyxy[2]
                        ),
                        2,
                    ),
                    round(
                        float(
                            xyxy[3]
                        ),
                        2,
                    ),
                ],
            }
        )

    pests.sort(
        key=lambda item:
            float(
                item["confidence"]
            ),
        reverse=True,
    )

    return pests


# =========================================================
# PYTORCH PEST CLASSIFIER
# =========================================================

def predict_classifier_pest(
    image: Image.Image,
    model_path: Path,
    device: torch.device,
    confidence_threshold: float,
) -> list[dict[str, Any]]:

    result = classify_image(
        image=image,
        model_path=model_path,
        device=device,
        confidence_threshold=confidence_threshold,
        top_k=2,
    )

    if not result.get(
        "available",
        False,
    ):
        return []

    confidence = result.get(
        "confidence"
    )

    class_name = result.get(
        "class"
    )

    if (
        confidence is None
        or class_name is None
    ):
        return []

    if float(
        confidence
    ) < confidence_threshold:
        return []

    # Important:
    # A classifier sees the image as a whole.
    # It cannot provide a bounding box.
    return [
        {
            "class":
                str(class_name),

            "confidence":
                float(confidence),
        }
    ]


# =========================================================
# GENERIC PEST PREDICTION
# =========================================================

def predict_crop_pests(
    image_path: Path,
    crop_name: str,
    confidence_threshold: float = DEFAULT_PEST_CONFIDENCE,
) -> list[dict[str, Any]]:
    """
    Support both pest model types:

    .pt
        YOLO object detector.
        Returns class, confidence and bbox.

    .pth
        MobileNet image classifier.
        Returns class and confidence only.

    This is required because the Tomato pest checkpoint
    is a PyTorch classifier, whereas Banana/Rice pest
    checkpoints are YOLO object detectors.
    """

    image_path = Path(
        image_path
    )

    crop = get_crop(
        crop_name
    )

    model_path = crop.pest_model

    threshold = float(
        confidence_threshold
    )

    threshold = max(
        0.0,
        min(
            1.0,
            threshold,
        ),
    )

    # -----------------------------------------------------
    # Shared IP102 fallback
    # -----------------------------------------------------

    if model_path is None:

        from vision.pest.ip102_detector import (
            detect_ip102,
        )

        detections = detect_ip102(
            image=Image.open(
                image_path
            ).convert(
                "RGB"
            ),
            crop=crop_name,
            confidence=threshold,
        )

        return detections

    # -----------------------------------------------------
    # Dedicated crop-specific pest model
    # -----------------------------------------------------

    model_path = Path(
        model_path
    )

    if not model_path.exists():

        raise FileNotFoundError(
            "Pest model not found:\n"
            f"{model_path}"
        )

    extension = (
        model_path.suffix.lower()
    )

    # -----------------------------------------------------
    # YOLO
    # -----------------------------------------------------

    if extension == ".pt":

        return predict_yolo_pests(
            image_path=image_path,
            model_path=model_path,
            confidence_threshold=threshold,
        )

    # -----------------------------------------------------
    # PyTorch classifier
    # -----------------------------------------------------

    if extension == ".pth":

        device = get_device()

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        return predict_classifier_pest(
            image=image,
            model_path=model_path,
            device=device,
            confidence_threshold=threshold,
        )

    # -----------------------------------------------------
    # Unsupported
    # -----------------------------------------------------

    raise ValueError(
        "Unsupported pest model format: "
        f"{model_path.suffix}. "
        "Expected .pt or .pth."
    )


# =========================================================
# ENVIRONMENTAL RISK
# =========================================================

def calculate_environmental_risk(
    sensor: SensorReading,
) -> dict[str, Any]:
    """
    Prototype environmental heuristics.

    These values are operational indicators rather than
    agronomic disease-severity measurements.
    """

    water_stress = 0.0

    if sensor.soil_moisture_pct < 20:
        water_stress = min(
            100.0,
            (
                20.0
                - sensor.soil_moisture_pct
            )
            * 5.0,
        )

    elif sensor.soil_moisture_pct > 85:
        water_stress = min(
            100.0,
            (
                sensor.soil_moisture_pct
                - 85.0
            )
            * 3.0,
        )

    heat_stress = 0.0

    if sensor.air_temperature_c > 35:
        heat_stress = min(
            100.0,
            (
                sensor.air_temperature_c
                - 35.0
            )
            * 7.0,
        )

    waterlogging = 0.0

    if (
        sensor.soil_moisture_pct > 80
        and sensor.soil_ec_ms_cm >= 0
    ):
        waterlogging = min(
            100.0,
            (
                sensor.soil_moisture_pct
                - 80.0
            )
            * 4.0,
        )

    environmental_score = max(
        water_stress,
        heat_stress,
        waterlogging,
    )

    # Prototype fungal context.
    if (
        sensor.relative_humidity_pct >= 80
        and sensor.air_temperature_c >= 18
        and sensor.air_temperature_c <= 32
    ):
        fungal_environment = "elevated"

    elif (
        sensor.relative_humidity_pct >= 65
        and sensor.air_temperature_c >= 15
    ):
        fungal_environment = "watch"

    else:
        fungal_environment = "normal"

    return {
        "water_stress":
            round(
                float(
                    water_stress
                ),
                1,
            ),

        "heat_stress":
            round(
                float(
                    heat_stress
                ),
                1,
            ),

        "waterlogging":
            round(
                float(
                    waterlogging
                ),
                1,
            ),

        "overall_risk":
            round(
                float(
                    environmental_score
                ),
                1,
            ),

        "fungal_environment":
            fungal_environment,
    }


# =========================================================
# DIAGNOSTIC ATTENTION
# =========================================================

def calculate_diagnostic_attention(
    disease: dict[str, Any],
    nutrient: dict[str, Any],
    pests: list[dict[str, Any]],
) -> dict[str, float]:

    # -----------------------------------------------------
    # Disease
    # -----------------------------------------------------

    disease_attention = 0.0

    if disease.get(
        "available",
        False,
    ):

        confidence = float(
            disease.get(
                "confidence",
                0.0,
            )
        )

        disease_class = str(
            disease.get(
                "class",
                "",
            )
        ).lower()

        healthy = (
            "healthy"
            in disease_class
        )

        if not healthy:

            disease_attention = (
                25.0
                * confidence
            )

    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    nutrient_attention = 0.0

    if nutrient.get(
        "available",
        False,
    ):

        confidence = float(
            nutrient.get(
                "confidence",
                0.0,
            )
        )

        nutrient_class = str(
            nutrient.get(
                "class",
                "",
            )
        ).lower()

        healthy = (
            "healthy"
            in nutrient_class
        )

        if not healthy:

            nutrient_attention = (
                20.0
                * confidence
            )

    # -----------------------------------------------------
    # Pest
    # -----------------------------------------------------

    pest_attention = 0.0

    if pests:

        max_pest_confidence = max(
            float(
                pest.get(
                    "confidence",
                    0.0,
                )
            )
            for pest in pests
        )

        pest_attention = min(
            20.0,
            20.0
            * max_pest_confidence,
        )

    # -----------------------------------------------------
    # Combined
    # -----------------------------------------------------

    combined = min(
        100.0,
        (
            disease_attention
            + nutrient_attention
            + pest_attention
            * 1.05
        ),
    )

    return {
        "disease":
            round(
                disease_attention,
                1,
            ),

        "nutrient":
            round(
                nutrient_attention,
                1,
            ),

        "pest":
            round(
                pest_attention,
                1,
            ),

        "combined":
            round(
                combined,
                1,
            ),
    }


# =========================================================
# OVERALL RISK
# =========================================================

def calculate_overall_risk(
    environmental_risk: dict[str, Any],
    diagnostic_attention: dict[str, float],
) -> dict[str, Any]:

    environmental_score = float(
        environmental_risk.get(
            "overall_risk",
            0.0,
        )
    )

    diagnostic_score = float(
        diagnostic_attention.get(
            "combined",
            0.0,
        )
    )

    overall_score = (
        0.40
        * diagnostic_score
        + 0.60
        * environmental_score
    )

    # Keep the final score in [0, 100].
    overall_score = max(
        0.0,
        min(
            100.0,
            overall_score,
        ),
    )

    if overall_score < 25:
        level = "LOW"

    elif overall_score < 50:
        level = "MODERATE"

    elif overall_score < 75:
        level = "HIGH"

    else:
        level = "CRITICAL"

    return {
        "score":
            round(
                overall_score,
                1,
            ),

        "level":
            level,
    }


# =========================================================
# RECOMMENDATION
# =========================================================

def build_recommendation(
    disease: dict[str, Any],
    nutrient: dict[str, Any],
    pests: list[dict[str, Any]],
    quality: dict[str, Any],
) -> str:

    recommendations: list[str] = []

    # -----------------------------------------------------
    # Disease
    # -----------------------------------------------------

    if disease.get(
        "available",
        False,
    ):

        disease_class = str(
            disease.get(
                "class",
                "",
            )
        )

        confidence = float(
            disease.get(
                "confidence",
                0.0,
            )
        )

        if (
            "healthy"
            not in disease_class.lower()
            and confidence < 0.70
        ):

            recommendations.append(
                "Retake a closer, well-lit image "
                "of the affected leaf or plant to "
                "verify the disease finding."
            )

        elif (
            "healthy"
            not in disease_class.lower()
        ):

            recommendations.append(
                "Inspect the affected plant closely "
                "and verify the disease finding before "
                "targeted treatment."
            )

    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    if nutrient.get(
        "available",
        False,
    ):

        nutrient_class = str(
            nutrient.get(
                "class",
                "",
            )
        )

        confidence = float(
            nutrient.get(
                "confidence",
                0.0,
            )
        )

        if (
            "healthy"
            not in nutrient_class.lower()
        ):

            if confidence < 0.70:

                recommendations.append(
                    "Verify the suspected nutrient "
                    "deficiency before applying fertilizer."
                )

            else:

                recommendations.append(
                    "Verify the suspected nutrient "
                    "deficiency with field observations "
                    "or soil or plant testing before "
                    "applying fertilizer."
                )

    # -----------------------------------------------------
    # Pests
    # -----------------------------------------------------

    if pests:

        recommendations.append(
            "Inspect the plant and surrounding foliage "
            "for the detected pest."
        )

    # -----------------------------------------------------
    # Image quality
    # -----------------------------------------------------

    if not quality.get(
        "acceptable",
        False,
    ):

        recommendations.append(
            "Retake the image under better lighting "
            "and with the plant or leaf in clearer focus."
        )

    # -----------------------------------------------------
    # Default
    # -----------------------------------------------------

    if recommendations:

        return " ".join(
            recommendations
        )

    return (
        "Continue monitoring; "
        "no immediate intervention "
        "is indicated."
    )


# =========================================================
# WARNINGS
# =========================================================

def build_warnings(
    disease: dict[str, Any],
    nutrient: dict[str, Any],
    pests: list[dict[str, Any]],
    quality: dict[str, Any],
    components: dict[str, bool],
) -> list[str]:

    warnings: list[str] = []

    # -----------------------------------------------------
    # Disease confidence
    # -----------------------------------------------------

    if (
        disease.get(
            "available",
            False,
        )
        and disease.get(
            "status"
        )
        == "UNCERTAIN"
    ):

        warnings.append(
            "Disease prediction is uncertain."
        )

    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    if not components.get(
        "nutrient",
        False,
    ):

        warnings.append(
            "Nutrient analysis is not "
            "currently available for this crop."
        )

    elif (
        nutrient.get(
            "status"
        )
        == "UNCERTAIN"
    ):

        warnings.append(
            "Nutrient prediction is uncertain."
        )

    # -----------------------------------------------------
    # Pest
    # -----------------------------------------------------

    if not components.get(
        "pest",
        False,
    ):

        warnings.append(
            "Pest analysis is not currently "
            "available for this crop."
        )

    elif pests and any(
        float(
            pest.get(
                "confidence",
                0.0,
            )
        ) < 0.50
        for pest in pests
    ):

        warnings.append(
            "Some pest detections have low confidence."
        )

    # -----------------------------------------------------
    # Image quality
    # -----------------------------------------------------

    if not quality.get(
        "acceptable",
        False,
    ):

        warnings.append(
            "Image quality may affect "
            "prediction reliability."
        )

    return warnings


# =========================================================
# BUILD RESULT
# =========================================================

def build_result(
    image_path: Path,
    crop_name: str,
    quality: dict[str, Any],
    disease: dict[str, Any],
    nutrient: dict[str, Any],
    pests: list[dict[str, Any]],
    sensor: SensorReading,
    sensor_source: str = "manual",
) -> dict[str, Any]:

    environmental_risk = (
        calculate_environmental_risk(
            sensor
        )
    )

    diagnostic_attention = (
        calculate_diagnostic_attention(
            disease=disease,
            nutrient=nutrient,
            pests=pests,
        )
    )

    overall_risk = (
        calculate_overall_risk(
            environmental_risk=
                environmental_risk,

            diagnostic_attention=
                diagnostic_attention,
        )
    )

    components = (
        available_components(
            crop_name
        )
    )

    warnings = build_warnings(
        disease=disease,
        nutrient=nutrient,
        pests=pests,
        quality=quality,
        components=components,
    )

    recommendation = (
        build_recommendation(
            disease=disease,
            nutrient=nutrient,
            pests=pests,
            quality=quality,
        )
    )

    # =====================================================
    # IRRIGATION ADVISORY
    # =====================================================

    irrigation = calculate_irrigation(
        crop=crop_name,
        soil_moisture_pct=sensor.soil_moisture_pct,
        temperature_c=sensor.air_temperature_c,
        humidity_pct=sensor.relative_humidity_pct,
        waterlogging_score=float(
            environmental_risk.get(
                "waterlogging",
                0.0,
            )
        ),
    )

    irrigation_result = irrigation_to_dict(
        irrigation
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

        "sensors":
            asdict(
                sensor
            ),

        "environmental_risk": {
            "water_stress":
                float(
                    environmental_risk.get(
                        "water_stress",
                        0.0,
                    )
                ),

            "heat_stress":
                float(
                    environmental_risk.get(
                        "heat_stress",
                        0.0,
                    )
                ),

            "waterlogging":
                float(
                    environmental_risk.get(
                        "waterlogging",
                        0.0,
                    )
                ),

            "overall_risk":
                float(
                    environmental_risk.get(
                        "overall_risk",
                        0.0,
                    )
                ),

            "fungal_environment":
                environmental_risk.get(
                    "fungal_environment",
                    "normal",
                ),
        },

        "irrigation_advisory":
            irrigation_result,

        "diagnostic_attention": {
            "disease":
                diagnostic_attention[
                    "disease"
                ],

            "nutrient":
                diagnostic_attention[
                    "nutrient"
                ],

            "pest":
                diagnostic_attention[
                    "pest"
                ],

            "combined":
                diagnostic_attention[
                    "combined"
                ],
        },

        "overall_risk": {
            "score":
                overall_risk["score"],

            "level":
                overall_risk["level"],
        },

        "warnings":
            warnings,

        "recommendation":
            recommendation,

        "prototype_disclaimer": (
            "This is an engineering prototype. "
            "Model confidence indicates classifier "
            "certainty, not disease severity, nutrient "
            "severity, pest population, or crop-loss risk. "
            "Overall risk is a prototype operational-priority "
            "score based on environmental heuristics and "
            "available model findings."
        ),

        "sensor_source":
            sensor_source,

        "api_version":
            "0.6.0",
    }


# =========================================================
# MAIN SCAN
# =========================================================

def run_scan(
    image_path: Path,
    crop_name: str,
    sensor: SensorReading,
    pest_confidence: float = DEFAULT_PEST_CONFIDENCE,
):
    """
    Main entry point used by api.app.

    api.app expects:
        run_scan(
            image_path=...,
            crop_name=...,
            sensor=...,
            pest_confidence=...,
        )
    """

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )

    crop_name = (
        str(crop_name)
        .strip()
        .lower()
    )

    crop = get_crop(
        crop_name
    )

    components = available_components(
        crop_name
    )

    device = get_device()

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    print()

    print(
        f"Selected crop: {crop.name}"
    )

    print()

    print(
        "Available components:"
    )

    print(
        f"  Disease : "
        f"{components['disease']}"
    )

    print(
        f"  Nutrient: "
        f"{components['nutrient']}"
    )

    print(
        f"  Pest    : "
        f"{components['pest']}"
    )

    # -----------------------------------------------------
    # Load image
    # -----------------------------------------------------

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    quality = image_quality(
        image
    )

    # -----------------------------------------------------
    # Disease
    # -----------------------------------------------------

    print()

    print(
        "Disease analysis..."
    )

    disease = predict_disease(
        image=image,
        crop_name=crop_name,
        device=device,
    )

    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    print()

    if components["nutrient"]:

        print(
            "Nutrient analysis..."
        )

    else:

        print(
            "Nutrient model not available "
            "for this crop."
        )

    nutrient = predict_nutrient(
        image=image,
        crop_name=crop_name,
        device=device,
    )

    # -----------------------------------------------------
    # Pests
    # -----------------------------------------------------

    print()

    if components["pest"]:

        print(
            "Pest analysis..."
        )

        pests = predict_crop_pests(
            image_path=image_path,
            crop_name=crop_name,
            confidence_threshold=
                float(
                    pest_confidence
                ),
        )

    else:

        print(
            "Pest detector not available "
            "for this crop."
        )

        pests = []

    # -----------------------------------------------------
    # Build result
    # -----------------------------------------------------

    result = build_result(
        image_path=image_path,
        crop_name=crop_name,
        quality=quality,
        disease=disease,
        nutrient=nutrient,
        pests=pests,
        sensor=sensor,
        sensor_source="manual",
    )

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    # Keep the legacy payload intact while adding the versioned contract
    # envelope used by the API and downstream clients.
    from contracts.scan_result import ScanResult

    return ScanResult.from_legacy(result).legacy_payload()


# =========================================================
# FIELD SCAN WRAPPER
# =========================================================

def field_scan(
    image,
    crop,
    soil_moisture_pct=None,
    air_temperature_c=None,
    relative_humidity_pct=None,
    soil_temperature_c=None,
    soil_ph=None,
    soil_ec_ms_cm=None,
    pest_confidence=DEFAULT_PEST_CONFIDENCE,
):
    """
    General field-scan interface.

    Accepts an image path and raw sensor values.
    """

    image_path = Path(
        str(image)
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )

    values = [
        soil_moisture_pct,
        air_temperature_c,
        relative_humidity_pct,
        soil_temperature_c,
        soil_ph,
        soil_ec_ms_cm,
    ]

    if all(
        value is None
        for value in values
    ):

        # Deterministic prototype sensor values.
        sensor = SensorReading(
            soil_moisture_pct=40.0,
            air_temperature_c=27.0,
            relative_humidity_pct=55.0,
            soil_temperature_c=25.0,
            soil_ph=6.5,
            soil_ec_ms_cm=0.8,
        )

        sensor_source = "simulator"

    else:

        if not all(
            value is not None
            for value in values
        ):

            raise ValueError(
                "Provide all six sensor values "
                "or provide none."
            )

        sensor = SensorReading(
            soil_moisture_pct=
                float(
                    soil_moisture_pct
                ),

            air_temperature_c=
                float(
                    air_temperature_c
                ),

            relative_humidity_pct=
                float(
                    relative_humidity_c
                )
                if False
                else float(
                    relative_humidity_pct
                ),

            soil_temperature_c=
                float(
                    soil_temperature_c
                ),

            soil_ph=
                float(
                    soil_ph
                ),

            soil_ec_ms_cm=
                float(
                    soil_ec_ms_cm
                ),
        )

        sensor_source = "manual"

    result = run_scan(
        image_path=image_path,
        crop_name=str(
            crop
        ).lower(),
        sensor=sensor,
        pest_confidence=float(
            pest_confidence
        ),
    )

    result[
        "sensor_source"
    ] = sensor_source

    return result


# =========================================================
# CONSOLE REPORT
# =========================================================

def print_report(
    result: dict[str, Any],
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

    environment = result[
        "environmental_risk"
    ]

    attention = result[
        "diagnostic_attention"
    ]

    overall = result[
        "overall_risk"
    ]

    print()

    print(
        "=" * 70
    )

    print(
        "              SMART FARM FIELD SCAN v0.6"
    )

    print(
        "=" * 70
    )

    print()

    print(
        "CROP"
    )

    print(
        "-" * 70
    )

    print(
        result["crop"]
    )

    print()

    print(
        "IMAGE QUALITY"
    )

    print(
        "-" * 70
    )

    print(
        "Status:    "
        + (
            "ACCEPTABLE"
            if quality["acceptable"]
            else "REVIEW"
        )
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

    if quality.get(
        "problems"
    ):

        for problem in quality[
            "problems"
        ]:

            print(
                f"Warning: {problem}"
            )

    print()

    print(
        "MODEL FINDINGS"
    )

    print(
        "-" * 70
    )

    # -----------------------------------------------------
    # Disease
    # -----------------------------------------------------

    if disease.get(
        "available",
        False,
    ):

        print(
            f"Disease:  "
            f"{disease['class']} "
            f"({disease['confidence']:.2%}) "
            f"[{disease['status']}]"
        )

        alternatives = disease.get(
            "top_predictions",
            [],
        )

        if len(
            alternatives
        ) > 1:

            print(
                "Top predictions:"
            )

            for index, prediction in enumerate(
                alternatives,
                start=1,
            ):

                print(
                    f"  {index}. "
                    f"{prediction.get('class', 'Unknown')} "
                    f"— "
                    f"{float(prediction.get('confidence', 0)):.2%}"
                )

    else:

        print(
            "Disease: NOT AVAILABLE"
        )

    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    if nutrient.get(
        "available",
        False,
    ):

        print(
            f"Nutrient: "
            f"{nutrient['class']} "
            f"({nutrient['confidence']:.2%}) "
            f"[{nutrient['status']}]"
        )

        alternatives = nutrient.get(
            "top_predictions",
            [],
        )

        if len(
            alternatives
        ) > 1:

            print(
                "Top predictions:"
            )

            for index, prediction in enumerate(
                alternatives,
                start=1,
            ):

                print(
                    f"  {index}. "
                    f"{prediction.get('class', 'Unknown')} "
                    f"— "
                    f"{float(prediction.get('confidence', 0)):.2%}"
                )

    else:

        print(
            "Nutrient: NOT AVAILABLE"
        )

    # -----------------------------------------------------
    # Pests
    # -----------------------------------------------------

    if not pests:

        print(
            "Pests:    None above threshold"
        )

    else:

        print(
            f"Pests:    {len(pests)}"
        )

        for index, pest in enumerate(
            pests,
            start=1,
        ):

            pest_class = pest.get(
                "class",
                "Unknown",
            )

            pest_confidence = float(
                pest.get(
                    "confidence",
                    0.0,
                )
            )

            bbox = pest.get(
                "bbox"
            )

            if bbox is not None:

                print(
                    f"  {index}. "
                    f"{pest_class} "
                    f"({pest_confidence:.2%}) "
                    f"bbox={bbox}"
                )

            else:

                print(
                    f"  {index}. "
                    f"{pest_class} "
                    f"({pest_confidence:.2%}) "
                    f"[classifier]"
                )

    # -----------------------------------------------------
    # Sensors
    # -----------------------------------------------------

    print()

    print(
        "SENSORS"
    )

    print(
        "-" * 70
    )

    print(
        f"Soil moisture: "
        f"{sensors['soil_moisture_pct']:.1f}%"
    )

    print(
        f"Air temperature: "
        f"{sensors['air_temperature_c']:.1f} °C"
    )

    print(
        f"Humidity: "
        f"{sensors['relative_humidity_pct']:.1f}%"
    )

    print(
        f"Soil temperature: "
        f"{sensors['soil_temperature_c']:.1f} °C"
    )

    print(
        f"Soil pH: "
        f"{sensors['soil_ph']:.2f}"
    )

    print(
        f"Soil EC: "
        f"{sensors['soil_ec_ms_cm']:.2f} mS/cm"
    )

    # -----------------------------------------------------
    # Environment
    # -----------------------------------------------------

    print()

    print(
        "ENVIRONMENTAL RISK"
    )

    print(
        "-" * 70
    )

    print(
        f"Water stress: "
        f"{environment['water_stress']:.1f}"
    )

    print(
        f"Heat stress: "
        f"{environment['heat_stress']:.1f}"
    )

    print(
        f"Waterlogging: "
        f"{environment['waterlogging']:.1f}"
    )

    print(
        f"Overall environmental risk: "
        f"{environment['overall_risk']:.1f}"
    )

    print(
        f"Fungal environment: "
        f"{environment['fungal_environment']}"
    )

    # -----------------------------------------------------
    # Diagnostic attention
    # -----------------------------------------------------

    print()

    print(
        "DIAGNOSTIC ATTENTION"
    )

    print(
        "-" * 70
    )

    print(
        f"Disease : "
        f"{attention['disease']:.1f}"
    )

    print(
        f"Nutrient: "
        f"{attention['nutrient']:.1f}"
    )

    print(
        f"Pest    : "
        f"{attention['pest']:.1f}"
    )

    print(
        f"Combined: "
        f"{attention['combined']:.1f}"
    )

    # -----------------------------------------------------
    # Overall
    # -----------------------------------------------------

    print()

    print(
        "OVERALL RISK"
    )

    print(
        "-" * 70
    )

    print(
        f"Score: "
        f"{overall['score']:.1f}/100"
    )

    print(
        f"Level: "
        f"{overall['level']}"
    )

    # -----------------------------------------------------
    # Warnings
    # -----------------------------------------------------

    if result.get(
        "warnings"
    ):

        print()

        print(
            "WARNINGS"
        )

        print(
            "-" * 70
        )

        for warning in result[
            "warnings"
        ]:

            print(
                f"- {warning}"
            )

    # -----------------------------------------------------
    # Recommendation
    # -----------------------------------------------------

    print()

    print(
        "RECOMMENDATION"
    )

    print(
        "-" * 70
    )

    print(
        result[
            "recommendation"
        ]
    )

    print()

    print(
        result[
            "prototype_disclaimer"
        ]
    )


# =========================================================
# COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Smart Farm multi-crop "
            "field scanner v0.6."
        )
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to plant image.",
    )

    parser.add_argument(
        "--crop",
        required=True,
        type=str,
        help=(
            "Crop name. Examples: "
            "rice, tomato, corn, potato, "
            "banana, strawberry."
        ),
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
        default=DEFAULT_PEST_CONFIDENCE,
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

    crop_name = (
        args.crop
        .strip()
        .lower()
    )

    get_crop(
        crop_name
    )

    sensor_values = [
        args.soil_moisture,
        args.temperature,
        args.humidity,
        args.soil_temperature,
        args.ph,
        args.ec,
    ]

    if all(
        value is None
        for value in sensor_values
    ):

        print(
            "Using simulated sensor reading..."
        )

        sensor = SensorReading(
            soil_moisture_pct=40.0,
            air_temperature_c=27.0,
            relative_humidity_pct=55.0,
            soil_temperature_c=25.0,
            soil_ph=6.5,
            soil_ec_ms_cm=0.8,
        )

        sensor_source = "simulator"

    else:

        if not all(
            value is not None
            for value in sensor_values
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
                float(
                    args.soil_moisture
                ),

            air_temperature_c=
                float(
                    args.temperature
                ),

            relative_humidity_pct=
                float(
                    args.humidity
                ),

            soil_temperature_c=
                float(
                    args.soil_temperature
                ),

            soil_ph=
                float(
                    args.ph
                ),

            soil_ec_ms_cm=
                float(
                    args.ec
                ),
        )

        sensor_source = "manual"

    result = run_scan(
        image_path=image_path,
        crop_name=crop_name,
        sensor=sensor,
        pest_confidence=args.pest_conf,
    )

    result[
        "sensor_source"
    ] = sensor_source

    print_report(
        result
    )

    # -----------------------------------------------------
    # Save scan JSON
    # -----------------------------------------------------

    output_dir = (
        PROJECT_ROOT
        / "models"
        / "field_scan_v0_6"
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
            f"{crop_name}_field_scan.json"
        )
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )

    print()

    print(
        f"JSON saved to: "
        f"{output_path}"
    )


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()