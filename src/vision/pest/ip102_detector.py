from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from ultralytics import YOLO


PROJECT_ROOT = (
    Path(__file__).resolve().parents[3]
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "pest_detector_v0_2"
    / "yolo11n_ip102_v2"
    / "weights"
    / "best.pt"
)


# =========================================================
# IP102 CLASS NAMES
# =========================================================

IP102_CLASSES = {
    0: "rice leaf roller",
    1: "paddy stem maggot",
    2: "asiatic rice borer",
    3: "yellow rice borer",
    4: "rice gall midge",
    5: "Rice Stemfly",
    6: "brown plant hopper",
    7: "white backed plant hopper",
    8: "small brown plant hopper",
    9: "rice water weevil",
    10: "red spider",
    11: "corn borer",
    12: "army worm",
    13: "aphids",
    14: "peach borer",
    15: "longlegged spider mite",
    16: "Brevipoalpus lewisi McGregor",
    17: "Ampelophaga",
    18: "Cicadella viridis",
    19: "Tetradacus c Bactrocera minax",
    20: "Bactrocera tsuneonis",
    21: "Mango flat beak leafhopper",
    22: "Sternochetus frigidus",
}


# =========================================================
# CROP-SPECIFIC FILTERING
# =========================================================

IP102_CROP_CLASSES = {
    "rice": {
        "rice leaf roller",
        "paddy stem maggot",
        "asiatic rice borer",
        "yellow rice borer",
        "rice gall midge",
        "Rice Stemfly",
        "brown plant hopper",
        "white backed plant hopper",
        "small brown plant hopper",
        "rice water weevil",
    },

    "corn": {
        "corn borer",
        "army worm",
        "aphids",
        "red spider",
        "longlegged spider mite",
    },

    "grape": {
        "Brevipoalpus lewisi McGregor",
        "Ampelophaga",
    },

    "peach": {
        "peach borer",
    },

    "mango": {
        "Mango flat beak leafhopper",
        "Sternochetus frigidus",
    },

    "citrus": {
        "Tetradacus c Bactrocera minax",
        "Bactrocera tsuneonis",
    },

    "apple": {
        "red spider",
        "aphids",
        "longlegged spider mite",
    },

    "potato": {
        "red spider",
        "aphids",
        "army worm",
    },
}


DEFAULT_CONFIDENCE = 0.50


# =========================================================
# LOAD MODEL
# =========================================================

_MODEL: YOLO | None = None


def get_model() -> YOLO:

    global _MODEL

    if _MODEL is None:

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                "IP102 detector checkpoint "
                f"not found:\n{MODEL_PATH}"
            )

        _MODEL = YOLO(
            str(MODEL_PATH)
        )

    return _MODEL


# =========================================================
# DETECTION
# =========================================================

def detect_ip102(
    image: Image.Image,
    crop: str,
    confidence: float = DEFAULT_CONFIDENCE,
) -> list[dict[str, Any]]:

    model = get_model()

    rgb_image = image.convert(
        "RGB"
    )


    device = (
        0
        if torch.cuda.is_available()
        else "cpu"
    )

    results = model.predict(
        source=rgb_image,
        conf=confidence,
        verbose=False,
        device=device,
    )


    if not results:

        return []


    result = results[0]


    if result.boxes is None:

        return []


    detections = []

    allowed_classes = IP102_CROP_CLASSES.get(
        crop.strip().lower()
    )

    for box in result.boxes:

        cls_tensor = box.cls
        conf_tensor = box.conf
        xyxy_tensor = box.xyxy

        if (
            cls_tensor is None
            or conf_tensor is None
            or xyxy_tensor is None
        ):
            continue

        class_id = int(
            cls_tensor[0].item()
        )

        confidence_value = float(
            conf_tensor[0].item()
        )

        class_name = IP102_CLASSES.get(
            class_id
        )

        if class_name is None:
            continue

        if (
            allowed_classes is not None
            and class_name not in allowed_classes
        ):
            continue

        bbox = [
            round(
                float(v),
                2,
            )
            for v in xyxy_tensor[0].tolist()
        ]

        detections.append(
            {
                "class": class_name,
                "confidence": confidence_value,
                "bbox": bbox,
                "source": "ip102",
            }
        )


    detections.sort(
        key=lambda item:
            item["confidence"],
        reverse=True,
    )


    return detections


# =========================================================
# SUMMARY
# =========================================================

def summarize_detections(
    detections: list[dict[str, Any]],
) -> dict[str, Any]:

    if not detections:

        return {
            "available": True,
            "detections": [],
            "pest_count": 0,
            "top_pest": None,
            "top_confidence": 0.0,
            "source": "ip102",
        }


    top = detections[0]


    return {
        "available": True,

        "detections":
            detections,

        "pest_count":
            len(detections),

        "top_pest":
            top["class"],

        "top_confidence":
            top["confidence"],

        "source":
            "ip102",
    }


# =========================================================
# SELF TEST
# =========================================================

def model_info() -> dict[str, Any]:

    model = get_model()

    return {
        "model_path":
            str(MODEL_PATH),

        "classes":
            IP102_CLASSES,

        "class_count":
            len(IP102_CLASSES),

        "model_names":
            getattr(
                model,
                "names",
                None,
            ),
    }