from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# =========================================================
# MODEL BUNDLE
# =========================================================

@dataclass(frozen=True)
class CropModels:
    name: str

    disease_model: Path | None

    nutrient_model: Path | None = None

    pest_model: Path | None = None


# =========================================================
# CROP REGISTRY
# =========================================================

CROPS = {

    # =====================================================
    # TOMATO
    # Disease + Nutrient + Pest
    # =====================================================

    "tomato": CropModels(
        name="Tomato",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "tomato_v0_2"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "tomato_nutrient_v0_1"
            / "best_model.pth"
        ),

        pest_model=None,
    ),


    # =====================================================
    # RICE
    # Disease + Nutrient + Pest
    # =====================================================

    "rice": CropModels(
        name="Rice",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "rice_disease_v0_1"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "rice_nutrient_v0_1"
            / "best_model.pth"
        ),

        pest_model=(
            PROJECT_ROOT
            / "runs"
            / "detect"
            / "models"
            / "rice_pest_detector_v0_1"
            / "yolo11n_ip102-3"
            / "weights"
            / "best.pt"
        ),
    ),


    # =====================================================
    # APPLE
    # Disease only
    # =====================================================

    "apple": CropModels(
        name="Apple",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "apple"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # CORN
    # Disease + Nutrient
    # =====================================================

    "corn": CropModels(
        name="Corn",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "corn"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_nutrient"
            / "maize"
            / "best_model.pth"
        ),

        pest_model=None,
    ),


    # =====================================================
    # POTATO
    # Disease only
    # =====================================================

    "potato": CropModels(
        name="Potato",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "potato"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # GRAPE
    # Disease + Nutrient
    # =====================================================

    "grape": CropModels(
        name="Grape",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "grape"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_nutrient"
            / "grape_v2"
            / "best_model.pth"
        ),

        pest_model=None,
    ),


    # =====================================================
    # BELL PEPPER
    # Disease only
    # =====================================================

    "bell_pepper": CropModels(
        name="Bell Pepper",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "bell_pepper"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # STRAWBERRY
    # Disease + Nutrient
    # =====================================================

    "strawberry": CropModels(
        name="Strawberry",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "strawberry"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_nutrient"
            / "strawberry_v2"
            / "best_model.pth"
        ),

        pest_model=None,
    ),


    # =====================================================
    # PEACH
    # Disease only
    # =====================================================

    "peach": CropModels(
        name="Peach",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "peach"
            / "best_model.pth"
        ),

        nutrient_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_nutrient"
            / "peach"
            / "best_model.pth"
        ),

        pest_model=None,
    ),


    # =====================================================
    # CHERRY
    # Disease only
    # =====================================================

    "cherry": CropModels(
        name="Cherry",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "cherry"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # MANGO
    # Disease + Pest
    # Nutrient intentionally disabled.
    # =====================================================

    "mango": CropModels(
        name="Mango",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "mango"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # CITRUS
    # Disease + Pest
    # Nutrient intentionally disabled.
    # =====================================================

    "citrus": CropModels(
        name="Citrus",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "citrus"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=None,
    ),


    # =====================================================
    # BANANA
    # Disease + Pest
    #
    # Nutrient intentionally disabled.
    # =====================================================

    "banana": CropModels(
        name="Banana",

        disease_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_disease"
            / "banana"
            / "best_model.pth"
        ),

        nutrient_model=None,

        pest_model=(
            PROJECT_ROOT
            / "models"
            / "multi_crop_pest"
            / "banana"
            / "best.pt"
        ),
    ),
}


# =========================================================
# GET CROP
# =========================================================

def get_crop(
    crop: str,
) -> CropModels:

    crop_key = (
        crop
        .strip()
        .lower()
    )

    if crop_key not in CROPS:

        available = ", ".join(
            sorted(
                CROPS.keys()
            )
        )

        raise ValueError(
            f"Unsupported crop '{crop}'. "
            f"Available crops: {available}"
        )

    return CROPS[
        crop_key
    ]


# =========================================================
# LIST CROPS
# =========================================================

def list_crops() -> list[str]:

    return sorted(
        CROPS.keys()
    )


# =========================================================
# VALIDATE MODELS
# =========================================================

def validate_crop_models(
    crop: str,
) -> list[str]:

    bundle = get_crop(
        crop
    )

    missing: list[str] = []


    # -----------------------------------------------------
    # Disease
    # -----------------------------------------------------

    if bundle.disease_model is None:

        missing.append(
            "disease: not configured"
        )

    elif not bundle.disease_model.exists():

        missing.append(
            f"disease: {bundle.disease_model}"
        )


    # -----------------------------------------------------
    # Nutrient
    # -----------------------------------------------------

    if (
        bundle.nutrient_model is not None
        and not bundle.nutrient_model.exists()
    ):

        missing.append(
            f"nutrient: {bundle.nutrient_model}"
        )


    # -----------------------------------------------------
    # Pest
    # -----------------------------------------------------

    if (
        bundle.pest_model is not None
        and not bundle.pest_model.exists()
    ):

        missing.append(
            f"pest: {bundle.pest_model}"
        )


    return missing


# =========================================================
# AVAILABLE COMPONENTS
# =========================================================

def available_components(
    crop: str,
) -> dict[str, bool]:

    bundle = get_crop(
        crop
    )

    crop_key = (
        crop
        .strip()
        .lower()
    )

    shared_ip102_crops = {
        "rice",
        "corn",
        "grape",
        "apple",
        "potato",
        "peach",
        "mango",
        "citrus",
    }

    dedicated_pest_available = (
        bundle.pest_model is not None
        and bundle.pest_model.exists()
    )

    shared_pest_available = (
        crop_key in shared_ip102_crops
    )

    return {
        "disease": (
            bundle.disease_model is not None
            and bundle.disease_model.exists()
        ),

        "nutrient": (
            bundle.nutrient_model is not None
            and bundle.nutrient_model.exists()
        ),

        "pest": (
            dedicated_pest_available
            or shared_pest_available
        ),
    }


# =========================================================
# CROP SUMMARY
# =========================================================

def crop_summary(
    crop: str,
) -> dict:

    bundle = get_crop(
        crop
    )

    components = available_components(
        crop
    )

    return {
        "crop":
            crop,

        "name":
            bundle.name,

        "components":
            components,

        "disease_model": (
            str(
                bundle.disease_model
            )
            if bundle.disease_model is not None
            else None
        ),

        "nutrient_model": (
            str(
                bundle.nutrient_model
            )
            if bundle.nutrient_model is not None
            else None
        ),

        "pest_model": (
            str(
                bundle.pest_model
            )
            if bundle.pest_model is not None
            else None
        ),
    }


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":

    print(
        "Registered crops:"
    )

    print()

    for crop_name in list_crops():

        summary = crop_summary(
            crop_name
        )

        components = summary[
            "components"
        ]

        print(
            f"{crop_name:15s} "
            f"disease={components['disease']} "
            f"nutrient={components['nutrient']} "
            f"pest={components['pest']}"
        )

        missing = validate_crop_models(
            crop_name
        )

        if missing:

            print(
                "  Missing:"
            )

            for item in missing:

                print(
                    f"    - {item}"
                )