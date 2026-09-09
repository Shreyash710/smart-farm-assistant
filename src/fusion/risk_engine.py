from __future__ import annotations

from typing import Any


# =========================================================
# Basic helpers
# =========================================================

def clamp(
    value: float,
    lo: float = 0.0,
    hi: float = 100.0,
) -> float:
    return max(
        lo,
        min(
            hi,
            value,
        ),
    )


def _is_healthy_label(
    label: str,
) -> bool:
    """
    Identify common Healthy class names across crops.
    """

    text = (
        str(label)
        .strip()
        .lower()
    )

    return (
        text == "healthy"
        or "___healthy" in text
        or text.endswith(" healthy")
        or text.endswith("_healthy")
    )


# =========================================================
# Environmental risk
# =========================================================

def score_environment(
    sensor: dict[str, float],
) -> dict[str, Any]:
    """
    Calculate prototype environmental risk.

    IMPORTANT:
    These are heuristic indicators only. They are not
    agronomic severity measurements.
    """

    moisture = float(
        sensor.get(
            "soil_moisture_pct",
            0.0,
        )
    )

    temperature = float(
        sensor.get(
            "air_temperature_c",
            0.0,
        )
    )

    humidity = float(
        sensor.get(
            "relative_humidity_pct",
            0.0,
        )
    )

    # -----------------------------------------------------
    # Water stress
    # -----------------------------------------------------

    water_stress = clamp(
        (
            35.0
            - moisture
        )
        * 3.2
    )

    # -----------------------------------------------------
    # Heat stress
    # -----------------------------------------------------

    heat_stress = clamp(
        (
            temperature
            - 30.0
        )
        * 10.0
    )

    # -----------------------------------------------------
    # Waterlogging
    # -----------------------------------------------------

    waterlogging = clamp(
        (
            moisture
            - 60.0
        )
        * 3.0
    )

    # -----------------------------------------------------
    # Combined environmental score
    # -----------------------------------------------------

    overall = round(
        (
            0.45
            * water_stress
        )
        + (
            0.35
            * heat_stress
        )
        + (
            0.20
            * waterlogging
        ),
        1,
    )

    # -----------------------------------------------------
    # Fungal environmental context
    # -----------------------------------------------------

    fungal_environment = (
        "elevated"
        if (
            humidity >= 80.0
            and temperature >= 24.0
        )
        else "normal"
    )

    return {
        "water_stress":
            round(
                water_stress,
                1,
            ),

        "heat_stress":
            round(
                heat_stress,
                1,
            ),

        "waterlogging":
            round(
                waterlogging,
                1,
            ),

        "overall_risk":
            overall,

        "fungal_environment":
            fungal_environment,
    }


# =========================================================
# Diagnostic attention
# =========================================================

def diagnostic_attention(
    disease: dict[str, Any],
    nutrient: dict[str, Any],
    pests: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Convert available model findings into operational
    attention values.

    This is NOT disease severity, nutrient severity,
    or pest population.

    Disease:
        Healthy              -> 0
        Confident finding    -> 25
        Uncertain finding    -> 10

    Nutrient:
        Healthy              -> 0
        Confident deficiency -> 20
        Uncertain deficiency -> 8

    Unavailable nutrient:
        -> 0

    Pests:
        Confidence >= 0.80   -> 8 each
        Confidence >= 0.60   -> 5 each
        Otherwise             -> 2 each

    Pest attention is capped at 20.
    """

    # =====================================================
    # Disease
    # =====================================================

    disease_available = disease.get(
        "available",
        True,
    )

    if not disease_available:

        disease_score = 0.0

    else:

        disease_class = str(
            disease.get(
                "class",
                "",
            )
        )

        disease_status = str(
            disease.get(
                "status",
                "UNKNOWN",
            )
        ).upper()

        if not disease_class:

            disease_score = 0.0

        elif _is_healthy_label(
            disease_class
        ):

            disease_score = 0.0

        elif disease_status == "CONFIDENT":

            disease_score = 25.0

        elif disease_status == "UNCERTAIN":

            disease_score = 10.0

        else:

            disease_score = 5.0

    # =====================================================
    # Nutrient
    # =====================================================

    nutrient_available = nutrient.get(
        "available",
        True,
    )

    if not nutrient_available:

        # Very important:
        # an unavailable model contributes ZERO.
        nutrient_score = 0.0

    else:

        nutrient_class = str(
            nutrient.get(
                "class",
                "",
            )
        )

        nutrient_status = str(
            nutrient.get(
                "status",
                "UNKNOWN",
            )
        ).upper()

        if not nutrient_class:

            nutrient_score = 0.0

        elif _is_healthy_label(
            nutrient_class
        ):

            nutrient_score = 0.0

        elif nutrient_status == "CONFIDENT":

            nutrient_score = 20.0

        elif nutrient_status == "UNCERTAIN":

            nutrient_score = 8.0

        else:

            nutrient_score = 4.0

    # =====================================================
    # Pests
    # =====================================================

    pest_score = 0.0

    for pest in pests:

        confidence = float(
            pest.get(
                "confidence",
                0.0,
            )
        )

        if confidence >= 0.80:

            contribution = 8.0

        elif confidence >= 0.60:

            contribution = 5.0

        else:

            contribution = 2.0

        pest_score += contribution

    pest_score = clamp(
        pest_score,
        0.0,
        20.0,
    )

    return {
        "disease_attention":
            round(
                disease_score,
                1,
            ),

        "nutrient_attention":
            round(
                nutrient_score,
                1,
            ),

        "pest_attention":
            round(
                pest_score,
                1,
            ),
    }


# =========================================================
# Overall risk
# =========================================================

def score_risks(
    sensor: dict[str, float],
    disease: dict[str, Any] | None = None,
    nutrient: dict[str, Any] | None = None,
    pests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Combine environmental conditions and available model
    findings into a prototype operational-priority score.

    Environmental risk:
        60%

    Diagnostic attention:
        40%

    IMPORTANT:
    This score is NOT disease severity or expected crop loss.
    """

    disease = (
        disease
        if disease is not None
        else {}
    )

    nutrient = (
        nutrient
        if nutrient is not None
        else {}
    )

    pests = (
        pests
        if pests is not None
        else []
    )

    # -----------------------------------------------------
    # Environment
    # -----------------------------------------------------

    environment = score_environment(
        sensor
    )

    # -----------------------------------------------------
    # Diagnostic findings
    # -----------------------------------------------------

    attention = diagnostic_attention(
        disease=disease,
        nutrient=nutrient,
        pests=pests,
    )

    diagnostic_total = (
        attention[
            "disease_attention"
        ]
        + attention[
            "nutrient_attention"
        ]
        + attention[
            "pest_attention"
        ]
    )

    # Maximum:
    # disease = 25
    # nutrient = 20
    # pest = 20
    # total = 65
    diagnostic_total = clamp(
        diagnostic_total,
        0.0,
        65.0,
    )

    diagnostic_normalized = (
        diagnostic_total
        / 65.0
        * 100.0
    )

    # -----------------------------------------------------
    # Overall score
    # -----------------------------------------------------

    overall = round(
        (
            0.60
            * environment[
                "overall_risk"
            ]
        )
        + (
            0.40
            * diagnostic_normalized
        ),
        1,
    )

    # -----------------------------------------------------
    # Risk level
    # -----------------------------------------------------

    if overall >= 70.0:

        level = "HIGH"

    elif overall >= 40.0:

        level = "MODERATE"

    else:

        level = "LOW"

    return {
        "water_stress":
            environment[
                "water_stress"
            ],

        "heat_stress":
            environment[
                "heat_stress"
            ],

        "waterlogging":
            environment[
                "waterlogging"
            ],

        "fungal_environment":
            environment[
                "fungal_environment"
            ],

        "environmental_risk":
            environment[
                "overall_risk"
            ],

        "disease_attention":
            attention[
                "disease_attention"
            ],

        "nutrient_attention":
            attention[
                "nutrient_attention"
            ],

        "pest_attention":
            attention[
                "pest_attention"
            ],

        "diagnostic_attention":
            round(
                diagnostic_normalized,
                1,
            ),

        "overall_risk":
            overall,

        "overall_level":
            level,
    }


# =========================================================
# Recommendation engine
# =========================================================

def recommendation(
    risk: dict[str, Any],
    disease: dict[str, Any] | None = None,
    nutrient: dict[str, Any] | None = None,
    pests: list[dict[str, Any]] | None = None,
) -> str:
    """
    Generate conservative recommendations.

    Recommendations are verification-oriented rather than
    prescribing a treatment or fertilizer dose.
    """

    disease = (
        disease
        if disease is not None
        else {}
    )

    nutrient = (
        nutrient
        if nutrient is not None
        else {}
    )

    pests = (
        pests
        if pests is not None
        else []
    )

    actions: list[str] = []

    # =====================================================
    # Environmental recommendations
    # =====================================================

    if risk.get(
        "water_stress",
        0.0,
    ) >= 60.0:

        actions.append(
            "Inspect soil moisture and consider irrigation soon."
        )

    if risk.get(
        "heat_stress",
        0.0,
    ) >= 60.0:

        actions.append(
            "Monitor for heat stress and avoid unnecessary midday irrigation."
        )

    if risk.get(
        "waterlogging",
        0.0,
    ) >= 60.0:

        actions.append(
            "Check drainage and avoid additional irrigation until excess moisture falls."
        )

    # =====================================================
    # Disease recommendation
    # =====================================================

    disease_available = disease.get(
        "available",
        True,
    )

    disease_class = str(
        disease.get(
            "class",
            "",
        )
    )

    disease_status = str(
        disease.get(
            "status",
            "",
        )
    ).upper()

    if (
        disease_available
        and disease_class
        and not _is_healthy_label(
            disease_class
        )
    ):

        if disease_status == "CONFIDENT":

            actions.append(
                "Inspect the affected plant closely and verify the disease finding before targeted treatment."
            )

        elif disease_status == "UNCERTAIN":

            actions.append(
                "Retake a closer, well-lit image of the affected leaf or plant to verify the disease finding."
            )

    # =====================================================
    # Nutrient recommendation
    # =====================================================

    nutrient_available = nutrient.get(
        "available",
        True,
    )

    nutrient_class = str(
        nutrient.get(
            "class",
            "",
        )
    )

    nutrient_status = str(
        nutrient.get(
            "status",
            "",
        )
    ).upper()

    if (
        nutrient_available
        and nutrient_class
        and not _is_healthy_label(
            nutrient_class
        )
    ):

        if nutrient_status == "CONFIDENT":

            actions.append(
                "Verify the suspected nutrient deficiency with field observations or soil or plant testing before applying fertilizer."
            )

        elif nutrient_status == "UNCERTAIN":

            actions.append(
                "Verify the suspected nutrient deficiency before applying fertilizer."
            )

    # =====================================================
    # Pest recommendation
    # =====================================================

    if pests:

        high_confidence_pest = any(
            float(
                pest.get(
                    "confidence",
                    0.0,
                )
            ) >= 0.80
            for pest in pests
        )

        if high_confidence_pest:

            actions.append(
                "Inspect the plant and surrounding foliage for the detected pest."
            )

        else:

            actions.append(
                "Verify the pest detection with a closer image."
            )

    # =====================================================
    # Fallback
    # =====================================================

    if not actions:

        actions.append(
            "Continue monitoring; no immediate intervention is indicated."
        )

    return " ".join(
        actions
    )


# =========================================================
# Self-test
# =========================================================

if __name__ == "__main__":

    normal_sensor = {
        "soil_moisture_pct": 40.0,
        "air_temperature_c": 27.0,
        "relative_humidity_pct": 55.0,
        "soil_temperature_c": 25.0,
        "soil_ph": 6.5,
        "soil_ec_ms_cm": 0.8,
    }

    healthy_disease = {
        "available": True,
        "class": "Healthy",
        "confidence": 0.95,
        "status": "CONFIDENT",
    }

    unavailable_nutrient = {
        "available": False,
        "class": None,
        "confidence": None,
        "status": "NOT_AVAILABLE",
    }

    result = score_risks(
        sensor=normal_sensor,
        disease=healthy_disease,
        nutrient=unavailable_nutrient,
        pests=[],
    )

    print(
        "Risk engine self-test:"
    )

    print(
        result
    )

    print()

    print(
        "Recommendation:"
    )

    print(
        recommendation(
            risk=result,
            disease=healthy_disease,
            nutrient=unavailable_nutrient,
            pests=[],
        )
    )