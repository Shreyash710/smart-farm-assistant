from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# =========================================================
# IRRIGATION ADVISORY
# =========================================================

@dataclass(frozen=True)
class IrrigationDecision:
    """
    Result of the irrigation decision engine.

    This is a prototype operational advisory.
    It is not an agronomic prescription.
    """

    status: str
    score: float
    reason: str

    irrigate: bool
    avoid_irrigation: bool

    soil_moisture_pct: float
    temperature_c: float
    humidity_pct: float

    crop: str

    details: dict[str, Any]


# =========================================================
# CROP MOISTURE PROFILES
# =========================================================

# Prototype operational thresholds.
# These should not be interpreted as crop-specific
# agronomic recommendations.

CROP_PROFILES: dict[str, dict[str, float]] = {

    "banana": {
        "dry": 28.0,
        "monitor": 38.0,
        "target": 55.0,
        "waterlogging": 80.0,
    },

    "rice": {
        "dry": 35.0,
        "monitor": 50.0,
        "target": 65.0,
        "waterlogging": 85.0,
    },

    "tomato": {
        "dry": 30.0,
        "monitor": 42.0,
        "target": 58.0,
        "waterlogging": 80.0,
    },

    "strawberry": {
        "dry": 30.0,
        "monitor": 42.0,
        "target": 58.0,
        "waterlogging": 78.0,
    },

    "corn": {
        "dry": 30.0,
        "monitor": 42.0,
        "target": 58.0,
        "waterlogging": 80.0,
    },

    "potato": {
        "dry": 30.0,
        "monitor": 42.0,
        "target": 58.0,
        "waterlogging": 80.0,
    },

    "apple": {
        "dry": 28.0,
        "monitor": 40.0,
        "target": 55.0,
        "waterlogging": 78.0,
    },

    "grape": {
        "dry": 26.0,
        "monitor": 38.0,
        "target": 52.0,
        "waterlogging": 78.0,
    },

    "peach": {
        "dry": 28.0,
        "monitor": 40.0,
        "target": 55.0,
        "waterlogging": 78.0,
    },

    "cherry": {
        "dry": 28.0,
        "monitor": 40.0,
        "target": 55.0,
        "waterlogging": 78.0,
    },

    "bell_pepper": {
        "dry": 30.0,
        "monitor": 42.0,
        "target": 58.0,
        "waterlogging": 80.0,
    },
}


# =========================================================
# DEFAULT PROFILE
# =========================================================

DEFAULT_PROFILE: dict[str, float] = {
    "dry": 30.0,
    "monitor": 42.0,
    "target": 58.0,
    "waterlogging": 80.0,
}


# =========================================================
# HELPERS
# =========================================================

def _clamp(
    value: float,
    lower: float,
    upper: float,
) -> float:
    return max(
        lower,
        min(
            upper,
            value,
        ),
    )


def _profile_for_crop(
    crop: str,
) -> dict[str, float]:

    crop_key = (
        crop
        .strip()
        .lower()
    )

    return CROP_PROFILES.get(
        crop_key,
        DEFAULT_PROFILE,
    )


# =========================================================
# MAIN DECISION ENGINE
# =========================================================

def calculate_irrigation(
    crop: str,
    soil_moisture_pct: float,
    temperature_c: float,
    humidity_pct: float,
    waterlogging_score: float = 0.0,
) -> IrrigationDecision:
    """
    Calculate a prototype irrigation advisory.

    Inputs:
        crop:
            Crop name.

        soil_moisture_pct:
            Soil moisture in percent.

        temperature_c:
            Air temperature in Celsius.

        humidity_pct:
            Relative humidity in percent.

        waterlogging_score:
            Existing environmental waterlogging
            score, expected in the range 0-100.

    The engine intentionally uses multiple signals
    instead of a single moisture threshold.
    """

    crop_key = (
        crop
        .strip()
        .lower()
    )

    profile = _profile_for_crop(
        crop_key
    )

    moisture = _clamp(
        float(
            soil_moisture_pct
        ),
        0.0,
        100.0,
    )

    temperature = float(
        temperature_c
    )

    humidity = _clamp(
        float(
            humidity_pct
        ),
        0.0,
        100.0,
    )

    waterlogging = _clamp(
        float(
            waterlogging_score
        ),
        0.0,
        100.0,
    )

    dry_threshold = profile[
        "dry"
    ]

    monitor_threshold = profile[
        "monitor"
    ]

    target_threshold = profile[
        "target"
    ]

    waterlogging_threshold = profile[
        "waterlogging"
    ]


    # =====================================================
    # WATERLOGGING SAFETY OVERRIDE
    # =====================================================

    if (
        moisture >= waterlogging_threshold
        or waterlogging >= 60.0
    ):

        return IrrigationDecision(
            status="AVOID IRRIGATION",

            score=0.0,

            reason=(
                "Soil conditions indicate excessive "
                "moisture or possible waterlogging."
            ),

            irrigate=False,

            avoid_irrigation=True,

            soil_moisture_pct=moisture,

            temperature_c=temperature,

            humidity_pct=humidity,

            crop=crop_key,

            details={
                "moisture_state":
                    "waterlogged",

                "waterlogging_score":
                    waterlogging,

                "dry_threshold":
                    dry_threshold,

                "monitor_threshold":
                    monitor_threshold,

                "target_threshold":
                    target_threshold,

                "waterlogging_threshold":
                    waterlogging_threshold,
            },
        )


    # =====================================================
    # MOISTURE NEED
    # =====================================================

    if moisture <= dry_threshold:

        moisture_need = 100.0

    elif moisture < monitor_threshold:

        moisture_need = (
            (
                monitor_threshold
                - moisture
            )
            /
            (
                monitor_threshold
                - dry_threshold
            )
        ) * 70.0 + 30.0

    else:

        moisture_need = 0.0


    # =====================================================
    # TEMPERATURE / HEAT CONTRIBUTION
    # =====================================================

    if temperature >= 35.0:

        heat_factor = 25.0

    elif temperature >= 32.0:

        heat_factor = 15.0

    elif temperature >= 29.0:

        heat_factor = 7.0

    else:

        heat_factor = 0.0


    # =====================================================
    # HUMIDITY CONTRIBUTION
    # =====================================================

    if humidity >= 85.0:

        humidity_factor = -15.0

    elif humidity >= 75.0:

        humidity_factor = -8.0

    elif humidity <= 35.0:

        humidity_factor = 10.0

    else:

        humidity_factor = 0.0


    # =====================================================
    # COMBINED SCORE
    # =====================================================

    raw_score = (
        moisture_need
        + heat_factor
        + humidity_factor
    )

    score = _clamp(
        raw_score,
        0.0,
        100.0,
    )


    # =====================================================
    # DECISION
    # =====================================================

    if (
        moisture <= dry_threshold
        and temperature >= 32.0
        and humidity < 80.0
    ):

        status = (
            "URGENT IRRIGATION"
        )

        reason = (
            "Soil moisture is low while "
            "temperature is elevated."
        )

        irrigate = True


    elif moisture <= dry_threshold:

        status = (
            "IRRIGATION RECOMMENDED"
        )

        reason = (
            "Soil moisture is below the "
            "crop's prototype dry threshold."
        )

        irrigate = True


    elif (
        moisture < monitor_threshold
        and temperature >= 32.0
    ):

        status = (
            "IRRIGATION RECOMMENDED"
        )

        reason = (
            "Soil moisture is trending low "
            "and elevated temperature increases "
            "water demand."
        )

        irrigate = True


    elif moisture < monitor_threshold:

        status = "MONITOR"

        reason = (
            "Soil moisture is below the preferred "
            "range but immediate irrigation is "
            "not strongly indicated."
        )

        irrigate = False


    elif moisture < target_threshold:

        status = "MONITOR"

        reason = (
            "Soil moisture is acceptable; "
            "continue monitoring."
        )

        irrigate = False


    else:

        status = "NO IRRIGATION"

        reason = (
            "Soil moisture is sufficient for "
            "the current prototype thresholds."
        )

        irrigate = False


    return IrrigationDecision(
        status=status,

        score=round(
            score,
            2,
        ),

        reason=reason,

        irrigate=irrigate,

        avoid_irrigation=False,

        soil_moisture_pct=round(
            moisture,
            2,
        ),

        temperature_c=round(
            temperature,
            2,
        ),

        humidity_pct=round(
            humidity,
            2,
        ),

        crop=crop_key,

        details={
            "moisture_need":
                round(
                    moisture_need,
                    2,
                ),

            "heat_factor":
                round(
                    heat_factor,
                    2,
                ),

            "humidity_factor":
                round(
                    humidity_factor,
                    2,
                ),

            "dry_threshold":
                dry_threshold,

            "monitor_threshold":
                monitor_threshold,

            "target_threshold":
                target_threshold,

            "waterlogging_threshold":
                waterlogging_threshold,
        },
    )


# =========================================================
# SERIALIZATION
# =========================================================

def irrigation_to_dict(
    decision: IrrigationDecision,
) -> dict[str, Any]:

    return {
        "status":
            decision.status,

        "score":
            decision.score,

        "reason":
            decision.reason,

        "irrigate":
            decision.irrigate,

        "avoid_irrigation":
            decision.avoid_irrigation,

        "crop":
            decision.crop,

        "soil_moisture_pct":
            decision.soil_moisture_pct,

        "temperature_c":
            decision.temperature_c,

        "humidity_pct":
            decision.humidity_pct,

        "details":
            decision.details,
    }


# =========================================================
# CLI TEST
# =========================================================

if __name__ == "__main__":

    tests = [
        {
            "crop": "tomato",
            "soil_moisture": 22.0,
            "temperature": 34.0,
            "humidity": 50.0,
        },
        {
            "crop": "tomato",
            "soil_moisture": 38.0,
            "temperature": 27.0,
            "humidity": 60.0,
        },
        {
            "crop": "tomato",
            "soil_moisture": 55.0,
            "temperature": 27.0,
            "humidity": 55.0,
        },
        {
            "crop": "tomato",
            "soil_moisture": 85.0,
            "temperature": 27.0,
            "humidity": 75.0,
        },
    ]

    print(
        "=" * 70
    )

    print(
        "SMART FARM IRRIGATION ENGINE TEST"
    )

    print(
        "=" * 70
    )

    for test in tests:

        decision = calculate_irrigation(
            crop=test["crop"],
            soil_moisture_pct=
                test["soil_moisture"],
            temperature_c=
                test["temperature"],
            humidity_pct=
                test["humidity"],
        )

        print()

        print(
            f"Crop: "
            f"{decision.crop}"
        )

        print(
            f"Soil moisture: "
            f"{decision.soil_moisture_pct:.1f}%"
        )

        print(
            f"Temperature: "
            f"{decision.temperature_c:.1f} C"
        )

        print(
            f"Humidity: "
            f"{decision.humidity_pct:.1f}%"
        )

        print(
            f"Status: "
            f"{decision.status}"
        )

        print(
            f"Score: "
            f"{decision.score:.1f}/100"
        )

        print(
            f"Reason: "
            f"{decision.reason}"
        )

    print()

    print(
        "=" * 70
    )