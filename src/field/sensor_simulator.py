from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any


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

    def to_dict(
        self,
    ) -> dict[str, Any]:

        return asdict(
            self
        )


# =========================================================
# SENSOR SIMULATOR
# =========================================================

def generate_sensor_reading(
    seed: int | None = None,
    scenario: str = "normal",
) -> SensorReading:

    rng = random.Random(
        seed
    )

    scenario = (
        scenario
        .strip()
        .lower()
    )


    # =====================================================
    # NORMAL
    # =====================================================

    if scenario == "normal":

        soil_moisture = rng.uniform(
            40.0,
            65.0,
        )

        temperature = rng.uniform(
            24.0,
            31.0,
        )

        humidity = rng.uniform(
            45.0,
            75.0,
        )

        soil_temperature = (
            temperature
            - rng.uniform(
                1.0,
                4.0,
            )
        )

        ph = rng.uniform(
            5.8,
            7.0,
        )

        ec = rng.uniform(
            0.5,
            1.4,
        )


    # =====================================================
    # DRY
    # =====================================================

    elif scenario == "dry":

        soil_moisture = rng.uniform(
            15.0,
            28.0,
        )

        temperature = rng.uniform(
            31.0,
            38.0,
        )

        humidity = rng.uniform(
            30.0,
            55.0,
        )

        soil_temperature = (
            temperature
            - rng.uniform(
                1.0,
                3.0,
            )
        )

        ph = rng.uniform(
            5.8,
            7.0,
        )

        ec = rng.uniform(
            0.5,
            1.5,
        )


    # =====================================================
    # WET / WATERLOGGED
    # =====================================================

    elif scenario in {
        "wet",
        "waterlogged",
    }:

        soil_moisture = rng.uniform(
            78.0,
            95.0,
        )

        temperature = rng.uniform(
            24.0,
            31.0,
        )

        humidity = rng.uniform(
            75.0,
            95.0,
        )

        soil_temperature = (
            temperature
            - rng.uniform(
                0.5,
                2.5,
            )
        )

        ph = rng.uniform(
            5.8,
            7.0,
        )

        ec = rng.uniform(
            0.6,
            1.6,
        )


    # =====================================================
    # HEAT
    # =====================================================

    elif scenario == "heat":

        soil_moisture = rng.uniform(
            25.0,
            45.0,
        )

        temperature = rng.uniform(
            34.0,
            41.0,
        )

        humidity = rng.uniform(
            25.0,
            55.0,
        )

        soil_temperature = (
            temperature
            - rng.uniform(
                1.0,
                3.0,
            )
        )

        ph = rng.uniform(
            5.8,
            7.0,
        )

        ec = rng.uniform(
            0.5,
            1.5,
        )


    else:

        raise ValueError(
            "Unknown sensor scenario. "
            "Use normal, dry, wet, waterlogged, or heat."
        )


    return SensorReading(

        soil_moisture_pct=
            round(
                soil_moisture,
                2,
            ),

        air_temperature_c=
            round(
                temperature,
                2,
            ),

        relative_humidity_pct=
            round(
                humidity,
                2,
            ),

        soil_temperature_c=
            round(
                soil_temperature,
                2,
            ),

        soil_ph=
            round(
                ph,
                2,
            ),

        soil_ec_ms_cm=
            round(
                ec,
                2,
            ),
    )


# =========================================================
# CLI TEST
# =========================================================

if __name__ == "__main__":

    scenarios = [
        "normal",
        "dry",
        "wet",
        "heat",
    ]

    print(
        "=" * 70
    )

    print(
        "SMART FARM SENSOR SIMULATOR"
    )

    print(
        "=" * 70
    )

    for scenario in scenarios:

        reading = (
            generate_sensor_reading(
                seed=42,
                scenario=scenario,
            )
        )

        print()

        print(
            f"[{scenario.upper()}]"
        )

        for key, value in (
            reading.to_dict().items()
        ):

            print(
                f"{key:30s}: {value}"
            )