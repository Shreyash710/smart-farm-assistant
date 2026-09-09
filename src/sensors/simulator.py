from dataclasses import dataclass, asdict
import random

@dataclass
class SensorReading:
    soil_moisture_pct: float
    air_temperature_c: float
    relative_humidity_pct: float
    soil_temperature_c: float
    soil_ph: float
    soil_ec_ms_cm: float


def generate_reading(seed: int | None = None) -> SensorReading:
    rng = random.Random(seed)
    return SensorReading(
        soil_moisture_pct=round(rng.uniform(15, 55), 1),
        air_temperature_c=round(rng.uniform(20, 40), 1),
        relative_humidity_pct=round(rng.uniform(30, 90), 1),
        soil_temperature_c=round(rng.uniform(20, 35), 1),
        soil_ph=round(rng.uniform(5.5, 8.0), 2),
        soil_ec_ms_cm=round(rng.uniform(0.3, 2.5), 2),
    )

if __name__ == "__main__":
    print(asdict(generate_reading()))
