from sensors.simulator import generate_reading
from fusion.risk_engine import score_risks, recommendation


def run_demo(seed: int = 42):
    reading = generate_reading(seed)
    risk = score_risks(reading.__dict__)
    return reading, risk, recommendation(risk)


if __name__ == "__main__":
    reading, risk, action = run_demo()
    print("SENSOR READING:", reading)
    print("RISK:", risk)
    print("ACTION:", action)
