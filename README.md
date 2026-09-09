# SIH26180 — Edge-AI Smart Farming Assistant

Initial project scaffold for SIH 2026 Problem Statement SIH26180.

## MVP scope
- Crop 1: Tomato
- Crop 2: Cotton (Phase 2)
- Vision: disease/health classification first; pest detection later
- Sensors: soil moisture, temperature/humidity, soil temperature, optional pH/EC
- Intelligence: local-first risk scoring and recommendations
- Connectivity: offline-first; cloud sync is optional and secondary

## Development sequence
1. Tomato vision baseline
2. Sensor acquisition + simulator
3. Irrigation/water-stress model
4. Vision + sensor fusion
5. Disaster-risk rules/models
6. Nutrient-deficiency module
7. Pest detector
8. Edge deployment and benchmarking
9. Dashboard/mobile client
10. Field validation

## Folder layout
- `src/vision/` — image preprocessing/training/inference
- `src/sensors/` — sensor interfaces and simulator
- `src/fusion/` — multimodal risk engine
- `src/api/` — service layer
- `configs/` — project configuration
- `tests/` — automated tests
- `docs/` — design notes
- `data/` — datasets (do not commit restricted/raw data)
- `models/` — exported models (do not commit large binaries)

## First technical target
A laptop-runnable local prototype that accepts either a crop image or simulated sensor values and returns:
- health/disease prediction placeholder
- water-stress risk
- heat-stress risk
- overall farm risk score
- explanation + recommended next action

## Sources to verify during implementation
- SIH26180 official problem wording
- Qualcomm AI Hub / AI Hub Models for on-device optimization
- PlantVillage / field tomato datasets
- IP102 for pest-recognition research
