# 🌱 Smart Farm Assistant — SIH26180

> An AI-powered agricultural decision-support system for crop health monitoring, pest detection, field risk assessment, sensor insights, and grounded farm recommendations.

**Smart India Hackathon — SIH26180**

**Public checkout:** You can run the [two pest detectors](#bundled-detectors),
the API, and the frontend. Full image scans require separate disease weights.
All 13 registered crops currently lack those files in the public repository.

---

## 📌 Overview

Smart Farm Assistant is an AI-assisted agricultural platform designed to help farmers and agricultural users make faster, evidence-based decisions about crop health.

The system combines:

- 📷 AI-based crop and pest detection
- 🌾 Field-level monitoring
- 📊 Historical scan analysis
- ⚠️ Deterministic crop-risk assessment
- 🌡️ Environmental and soil sensor data
- 🤖 Grounded AgroGPT recommendations
- 🧠 Farm memory and historical context
- 🌐 A modern React-based web interface

The platform follows a simple principle:

> **Detect → Understand → Assess Risk → Recommend → Monitor**

Recommendations are grounded in detected observations, field history, sensor information, and deterministic risk rules.

---

# ✨ Key Features

## 📷 AI Pest Detection

Upload a crop image and analyze it using trained YOLO-based object detection models.

The current production banana pipeline supports:

- Aphid
- Lacewing
- Leaf Caterpillar

The system returns detected classes, confidence scores, bounding boxes, detection counts, model provenance, and image-quality information.

## 🌾 Multi-Crop Intelligence

The project includes a shared IP102-based pest detection pipeline alongside crop-specific models.

The model-registry architecture allows additional crop-specific models to be integrated without redesigning the complete application.

## 📊 Field Workspace

Fields maintain their own history and context.

```http
GET /fields
GET /fields/{field_id}
GET /fields/{field_id}/history
GET /fields/{field_id}/risk
```

This allows the application to track changes over time rather than treating every image as an isolated prediction.

## ⚠️ Deterministic Risk Assessment

The rule-based field risk engine uses:

| Score | Risk |
|---:|---|
| 0–24 | 🟢 LOW |
| 25–49 | 🟡 MODERATE |
| 50–74 | 🟠 HIGH |
| 75–100 | 🔴 CRITICAL |

The system supports `INSUFFICIENT_DATA` when there is not enough reliable information for a meaningful biological risk assessment.

**Risk Rule Version:** `1.0.0`

## 🤖 AgroGPT

AgroGPT provides natural-language explanations and recommendations using available farm evidence.

```http
POST /agrogpt/query
```

Structured responses include:

```text
answer
confidence
evidence
warnings
limitations
recommendations
context_timestamp
field_id
scan_ids
risk_rule_version
```

The grounded design avoids inventing pesticide names, dosages, unsupported treatments, diagnoses, sensor readings, or field history.

## 🌡️ Sensor Integration

Supported measurements:

| Sensor | Unit |
|---|---|
| Soil Moisture | % |
| Air Temperature | °C |
| Relative Humidity | % |
| Soil Temperature | °C |
| Soil pH | pH |
| Electrical Conductivity | mS/cm |

```http
GET /fields/{field_id}/sensors
GET /fields/{field_id}/sensors/latest
```

Sensor freshness uses a 120-second threshold:

| Status | Meaning |
|---|---|
| `FRESH` | Reading ≤ 120 seconds old |
| `STALE` | Reading > 120 seconds old |
| `INVALID` | Missing, non-numeric, non-finite, or out-of-range |
| `UNKNOWN` | Valid reading without timestamp |

Sensor data currently contributes warnings and context but does not directly increase biological pest-risk scores.

---

# 🏗️ System Architecture

```mermaid
flowchart TD
    A[Farmer / User] --> B[React Web Application]
    B --> C[Vite Development Server]
    C --> D[FastAPI Backend]

    D --> E[AI Inference Pipeline]
    E --> F[Banana Pest Detector]
    E --> G[Shared IP102 Model]

    D --> H[Farm Memory]
    D --> I[Risk Engine]
    D --> J[Sensor Service]
    D --> K[AgroGPT]

    H --> I
    J --> K
    E --> K
    I --> K

    K --> D
    D --> B
```

---

# 🧩 Technology Stack

### Frontend
- React
- TypeScript
- Vite
- Component-based UI
- Responsive dashboard interface

### Backend
- Python
- FastAPI
- Pydantic
- REST APIs

### AI / Computer Vision
- YOLO
- Ultralytics
- IP102 pest dataset/model
- Crop-specific pest detection models

### Intelligence
- Farm Memory
- Field history
- Deterministic risk engine
- Sensor interpretation
- Grounded AgroGPT

### Development
- Git
- GitHub
- PowerShell
- Python virtual environments
- Automated backend tests

---

# 📁 Project Structure

```text
smart-farm-assistant/
│
├── configs/
├── docs/
├── experiments/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── models/
│   ├── multi_crop_pest/
│   │   └── banana/
│   │       └── best.pt
│   │
│   └── pest_detector_v0_2/
│       └── yolo11n_ip102_v2/
│           └── weights/
│               └── best.pt
│
├── model_registry/
├── requirements/
├── scripts/
├── src/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/Shreyash710/smart-farm-assistant.git
cd smart-farm-assistant
```

## 2. Backend Setup

Use Python 3.12–3.14 in PowerShell from the repository root. Create an environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
python scripts/pest_demo.py
```

The second command checks both SHA-256 digests locally. For a CPU-only
PyTorch installation on Linux, install torch and torchvision from the
PyTorch CPU wheel index before installing the requirements. The historical
CUDA environment in [ML environment](docs/ML_ENVIRONMENT.md) is optional.

### Bundled detectors

Use a local photo in place of `leaf.jpg`. These commands run on CPU
and print detections as JSON without requiring a disease model or API key.

```powershell
python scripts/pest_demo.py --model banana leaf.jpg
python scripts/pest_demo.py --model ip102 leaf.jpg
```

The shared detector returns all 23 supported classes without crop filtering.
If you need to restore a missing detector, save the matching file to the
path below and run the checksum command again. Both files are named `best.pt`.

| Direct download | Destination |
| --- | --- |
| [Banana](https://raw.githubusercontent.com/Shreyash710/smart-farm-assistant/main/models/multi_crop_pest/banana/best.pt) | `models/multi_crop_pest/banana/best.pt` |
| [Shared IP102](https://raw.githubusercontent.com/Shreyash710/smart-farm-assistant/main/models/pest_detector_v0_2/yolo11n_ip102_v2/weights/best.pt) | `models/pest_detector_v0_2/yolo11n_ip102_v2/weights/best.pt` |

## 3. Run the Backend

Keep both services on this computer. The API has no user authentication.
Read [SECURITY.md](SECURITY.md) before sharing access or adding API keys.

In the activated environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Check `GET /health` and `GET /crops/banana` in the API docs. A valid
`POST /scan` request returns HTTP 503 when the crop's disease checkpoint
is absent. See [crop_registry.py](src/vision/crop_registry.py) for paths
to restore trusted local checkpoints. No public disease weights are available here.
The optional legacy advisory engine uses `AGRO_DATASET_DIR` (default
`dataset/archive`) and may require an embedding model. Keep any
`GEMINI_API_KEY` on the backend.

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 4. Frontend Setup

Use Node.js 22.12+ or a newer supported LTS release in a second terminal at the repo root.

```powershell
cd frontend
npm ci
npm run dev
```

Frontend:

```text
http://127.0.0.1:5173
```

The Vite configuration proxies `/api/*` requests to the FastAPI backend.

## 5. Tests

From the repository root with the virtual environment active:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pip install -r requirements/test.txt
python -m pytest -q tests
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

[GitHub Actions](.github/workflows/ci.yml) checks pull requests and supports
manual runs. A small generated dataset exercises annotation auditing. The
original 265-image snapshot test runs when `data/banana_pest` exists or
`BANANA_PEST_DATASET` points to a local copy containing train, valid and test.

---

# 🔌 API Overview

### Field APIs

```http
GET /fields
GET /fields/{field_id}
GET /fields/{field_id}/history
GET /fields/{field_id}/risk
```

### Sensor APIs

```http
GET /fields/{field_id}/sensors
GET /fields/{field_id}/sensors/latest
```

### AI / Advisory

```http
POST /agrogpt/query
POST /advisory
```

The legacy `/advisory` endpoint is preserved for backward compatibility.

---

# 🧠 AI Model Information

## Banana Pest Detector

Production configuration:

```text
Model: YOLO11n
Input Size: 640
```

Classes:

```text
0 → Aphid
1 → Lacewing
2 → Leaf Caterpillar
```

Model:

```text
models/multi_crop_pest/banana/best.pt
```

## Shared IP102 Model

```text
models/pest_detector_v0_2/yolo11n_ip102_v2/weights/best.pt
```

The shared model contains 23 pest classes.

Example supported detection:

```text
Sternochetus frigidus
```

---

# 📈 Model Evaluation

The production banana detector was evaluated on a held-out test set.

| Metric | Score |
|---|---:|
| Precision | 0.7533 |
| Recall | 0.5140 |
| mAP@50 | 0.4729 |
| mAP@50–95 | 0.1987 |

Evaluation set:

```text
11 test images
227 annotated instances
```

These metrics represent experimental model performance and are not a guarantee of field-level accuracy.

---

# 🧪 Experiments

## YOLO11n — Baseline

The baseline production configuration was retained because of its balance between inference speed, model size, precision, and deployment simplicity.

## YOLO11s — 640

```text
Precision: 0.6993
Recall:    0.5688
mAP@50:    0.4784
mAP@50-95: 0.2011
```

Status:

```text
INVESTIGATE
```

It was not promoted to production.

## Adaptive Tiling

Tiled inference was investigated to improve detection of small objects. It did not provide sufficient improvement to justify additional latency and complexity, so it was rejected for the production pipeline.

---

# 🧪 Testing

Run backend tests with:

```powershell
pytest
```

Additional development checks include:

- Python compilation
- Frontend TypeScript checking
- Frontend production build
- API smoke tests
- Model validation

---

# 🔐 Model & Data Handling

Large datasets and development artifacts are intentionally excluded from the public repository.

The `.gitignore` excludes datasets, local model binaries, Python environments, cache files, and development artifacts.

The two bundled pest weights are tracked exceptions. Disease and nutrient
checkpoints and the dedicated rice pest model are absent. Historical experiment
hashes refer to the original files before training paths were removed from
checkpoint metadata. The tensor data is unchanged.

---

# 🎯 Design Principles

### 1. Evidence First
Recommendations should be based on information actually available to the system.

### 2. Explainability
Users should be able to understand why a risk level or recommendation was produced.

### 3. Deterministic Risk
Risk scoring is handled by explicit rules rather than unrestricted language-model reasoning.

### 4. Model Provenance
Scan results retain information about the model used to produce them.

### 5. Graceful Uncertainty
When evidence is insufficient or image quality is unacceptable, the system can return:

```text
INSUFFICIENT_DATA
```

rather than presenting an unjustified risk assessment.

---

# ⚠️ Limitations

Smart Farm Assistant is a decision-support prototype and should not be treated as a replacement for qualified agricultural expertise.

Current limitations include:

- Pest detection performance depends on image quality.
- Small or heavily occluded pests can be difficult to detect.
- The current crop-specific production model focuses on banana pests.
- Sensor data quality depends on connected hardware.
- Risk scoring is rule-based and should be validated against real agricultural outcomes.
- AgroGPT recommendations are constrained by available evidence and should not be interpreted as guaranteed treatment instructions.
- Model performance on controlled test data may differ from real-world field conditions.

---

# 🗺️ Roadmap

- [ ] More crop-specific detection models
- [ ] Improved small-object detection
- [ ] Real-time IoT sensor integration
- [ ] Historical disease/pest trend analysis
- [ ] Weather-aware risk assessment
- [ ] Offline/mobile support
- [ ] Regional language expansion
- [ ] Farmer feedback loops
- [ ] Larger real-world field validation
- [ ] Model performance monitoring
- [ ] Agricultural expert validation

---

# 🏆 SIH26180

This project was developed as part of the **Smart India Hackathon** under problem statement:

```text
SIH26180
```

The project focuses on combining computer vision, field intelligence, sensor data, and grounded AI assistance into a unified agricultural decision-support platform.

---

# 👨‍💻 Development

Built using:

```text
Python
FastAPI
React
TypeScript
Vite
YOLO
Ultralytics
IP102
```

---

# 📄 License

The original project code is licensed under the
[GNU Affero General Public License version 3 only](LICENSE)
(`AGPL-3.0-only`). Third-party libraries, datasets, images and model
artifacts retain their respective terms. Review the terms of Ultralytics
and the source datasets before redistributing models or training data.

---

# ⭐ Acknowledgements

- Ultralytics YOLO
- IP102 pest dataset
- Open-source Python ecosystem
- React ecosystem
- FastAPI ecosystem
- Smart India Hackathon
