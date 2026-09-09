from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any

import requests
import streamlit as st
from PIL import Image, ImageDraw

from field.history import (
    get_history,
    get_history_summary,
)
from field.irrigation import calculate_irrigation, irrigation_to_dict


# =========================================================
# CONFIGURATION
# =========================================================

API_URL = "http://127.0.0.1:8000"

IMAGE_DISPLAY_WIDTH = 900

DEFAULT_PEST_CONFIDENCE = 0.70


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Smart Farm Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PERSISTENT SESSION STATE
# =========================================================

if "scan_result" not in st.session_state:
    st.session_state.scan_result = None

if "scan_image" not in st.session_state:
    st.session_state.scan_image = None


if "language" not in st.session_state:
    st.session_state.language = "English"

if "agro_gpt_response" not in st.session_state:
    st.session_state.agro_gpt_response = None


# =========================================================
# HELPERS
# =========================================================

def api_is_available() -> bool:
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )

        return response.ok

    except Exception:
        return False


def get_available_crops() -> list[str]:
    try:
        response = requests.get(
            f"{API_URL}/crops",
            timeout=10,
        )

        response.raise_for_status()

        data = response.json()

        crops = data.get(
            "crops",
            [],
        )

        if not isinstance(
            crops,
            list,
        ):
            return []

        return sorted(
            str(crop).lower()
            for crop in crops
        )

    except Exception:
        return []


def crop_display_name(crop: str) -> str:
    crop_key = str(crop).lower()

    english = {
        "apple": "Apple",
        "banana": "Banana",
        "bell_pepper": "Bell Pepper",
        "cherry": "Cherry",
        "corn": "Corn",
        "citrus": "Citrus",
        "grape": "Grape",
        "mango": "Mango",
        "peach": "Peach",
        "potato": "Potato",
        "rice": "Rice",
        "strawberry": "Strawberry",
        "tomato": "Tomato",
    }

    hindi = {
        "apple": "सेब",
        "banana": "केला",
        "bell_pepper": "शिमला मिर्च",
        "cherry": "चेरी",
        "corn": "मक्का",
        "citrus": "साइट्रस",
        "grape": "अंगूर",
        "mango": "आम",
        "peach": "आड़ू",
        "potato": "आलू",
        "rice": "चावल",
        "strawberry": "स्ट्रॉबेरी",
        "tomato": "टमाटर",
    }

    language = st.session_state.get(
        "language",
        "English",
    )

    if language == "हिंदी":
        return hindi.get(
            crop_key,
            crop.replace("_", " ").title(),
        )

    return english.get(
        crop_key,
        crop.replace("_", " ").title(),
    )

    names = {
        "apple": "Apple",
        "banana": "Banana",
        "bell_pepper": "Bell Pepper",
        "cherry": "Cherry",
        "corn": "Corn",
        "grape": "Grape",
        "peach": "Peach",
        "potato": "Potato",
        "rice": "Rice",
        "strawberry": "Strawberry",
        "tomato": "Tomato",
    }

    return names.get(
        crop,
        crop.replace(
            "_",
            " ",
        ).title(),
    )


def format_confidence(
    value: Any,
) -> str:

    try:
        return f"{float(value):.2%}"

    except Exception:
        return "—"


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        return float(value)

    except Exception:
        return default


def has_bounding_boxes(
    pests: list[dict[str, Any]],
) -> bool:

    return any(
        isinstance(
            pest,
            dict,
        )
        and pest.get(
            "bbox"
        ) is not None
        for pest in pests
    )


def draw_pest_annotations(
    image: Image.Image,
    pests: list[dict[str, Any]],
) -> Image.Image:

    annotated = image.copy().convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        annotated
    )

    width, height = annotated.size

    for pest in pests:

        bbox = pest.get(
            "bbox"
        )

        if (
            not isinstance(
                bbox,
                (list, tuple),
            )
            or len(bbox) != 4
        ):
            continue

        try:

            x1 = float(bbox[0])
            y1 = float(bbox[1])
            x2 = float(bbox[2])
            y2 = float(bbox[3])

        except (
            TypeError,
            ValueError,
        ):

            continue

        x1 = max(
            0.0,
            min(
                float(width),
                x1,
            ),
        )

        y1 = max(
            0.0,
            min(
                float(height),
                y1,
            ),
        )

        x2 = max(
            0.0,
            min(
                float(width),
                x2,
            ),
        )

        y2 = max(
            0.0,
            min(
                float(height),
                y2,
            ),
        )

        name = str(
            pest.get(
                "class",
                "Pest",
            )
        )

        confidence = safe_float(
            pest.get(
                "confidence",
                0.0,
            )
        )

        label = (
            f"{name} "
            f"{confidence:.0%}"
        )

        # Bounding box.
        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            outline="red",
            width=5,
        )

        # Label size.
        try:

            text_box = draw.textbbox(
                (
                    x1,
                    y1,
                ),
                label,
            )

            label_width = (
                text_box[2]
                - text_box[0]
            )

            label_height = (
                text_box[3]
                - text_box[1]
            )

        except Exception:

            label_width = (
                len(label)
                * 9
            )

            label_height = 18

        label_x = x1

        label_y = max(
            0.0,
            y1
            - label_height
            - 10,
        )

        draw.rectangle(
            [
                label_x,
                label_y,
                label_x
                + label_width
                + 12,
                label_y
                + label_height
                + 10,
            ],
            fill="red",
        )

        draw.text(
            (
                label_x + 6,
                label_y + 5,
            ),
            label,
            fill="white",
        )

    return annotated


def get_irrigation_from_result(
    result: dict[str, Any],
) -> dict[str, Any]:

    existing = result.get(
        "irrigation_advisory"
    )

    if isinstance(
        existing,
        dict,
    ):

        return existing

    sensors = result.get(
        "sensors",
        {},
    )

    environment = result.get(
        "environmental_risk",
        {},
    )

    crop = str(
        result.get(
            "crop",
            "",
        )
    )

    try:

        decision = calculate_irrigation(
            crop=crop,
            soil_moisture_pct=safe_float(
                sensors.get(
                    "soil_moisture_pct",
                    0.0,
                )
            ),
            temperature_c=safe_float(
                sensors.get(
                    "air_temperature_c",
                    0.0,
                )
            ),
            humidity_pct=safe_float(
                sensors.get(
                    "relative_humidity_pct",
                    0.0,
                )
            ),
            waterlogging_score=safe_float(
                environment.get(
                    "waterlogging",
                    0.0,
                )
            ),
        )

        return irrigation_to_dict(
            decision
        )

    except Exception:

        return {
            "status": "UNAVAILABLE",
            "score": 0.0,
            "reason": (
                "Irrigation advisory could not "
                "be calculated."
            ),
            "irrigate": False,
            "avoid_irrigation": False,
        }



# =========================================================
# LANGUAGE HELPERS
# =========================================================

UI_TEXT = {
    "English": {
        "api_connected": "Smart Farm API: Connected",
        "api_disconnected": "Smart Farm API: Disconnected",
        "field_scan": "Field Scan",
        "sensor_source": "Sensor Source",
        "plant_image": "Plant Image",
        "upload_image": "Upload a plant image",
        "scan_plant": "Scan Plant",
        "field_history": "Field History",
        "ai_findings": "AI Findings",
        "disease": "Disease",
        "nutrient": "Nutrient",
        "pests": "Pests",
        "environmental_risk": "Environmental Risk",
        "irrigation": "Irrigation Advisory",
        "agrogpt": "AgroGPT Advisory",
        "ask_agrogpt": "Ask AgroGPT",
        "question": "Ask AgroGPT",
        "default_question": "What should I do about this crop?",
        "response": "AgroGPT Response",
        "structured": "View structured AgroGPT recommendation",
    },
    "हिंदी": {
        "api_connected": "स्मार्ट फार्म API: कनेक्टेड",
        "api_disconnected": "स्मार्ट फार्म API: डिस्कनेक्टेड",
        "field_scan": "फील्ड स्कैन",
        "sensor_source": "सेंसर स्रोत",
        "plant_image": "पौधे की तस्वीर",
        "upload_image": "पौधे की तस्वीर अपलोड करें",
        "scan_plant": "पौधे को स्कैन करें",
        "field_history": "फील्ड इतिहास",
        "ai_findings": "AI निष्कर्ष",
        "disease": "रोग",
        "nutrient": "पोषक तत्व",
        "pests": "कीट",
        "environmental_risk": "पर्यावरणीय जोखिम",
        "irrigation": "सिंचाई सलाह",
        "agrogpt": "AgroGPT सलाह",
        "ask_agrogpt": "AgroGPT से पूछें",
        "question": "AgroGPT से पूछें",
        "default_question": "इस फसल के लिए मुझे क्या करना चाहिए?",
        "response": "AgroGPT का उत्तर",
        "structured": "संरचित AgroGPT सलाह देखें",
    },
}



EXTRA_UI_TEXT = {'title': {'English': '🌱 Smart Farm Assistant', 'हिंदी': '🌱 स्मार्ट फार्म असिस्टेंट'}, 'subtitle': {'English': 'AI-assisted multi-crop plant health and field assessment', 'हिंदी': 'AI-सहायित बहु-फसल पौध स्वास्थ्य और खेत मूल्यांकन'}, 'api_connected': {'English': 'Smart Farm API: Connected', 'हिंदी': 'Smart Farm API: कनेक्टेड'}, 'api_disconnected': {'English': 'Smart Farm API: Disconnected', 'हिंदी': 'Smart Farm API: डिस्कनेक्टेड'}, 'field_scan': {'English': 'Field Scan', 'हिंदी': 'फील्ड स्कैन'}, 'select_language': {'English': 'Select language', 'हिंदी': 'भाषा चुनें'}, 'crop': {'English': 'Crop', 'हिंदी': 'फसल'}, 'sensor_source': {'English': 'Sensor Source', 'हिंदी': 'सेंसर स्रोत'}, 'mode': {'English': 'Mode', 'हिंदी': 'मोड'}, 'manual': {'English': 'Manual', 'हिंदी': 'मैनुअल'}, 'simulator': {'English': 'Simulator', 'हिंदी': 'सिम्युलेटर'}, 'live_esp32': {'English': 'Live ESP32', 'हिंदी': 'लाइव ESP32'}, 'soil_moisture': {'English': 'Soil Moisture (%)', 'हिंदी': 'मिट्टी की नमी (%)'}, 'air_temperature': {'English': 'Air Temperature (°C)', 'हिंदी': 'वायु तापमान (°C)'}, 'relative_humidity': {'English': 'Relative Humidity (%)', 'हिंदी': 'सापेक्ष आर्द्रता (%)'}, 'soil_temperature': {'English': 'Soil Temperature (°C)', 'हिंदी': 'मिट्टी का तापमान (°C)'}, 'soil_ph': {'English': 'Soil pH', 'हिंदी': 'मिट्टी का pH'}, 'soil_ec': {'English': 'Soil EC (mS/cm)', 'हिंदी': 'मिट्टी का EC (mS/cm)'}, 'scenario': {'English': 'Scenario', 'हिंदी': 'परिदृश्य'}, 'pest_threshold': {'English': 'Pest Confidence Threshold', 'हिंदी': 'कीट विश्वास सीमा'}, 'plant_image': {'English': '📷 Plant Image', 'हिंदी': '📷 पौधे की तस्वीर'}, 'upload_image': {'English': 'Upload a plant image', 'हिंदी': 'पौधे की तस्वीर अपलोड करें'}, 'scan_plant': {'English': '🔍 Scan Plant', 'हिंदी': '🔍 पौधे को स्कैन करें'}, 'ai_findings': {'English': '🤖 AI Findings', 'हिंदी': '🤖 AI निष्कर्ष'}, 'disease': {'English': '### 🦠 Disease', 'हिंदी': '### 🦠 रोग'}, 'nutrient': {'English': '### 🧪 Nutrient', 'हिंदी': '### 🧪 पोषक तत्व'}, 'pests': {'English': '### 🐛 Pests', 'हिंदी': '### 🐛 कीट'}, 'top1_confidence': {'English': 'Top-1 Confidence', 'हिंदी': 'शीर्ष-1 विश्वास स्तर'}, 'confident': {'English': 'CONFIDENT', 'हिंदी': 'विश्वसनीय'}, 'uncertain': {'English': 'UNCERTAIN', 'हिंदी': 'अनिश्चित'}, 'unknown': {'English': 'UNKNOWN', 'हिंदी': 'अज्ञात'}, 'top2_disease': {'English': 'Top-2 disease predictions', 'हिंदी': 'शीर्ष-2 रोग अनुमान'}, 'top2_nutrient': {'English': 'Top-2 nutrient predictions', 'हिंदी': 'शीर्ष-2 पोषक तत्व अनुमान'}, 'not_available': {'English': 'Not available for this crop.', 'हिंदी': 'इस फसल के लिए उपलब्ध नहीं है।'}, 'disease_unavailable': {'English': 'Disease analysis unavailable.', 'हिंदी': 'रोग विश्लेषण उपलब्ध नहीं है।'}, 'pest_detections': {'English': 'Detections', 'हिंदी': 'पहचान'}, 'no_pests': {'English': 'No pests above threshold.', 'हिंदी': 'निर्धारित सीमा से ऊपर कोई कीट नहीं मिला।'}, 'summary': {'English': 'Summary', 'हिंदी': 'सारांश'}, 'detection_details': {'English': 'Detection details', 'हिंदी': 'पहचान विवरण'}, 'confidence': {'English': 'Confidence', 'हिंदी': 'विश्वास स्तर'}, 'detected_pest': {'English': 'Detected pest', 'हिंदी': 'पहचाना गया कीट'}, 'pest_detection_result': {'English': 'Pest detection result', 'हिंदी': 'कीट पहचान परिणाम'}, 'irrigation': {'English': '💧 Irrigation Advisory', 'हिंदी': '💧 सिंचाई सलाह'}, 'status': {'English': 'Status', 'हिंदी': 'स्थिति'}, 'irrigation_score': {'English': 'Irrigation Score', 'हिंदी': 'सिंचाई स्कोर'}, 'risk_summary': {'English': '⚠️ Risk Summary', 'हिंदी': '⚠️ जोखिम सारांश'}, 'operational_priority': {'English': 'Operational Priority', 'हिंदी': 'संचालन प्राथमिकता'}, 'diagnostic_attention': {'English': '### Diagnostic Attention', 'हिंदी': '### निदान ध्यान'}, 'environment_details': {'English': '🌦 Environmental Risk Details', 'हिंदी': '🌦 पर्यावरणीय जोखिम विवरण'}, 'water_stress': {'English': 'Water Stress', 'हिंदी': 'जल तनाव'}, 'heat_stress': {'English': 'Heat Stress', 'हिंदी': 'गर्मी तनाव'}, 'waterlogging': {'English': 'Waterlogging', 'हिंदी': 'जलभराव'}, 'fungal_environment': {'English': 'Fungal Environment', 'हिंदी': 'फंगल वातावरण'}, 'sensor_readings': {'English': '🌡 Sensor Readings', 'हिंदी': '🌡 सेंसर रीडिंग'}, 'warnings': {'English': '⚠️ Warnings', 'हिंदी': '⚠️ चेतावनियाँ'}, 'recommendation_heading': {'English': '💡 Recommendation', 'हिंदी': '💡 सिफारिश'}, 'raw_json': {'English': 'View Raw JSON', 'हिंदी': 'कच्चा JSON देखें'}, 'download_json': {'English': '⬇ Download JSON Result', 'हिंदी': '⬇ JSON परिणाम डाउनलोड करें'}, 'field_history': {'English': '📈 Field History', 'हिंदी': '📈 फील्ड इतिहास'}, 'scans': {'English': 'Scans', 'हिंदी': 'स्कैन'}, 'avg_moisture': {'English': 'Avg Moisture', 'हिंदी': 'औसत नमी'}, 'avg_temperature': {'English': 'Avg Temperature', 'हिंदी': 'औसत तापमान'}, 'irrigation_events': {'English': 'Irrigation Events', 'हिंदी': 'सिंचाई घटनाएँ'}, 'field_history_trends': {'English': '📈 Field History Trends', 'हिंदी': '📈 फील्ड इतिहास के रुझान'}, 'sensor_trends': {'English': '### Sensor Trends', 'हिंदी': '### सेंसर रुझान'}, 'recent_events': {'English': '### Recent Field Events', 'हिंदी': '### हाल की फील्ड घटनाएँ'}, 'view_history': {'English': 'View complete history', 'हिंदी': 'पूरा इतिहास देखें'}, 'time': {'English': 'Time', 'हिंदी': 'समय'}, 'risk_score': {'English': 'Risk Score', 'हिंदी': 'जोखिम स्कोर'}, 'score': {'English': 'Score', 'हिंदी': 'स्कोर'}}

def ui_text(key: str) -> str:
    language = st.session_state.get(
        "language",
        "English",
    )

    if key in EXTRA_UI_TEXT:
        return EXTRA_UI_TEXT[key].get(
            language,
            EXTRA_UI_TEXT[key]["English"],
        )

    return UI_TEXT.get(
        language,
        UI_TEXT["English"],
    ).get(
        key,
        key,
    )


# =========================================================
# HEADER
# =========================================================

st.title(ui_text("title"))

st.caption(ui_text("subtitle"))


# =========================================================
# API STATUS
# =========================================================

api_online = api_is_available()

if api_online:

    st.success(ui_text("api_connected"), icon="✅")

else:

    st.error(ui_text("api_disconnected"), icon="⚠️")

    st.code(
        "python -m uvicorn api.app:app "
        "--host 127.0.0.1 --port 8000"
    )


# =========================================================
# SIDEBAR
# =========================================================

def sync_language():
    st.session_state.language = (
        st.session_state.language_selector
    )


with st.sidebar:

    st.header(ui_text("field_scan"))

    st.subheader("भाषा / Language")

    selected_language = st.radio(
        "भाषा / Language",
        [
            "English",
            "हिंदी",
        ],
        index=(
            0
            if st.session_state.language == "English"
            else 1
        ),
        key="language_selector",
        horizontal=True,
        on_change=sync_language,
    )


    available_crops = get_available_crops()

    default_crops = [
        "apple",
        "banana",
        "bell_pepper",
        "cherry",
        "citrus",
        "corn",
        "grape",
        "mango",
        "peach",
        "potato",
        "rice",
        "strawberry",
        "tomato",
    ]

    crop_options = (
        available_crops
        if available_crops
        else default_crops
    )

    crop = st.selectbox(
        ui_text("crop"),
        crop_options,
        format_func=crop_display_name,
    )

    st.subheader(ui_text("sensor_source"))

    sensor_mode_ui = st.radio(
        ui_text("mode"),
        [
            "Manual",
            "Simulator",
            "Live ESP32",
        ],
        format_func=lambda value: {
            "Manual": ui_text("manual"),
            "Simulator": ui_text("simulator"),
            "Live ESP32": ui_text("live_esp32"),
        }.get(value, value),
        horizontal=False,
    )

    st.divider()

    # =========================================================
    # SENSOR SOURCE
    # =========================================================

    if sensor_mode_ui == "Manual":

        # -----------------------------------------------------
        # MANUAL SENSOR INPUT
        # -----------------------------------------------------

        soil_moisture = st.number_input(
            ui_text("soil_moisture"),
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=1.0,
        )

        temperature = st.number_input(
            ui_text("air_temperature"),
            min_value=-20.0,
            max_value=60.0,
            value=27.0,
            step=0.5,
        )

        humidity = st.number_input(
            ui_text("relative_humidity"),
            min_value=0.0,
            max_value=100.0,
            value=55.0,
            step=1.0,
        )

        soil_temperature = st.number_input(
            ui_text("soil_temperature"),
            min_value=-20.0,
            max_value=60.0,
            value=25.0,
            step=0.5,
        )

        ph = st.number_input(
            ui_text("soil_ph"),
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1,
        )

        ec = st.number_input(
            ui_text("soil_ec"),
            min_value=0.0,
            max_value=20.0,
            value=0.8,
            step=0.1,
        )

        sensor_request_mode = "manual"

        sensor_source_label = "Manual"

    elif sensor_mode_ui == "Simulator":

        # -----------------------------------------------------
        # SENSOR SIMULATOR
        # -----------------------------------------------------

        simulator_scenario = st.selectbox(
            ui_text("scenario"),
            [
                "normal",
                "dry",
                "wet",
                "heat",
            ],
            format_func=lambda value:
                value.replace(
                    "_",
                    " ",
                ).title(),
        )

        from field.sensor_simulator import (
            generate_sensor_reading,
        )

        simulated_sensor = (
            generate_sensor_reading(
                seed=42,
                scenario=simulator_scenario,
            )
        )

        soil_moisture = (
            simulated_sensor.soil_moisture_pct
        )

        temperature = (
            simulated_sensor.air_temperature_c
        )

        humidity = (
            simulated_sensor.relative_humidity_pct
        )

        soil_temperature = (
            simulated_sensor.soil_temperature_c
        )

        ph = (
            simulated_sensor.soil_ph
        )

        ec = (
            simulated_sensor.soil_ec_ms_cm
        )

        sensor_request_mode = "manual"

        sensor_source_label = "Simulator"

        st.info(
            f"Simulator scenario: "
            f"**{simulator_scenario.upper()}**"
        )

        # Show the generated values before scanning.
        simulator_columns = st.columns(
            3
        )

        with simulator_columns[0]:

            st.metric(
                "Moisture",
                f"{soil_moisture:.1f}%",
            )

        with simulator_columns[1]:

            st.metric(
                "Temperature",
                f"{temperature:.1f} °C",
            )

        with simulator_columns[2]:

            st.metric(
                "Humidity",
                f"{humidity:.1f}%",
            )

    else:

        # -----------------------------------------------------
        # LIVE ESP32 SENSOR INPUT
        # -----------------------------------------------------

        sensor_request_mode = "live"

        sensor_source_label = "Live ESP32"

        try:

            live_sensor_response = requests.get(
                f"{API_URL}/sensors",
                timeout=5,
            )

            live_sensor_response.raise_for_status()

            live_sensor_data = (
                live_sensor_response.json()
            )

        except Exception as exc:

            st.error(
                "Could not read the live sensor endpoint."
            )

            st.caption(
                str(exc)
            )

            live_sensor_data = {
                "available": False,
                "stale": True,
                "sensor": None,
            }

        if not live_sensor_data.get(
            "available",
            False,
        ):

            st.warning(
                "No live ESP32 sensor reading is available."
            )

            st.info(
                "Send a reading to /sensors before "
                "using Live ESP32 mode."
            )

            soil_moisture = 40.0
            temperature = 27.0
            humidity = 55.0
            soil_temperature = 25.0
            ph = 6.5
            ec = 0.8

        else:

            live_sensor = (
                live_sensor_data.get(
                    "sensor",
                    {},
                )
            )

            soil_moisture = safe_float(
                live_sensor.get(
                    "soil_moisture_pct",
                    40.0,
                )
            )

            temperature = safe_float(
                live_sensor.get(
                    "air_temperature_c",
                    27.0,
                )
            )

            humidity = safe_float(
                live_sensor.get(
                    "relative_humidity_pct",
                    55.0,
                )
            )

            soil_temperature = safe_float(
                live_sensor.get(
                    "soil_temperature_c",
                    25.0,
                )
            )

            ph = safe_float(
                live_sensor.get(
                    "soil_ph",
                    6.5,
                )
            )

            ec = safe_float(
                live_sensor.get(
                    "soil_ec_ms_cm",
                    0.8,
                )
            )

            age = live_sensor_data.get(
                "age_seconds"
            )

            stale = live_sensor_data.get(
                "stale",
                False,
            )

            if stale:

                st.error(
                    "Live ESP32 reading is stale."
                )

                if age is not None:

                    st.caption(
                        f"Reading age: "
                        f"{float(age):.1f} seconds"
                    )

            else:

                if age is not None:

                    st.success(
                        f"Live ESP32 connected — "
                        f"reading age: "
                        f"{float(age):.1f}s"
                    )

                else:

                    st.success(
                        "Live ESP32 connected."
                    )

            live_columns = st.columns(
                3
            )

            with live_columns[0]:

                st.metric(
                    "Moisture",
                    f"{soil_moisture:.1f}%",
                )

            with live_columns[1]:

                st.metric(
                    "Temperature",
                    f"{temperature:.1f} °C",
                )

            with live_columns[2]:

                st.metric(
                    "Humidity",
                    f"{humidity:.1f}%",
                )

    st.divider()

    pest_confidence = st.slider(
        ui_text("pest_threshold"),
        min_value=0.10,
        max_value=0.95,
        value=DEFAULT_PEST_CONFIDENCE,
        step=0.05,
    )


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.subheader(ui_text("plant_image"))

uploaded_file = st.file_uploader(
    ui_text("upload_image"),
    type=[
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "webp",
    ],
    help=(
        "Upload a clear, well-lit image "
        "of the plant or affected leaf."
    ),
)

uploaded_image = None

if uploaded_file is not None:

    try:

        image_bytes = uploaded_file.getvalue()

        uploaded_image = Image.open(
            io.BytesIO(
                image_bytes
            )
        ).convert(
            "RGB"
        )

        st.image(
            uploaded_image,
            caption=(
                f"Uploaded: "
                f"{uploaded_file.name}"
            ),
            width=IMAGE_DISPLAY_WIDTH,
        )

        st.caption(
            f"Image size: "
            f"{uploaded_image.width} × "
            f"{uploaded_image.height}px"
        )

    except Exception as exc:

        st.error(
            f"Could not read image: {exc}"
        )


# =========================================================
# SCAN BUTTON
# =========================================================

scan_clicked = st.button(
    ui_text("scan_plant"),
    type="primary",
    use_container_width=True,
)


# =========================================================
# RUN SCAN
# =========================================================

if scan_clicked:

    if uploaded_file is None:

        st.error(
            "Please upload a plant image first."
        )

        st.stop()

    if uploaded_image is None:

        st.error(
            "The uploaded image could not be read."
        )

        st.stop()

    if not api_online:

        st.error(
            "The Smart Farm API is not running."
        )

        st.code(
            "python -m uvicorn api.app:app "
            "--host 127.0.0.1 --port 8000"
        )

        st.stop()


    # =====================================================
    # PREPARE REQUEST
    # =====================================================

    files = {
        "image": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type
            or "application/octet-stream",
        )
    }

    # =====================================================
    # SENSOR REQUEST DATA
    # =====================================================

    if sensor_mode_ui == "Live ESP32":

        data = {
            "crop":
                crop,

            "sensor_mode":
                "live",

            "pest_confidence":
                str(
                    pest_confidence
                ),
        }

    else:

        data = {
            "crop":
                crop,

            "sensor_mode":
                "manual",

            "soil_moisture":
                str(
                    soil_moisture
                ),

            "temperature":
                str(
                    temperature
                ),

            "humidity":
                str(
                    humidity
                ),

            "soil_temperature":
                str(
                    soil_temperature
                ),

            "ph":
                str(
                    ph
                ),

            "ec":
                str(
                    ec
                ),

            "pest_confidence":
                str(
                    pest_confidence
                ),
        }


    # =====================================================
    # API REQUEST
    # =====================================================

    with st.spinner(
        "Running crop-specific AI analysis..."
    ):

        try:

            response = requests.post(
                f"{API_URL}/scan",
                files=files,
                data=data,
                timeout=300,
            )

            response.raise_for_status()

            result = response.json()

            st.session_state.scan_result = result
            st.session_state.scan_image = uploaded_image
            st.session_state.agro_gpt_response = None

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to the Smart Farm API."
            )

            st.stop()

        except requests.exceptions.Timeout:

            st.error(
                "The scan timed out."
            )

            st.stop()

        except requests.exceptions.HTTPError as exc:

            st.error(
                f"API returned an error: {exc}"
            )

            try:

                st.json(
                    response.json()
                )

            except Exception:

                st.code(
                    response.text
                )

            st.stop()

        except Exception as exc:

            st.error(
                f"Unexpected scan error: {exc}"
            )

            st.stop()


if st.session_state.scan_result is not None:
    result = st.session_state.scan_result

    if st.session_state.scan_image is not None:
        uploaded_image = st.session_state.scan_image

    vision = result.get(
        "vision",
        {},
    )

    # =====================================================
    # EXTRACT RESPONSE
    # =====================================================

    disease = vision.get(
        "disease",
        {},
    )

    nutrient = vision.get(
        "nutrient",
        {},
    )

    pests = vision.get(
        "pests",
        [],
    )

    if not isinstance(
        pests,
        list,
    ):
        pests = []

    quality = result.get(
        "image_quality",
        {},
    )

    environment = result.get(
        "environmental_risk",
        {},
    )

    diagnostic = result.get(
        "diagnostic_attention",
        {},
    )

    overall = result.get(
        "overall_risk",
        {},
    )

    warnings = result.get(
        "warnings",
        [],
    )

    sensors = result.get(
        "sensors",
        {},
    )

    recommendation = result.get(
        "recommendation",
        "No recommendation available.",
    )

    irrigation = get_irrigation_from_result(
        result
    )

    if st.session_state.scan_result is not None:

        # =====================================================
        # AGROGPT ADVISORY
        # =====================================================

        st.divider()

        st.subheader(
            ui_text("agrogpt")
        )

        st.caption(
            "Ask the agricultural assistant using the "
            "current AI findings and sensor readings."
        )

        agro_question = st.text_area(
            ui_text("ask_agrogpt"),
            value=ui_text("default_question"),
            key="agro_gpt_question",
            height=90,
        )

        agro_col1, agro_col2 = st.columns(
            [1, 4],
            gap="medium",
        )

        with agro_col1:
            ask_agro_gpt = st.button(
                ui_text("ask_agrogpt"),
                type="primary",
                use_container_width=True,
                key="ask_agro_gpt_button",
            )

        if ask_agro_gpt:

            disease_name = (
                disease.get("class")
                if disease.get("available", False)
                else None
            )

            if disease_name:
                disease_name = str(
                    disease_name
                ).strip()

            nutrient_name = (
                nutrient.get("class")
                if nutrient.get("available", False)
                else None
            )

            if nutrient_name:
                nutrient_name = str(
                    nutrient_name
                ).strip()

            pest_names = []

            for pest_item in pests:

                if not isinstance(
                    pest_item,
                    dict,
                ):
                    continue

                pest_name = pest_item.get(
                    "class"
                )

                if pest_name:
                    pest_names.append(
                        str(pest_name)
                    )

            sensor_payload = {
                "soil_moisture": sensors.get(
                    "soil_moisture_pct"
                ),
                "temperature": sensors.get(
                    "air_temperature_c"
                ),
            }

            advisory_query = (
                agro_question
            )

            context_parts = []

            if pest_names:
                context_parts.append(
                    "Detected pest(s): "
                    + ", ".join(pest_names)
                    + "."
                )

            if nutrient_name:
                context_parts.append(
                    "Nutrient result: "
                    + nutrient_name
                    + "."
                )

            overall_level = overall.get(
                "level"
            )

            if overall_level:
                context_parts.append(
                    "Overall prototype field risk: "
                    + str(overall_level)
                    + "."
                )

            irrigation_status = irrigation.get(
                "status"
            )

            if irrigation_status:
                context_parts.append(
                    "Irrigation advisory: "
                    + str(irrigation_status)
                    + "."
                )

            if context_parts:
                advisory_query = (
                    advisory_query
                    + "\n\nCurrent scan context:\n"
                    + " ".join(context_parts)
                )

            advisory_payload = {
                "crop": crop,
                "disease": disease_name,
                "weather": {},
                "sensor_readings": sensor_payload,
                "query": advisory_query,
                "language": st.session_state.get(
                    "language",
                    "English",
                ),
            }

            with st.spinner(
                "AgroGPT is preparing your advisory..."
            ):

                try:

                    advisory_response = requests.post(
                        f"{API_URL}/advisory",
                        json=advisory_payload,
                        timeout=120,
                    )

                    advisory_response.raise_for_status()

                    advisory_data = (
                        advisory_response.json()
                    )

                    if advisory_data:
                        st.session_state.agro_gpt_response = (
                            advisory_data
                        )

                except requests.RequestException as exc:

                    st.error(
                        "AgroGPT request failed: "
                        f"{exc}"
                    )

                    advisory_data = None

                except ValueError as exc:

                    st.error(
                        "AgroGPT returned invalid JSON: "
                        f"{exc}"
                    )

                    advisory_data = None


        if st.session_state.agro_gpt_response:

            advisory_data = (
                st.session_state.agro_gpt_response
            )

            chatbot_reply = advisory_data.get(
                "chatbot_reply",
                "",
            )

            recommendation = advisory_data.get(
                "recommendation",
                {},
            )

            st.markdown(
                "#### AgroGPT Response"
            )

            if chatbot_reply:
                st.markdown(
                    chatbot_reply
                )

            with st.expander(
                ui_text("structured")
            ):
                st.json(
                    recommendation
                )


    # =====================================================
    # RESULTS HEADER
    # =====================================================

    st.divider()

    st.header(
        f"📊 {crop_display_name(crop)} Field Scan"
    )


    # =====================================================
    # SCAN IMAGE
    # =====================================================

    st.subheader(
        "📸 Scan Image"
    )

    if (
        pests
        and has_bounding_boxes(
            pests
        )
    ):

        try:

            annotated_image = (
                draw_pest_annotations(
                    uploaded_image,
                    pests,
                )
            )

            st.image(
                annotated_image,
                caption=(
                    "Pest detection image — "
                    "bounding boxes show detected pests"
                ),
                width=IMAGE_DISPLAY_WIDTH,
            )

        except Exception as exc:

            st.warning(
                f"Could not create annotated image: {exc}"
            )

            st.image(
                uploaded_image,
                caption="Uploaded image",
                width=IMAGE_DISPLAY_WIDTH,
            )

    else:

        st.image(
            uploaded_image,
            caption=(
                "Image used for AI analysis"
            ),
            width=IMAGE_DISPLAY_WIDTH,
        )


    # =====================================================
    # AI FINDINGS
    # =====================================================

    st.subheader(ui_text("ai_findings"))

    (
        disease_column,
        nutrient_column,
        pest_column,
    ) = st.columns(
        3,
        gap="medium",
    )


    # =====================================================
    # DISEASE
    # =====================================================

    with disease_column:

        st.markdown(
            ui_text("disease")
        )

        if disease.get(
            "available",
            False,
        ):

            disease_name = disease.get(
                "class",
                "Unknown",
            )

            disease_confidence = disease.get(
                "confidence",
                0.0,
            )

            disease_status = disease.get(
                "status",
                ui_text("unknown"),
            )

            st.write(
                f"**{disease_name}**"
            )

            st.metric(
                ui_text("top1_confidence"),
                format_confidence(
                    disease_confidence
                ),
            )

            if (
                disease_status
                == ui_text("confident")
            ):

                st.success(
                    ui_text("confident")
                )

            elif (
                disease_status
                == ui_text("uncertain")
            ):

                st.warning(
                    ui_text("uncertain")
                )

            else:

                st.info(
                    disease_status
                )

            top_predictions = disease.get(
                "top_predictions",
                [],
            )

            if len(
                top_predictions
            ) > 1:

                with st.expander(
                    ui_text("top2_disease")
                ):

                    for index, prediction in enumerate(
                        top_predictions,
                        start=1,
                    ):

                        st.write(
                            f"{index}. "
                            f"{prediction.get('class', 'Unknown')} "
                            f"— "
                            f"{format_confidence(
                                prediction.get(
                                    "confidence",
                                    0.0,
                                )
                            )}"
                        )

        else:

            st.info(
                ui_text("disease_unavailable")
            )


    # =====================================================
    # NUTRIENT
    # =====================================================

    with nutrient_column:

        st.markdown(
            ui_text("nutrient")
        )

        if nutrient.get(
            "available",
            False,
        ):

            nutrient_name = nutrient.get(
                "class",
                "Unknown",
            )

            nutrient_confidence = nutrient.get(
                "confidence",
                0.0,
            )

            nutrient_status = nutrient.get(
                "status",
                ui_text("unknown"),
            )

            st.write(
                f"**{nutrient_name}**"
            )

            st.metric(
                ui_text("top1_confidence"),
                format_confidence(
                    nutrient_confidence
                ),
            )

            if (
                nutrient_status
                == ui_text("confident")
            ):

                st.success(
                    ui_text("confident")
                )

            elif (
                nutrient_status
                == ui_text("uncertain")
            ):

                st.warning(
                    ui_text("uncertain")
                )

            else:

                st.info(
                    nutrient_status
                )

            top_predictions = nutrient.get(
                "top_predictions",
                [],
            )

            if len(
                top_predictions
            ) > 1:

                with st.expander(
                    ui_text("top2_nutrient")
                ):

                    for index, prediction in enumerate(
                        top_predictions,
                        start=1,
                    ):

                        st.write(
                            f"{index}. "
                            f"{prediction.get('class', 'Unknown')} "
                            f"— "
                            f"{format_confidence(
                                prediction.get(
                                    'confidence',
                                    0.0,
                                )
                            )}"
                        )

        else:

            st.info(
                ui_text("not_available")
            )


    # =====================================================
    # PESTS
    # =====================================================

    with pest_column:

        st.markdown(
            ui_text("pests")
        )

        crop_has_pest = crop in {
            "apple",
            "banana",
            "corn",
            "citrus",
            "grape",
            "mango",
            "peach",
            "potato",
            "rice",
            "tomato",
        }

        if not crop_has_pest:

            st.info(
                ui_text("not_available")
            )

        else:

            pest_count = result.get(
                "vision",
                {}
            ).get(
                "pest_count",
                len(pests),
            )

            st.metric(
                ui_text("pest_detections"),
                int(pest_count),
            )

            if not pests:

                st.success(
                    ui_text("no_pests")
                )

            elif has_bounding_boxes(
                pests
            ):

                summary: dict[
                    str,
                    int,
                ] = {}

                for pest in pests:

                    name = pest.get(
                        "class",
                        "Unknown",
                    )

                    summary[name] = (
                        summary.get(
                            name,
                            0,
                        )
                        + 1
                    )

                st.markdown(
                    f"#### {ui_text('summary')}"
                )

                for name, count in sorted(
                    summary.items()
                ):

                    st.write(
                        f"**{name}:** {count}"
                    )

                with st.expander(
                    ui_text("detection_details")
                ):

                    for index, pest in enumerate(
                        pests,
                        start=1,
                    ):

                        name = pest.get(
                            "class",
                            "Unknown",
                        )

                        confidence = pest.get(
                            "confidence",
                            0.0,
                        )

                        bbox = pest.get(
                            "bbox"
                        )

                        st.write(
                            f"**{index}. {name}**"
                        )

                        st.write(
                            "Confidence: "
                            + format_confidence(
                                confidence
                            )
                        )

                        if bbox is not None:

                            st.write(
                                f"Bounding box: {bbox}"
                            )

                        if index < len(
                            pests
                        ):

                            st.divider()

            else:

                pest = pests[0]

                name = pest.get(
                    "class",
                    "Unknown",
                )

                confidence = pest.get(
                    "confidence",
                    0.0,
                )

                st.metric(
                    ui_text("detected_pest"),
                    str(
                        name
                    ),
                )

                st.metric(
                    ui_text("confidence"),
                    format_confidence(
                        confidence
                    ),
                )

                st.success(
                    ui_text("pest_detection_result")
                )

                st.caption(
                    "This model identifies the most "
                    "likely pest in the image. It does "
                    "not provide individual pest counts "
                    "or bounding boxes."
                )


    # =====================================================
    # IRRIGATION ADVISORY
    # =====================================================

    st.divider()

    st.subheader(
        ui_text("irrigation")
    )

    irrigation_status = str(
        irrigation.get(
            "status",
            "UNAVAILABLE",
        )
    )

    irrigation_score = safe_float(
        irrigation.get(
            "score",
            0.0,
        )
    )

    irrigation_reason = str(
        irrigation.get(
            "reason",
            "No irrigation advisory available.",
        )
    )

    irrigation_columns = st.columns(
        3
    )

    with irrigation_columns[0]:

        st.metric(
            "Status",
            irrigation_status,
        )

    with irrigation_columns[1]:

        st.metric(
            ui_text("irrigation_score"),
            f"{irrigation_score:.1f}/100",
        )

    with irrigation_columns[2]:

        soil_value = safe_float(
            irrigation.get(
                "soil_moisture_pct",
                sensors.get(
                    "soil_moisture_pct",
                    0.0,
                ),
            )
        )

        st.metric(
            "Soil Moisture",
            f"{soil_value:.1f}%",
        )


    if irrigation_status == "URGENT IRRIGATION":

        st.error(
            f"🚨 {irrigation_reason}"
        )

    elif irrigation_status == "IRRIGATION RECOMMENDED":

        st.warning(
            f"💧 {irrigation_reason}"
        )

    elif irrigation_status == "AVOID IRRIGATION":

        st.error(
            f"🛑 {irrigation_reason}"
        )

    elif irrigation_status == "MONITOR":

        st.info(
            f"👀 {irrigation_reason}"
        )

    elif irrigation_status == "NO IRRIGATION":

        st.success(
            f"✅ {irrigation_reason}"
        )

    else:

        st.info(
            irrigation_reason
        )


    with st.expander(
        "Irrigation decision details"
    ):

        details = irrigation.get(
            "details",
            {},
        )

        if isinstance(
            details,
            dict,
        ):

            for key, value in details.items():

                st.write(
                    f"**{str(key).replace('_', ' ').title()}:** "
                    f"{value}"
                )


        st.caption(
            "The irrigation advisory is a prototype "
            "operational decision based on sensor inputs "
            "and crop-specific thresholds. It is not an "
            "agronomic prescription."
        )


    # =====================================================
    # RISK SUMMARY
    # =====================================================

    st.divider()

    st.subheader(
        ui_text("risk_summary")
    )

    (
        risk_column_1,
        risk_column_2,
    ) = st.columns(
        2
    )

    with risk_column_1:

        overall_score = safe_float(
            overall.get(
                "score",
                0.0,
            )
        )

        overall_level = overall.get(
            "level",
            ui_text("unknown"),
        )

        st.metric(
            ui_text("operational_priority"),
            overall_level,
            f"{overall_score:.1f}/100",
        )

    with risk_column_2:

        environmental_score = safe_float(
            environment.get(
                "overall_risk",
                0.0,
            )
        )

        st.metric(
            "Environmental Risk",
            f"{environmental_score:.1f}/100",
        )


    # =====================================================
    # DIAGNOSTIC ATTENTION
    # =====================================================

    st.markdown(
        ui_text("diagnostic_attention")
    )

    (
        attention_1,
        attention_2,
        attention_3,
    ) = st.columns(
        3
    )

    with attention_1:

        st.metric(
            "Disease",
            f"{safe_float(
                diagnostic.get(
                    'disease',
                    0.0,
                )
            ):.1f}",
        )

    with attention_2:

        st.metric(
            "Nutrient",
            f"{safe_float(
                diagnostic.get(
                    'nutrient',
                    0.0,
                )
            ):.1f}",
        )

    with attention_3:

        st.metric(
            "Pest",
            f"{safe_float(
                diagnostic.get(
                    'pest',
                    0.0,
                )
            ):.1f}",
        )


    st.caption(
        "Diagnostic attention is a prototype operational "
        "indicator, not a measurement of disease severity."
    )


    # =====================================================
    # ENVIRONMENTAL RISK
    # =====================================================

    with st.expander(
        ui_text("environment_details"),
        expanded=False,
    ):

        (
            environment_1,
            environment_2,
            environment_3,
            environment_4,
        ) = st.columns(
            4
        )

        with environment_1:

            st.metric(
                ui_text("water_stress"),
                f"{safe_float(
                    environment.get(
                        'water_stress',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_2:

            st.metric(
                ui_text("heat_stress"),
                f"{safe_float(
                    environment.get(
                        'heat_stress',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_3:

            st.metric(
                ui_text("waterlogging"),
                f"{safe_float(
                    environment.get(
                        'waterlogging',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_4:

            st.metric(
                ui_text("fungal_environment"),
                str(
                    environment.get(
                        "fungal_environment",
                        "normal",
                    )
                ).title(),
            )


    # =====================================================
    # SENSOR READINGS
    # =====================================================

    with st.expander(
        ui_text("sensor_readings"),
        expanded=False,
    ):

        (
            sensor_1,
            sensor_2,
            sensor_3,
            sensor_4,
            sensor_5,
            sensor_6,
        ) = st.columns(
            6
        )

        with sensor_1:

            st.metric(
                "Soil Moisture",
                f"{safe_float(
                    sensors.get(
                        'soil_moisture_pct',
                        0.0,
                    )
                ):.1f}%",
            )

        with sensor_2:

            st.metric(
                "Air Temperature",
                f"{safe_float(
                    sensors.get(
                        'air_temperature_c',
                        0.0,
                    )
                ):.1f} °C",
            )

        with sensor_3:

            st.metric(
                "Humidity",
                f"{safe_float(
                    sensors.get(
                        'relative_humidity_pct',
                        0.0,
                    )
                ):.1f}%",
            )

        with sensor_4:

            st.metric(
                "Soil Temperature",
                f"{safe_float(
                    sensors.get(
                        'soil_temperature_c',
                        0.0,
                    )
                ):.1f} °C",
            )

        with sensor_5:

            st.metric(
                "Soil pH",
                f"{safe_float(
                    sensors.get(
                        'soil_ph',
                        0.0,
                    )
                ):.2f}",
            )

        with sensor_6:

            st.metric(
                "Soil EC",
                f"{safe_float(
                    sensors.get(
                        'soil_ec_ms_cm',
                        0.0,
                    )
                ):.2f} mS/cm",
            )


    # =====================================================
    # WARNINGS
    # =====================================================

    if warnings:

        st.divider()

        st.subheader(
            ui_text("warnings")
        )

        for warning in warnings:

            st.warning(
                warning
            )


    # =====================================================
    # RECOMMENDATION
    # =====================================================

    st.divider()

    st.subheader(
        ui_text("recommendation_heading")
    )

    st.info(
        recommendation
    )


    # =====================================================
    # DISCLAIMER
    # =====================================================

    disclaimer = result.get(
        "prototype_disclaimer"
    )

    if disclaimer:

        st.caption(
            disclaimer
        )


    # =====================================================
    # RAW JSON
    # =====================================================

    with st.expander(
        ui_text("raw_json")
    ):

        st.json(
            result
        )


    # =====================================================
    # DOWNLOAD
    # =====================================================

    st.download_button(
        ui_text("download_json"),
        data=json.dumps(
            result,
            indent=2,
        ),
        file_name=(
            f"{crop}_field_scan_result.json"
        ),
        mime="application/json",
        use_container_width=True,
    )


    # =========================================================
# FIELD HISTORY
# =========================================================

st.divider()

st.header(
    ui_text("field_history")
)

history_summary = get_history_summary(
    crop=crop
)

history_records = get_history(
    crop=crop,
    limit=50,
)

summary_1, summary_2, summary_3, summary_4 = (
    st.columns(4)
)

with summary_1:

    st.metric(
        ui_text("scans"),
        history_summary["scans"],
    )

with summary_2:

    avg_moisture = (
        history_summary["avg_moisture"]
    )

    st.metric(
        ui_text("avg_moisture"),
        (
            f"{avg_moisture:.1f}%"
            if avg_moisture is not None
            else "—"
        ),
    )

with summary_3:

    avg_temp = (
        history_summary["avg_temperature"]
    )

    st.metric(
        ui_text("avg_temperature"),
        (
            f"{avg_temp:.1f} °C"
            if avg_temp is not None
            else "—"
        ),
    )

with summary_4:

    irrigation_events = (
        history_summary[
            "irrigation_events"
        ]
    )

    st.metric(
        ui_text("irrigation_events"),
        irrigation_events,
    )

if history_records:

    import pandas as pd

    history_dataframe = pd.DataFrame(
        history_records
    )

    display_columns = [
        "timestamp",
        "crop",
        "soil_moisture_pct",
        "air_temperature_c",
        "disease",
        "disease_confidence",
        "nutrient",
        "nutrient_confidence",
        "pest",
        "pest_confidence",
        "pest_count",
        "irrigation_status",
        "irrigation_score",
        "overall_risk",
        "overall_level",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in history_dataframe.columns
    ]

    st.dataframe(
        history_dataframe[
            available_columns
        ],
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info(
        "No historical scans recorded for "
        f"{crop_display_name(crop)} yet."
    )


# =========================================================
# FIELD HISTORY TRENDS
# =========================================================

st.divider()

st.header(
    ui_text("field_history_trends")
)

try:

    history_response = requests.get(
        f"{API_URL}/history",
        params={
            "crop": crop,
            "limit": 100,
        },
        timeout=10,
    )

    history_response.raise_for_status()

    history_payload = (
        history_response.json()
    )

    history_records = history_payload.get(
        "records",
        [],
    )

except Exception as exc:

    history_records = []

    st.warning(
        f"Could not load field history: {exc}"
    )

if not history_records:

    st.info(
        f"No historical records available for "
        f"{crop_display_name(crop)} yet."
    )

else:

    import pandas as pd

    history_df = pd.DataFrame(
        history_records
    )

    # -----------------------------------------------------
    # PREPARE DATA
    # -----------------------------------------------------

    if "timestamp" in history_df.columns:

        history_df["timestamp"] = (
            pd.to_datetime(
                history_df["timestamp"],
                errors="coerce",
            )
        )

        history_df = (
            history_df
            .sort_values(
                "timestamp"
            )
            .reset_index(
                drop=True
            )
        )

    # -----------------------------------------------------
    # SUMMARY METRICS
    # -----------------------------------------------------

    history_metric_1, history_metric_2, history_metric_3, history_metric_4 = (
        st.columns(4)
    )

    with history_metric_1:

        st.metric(
            "Total Scans",
            len(history_df),
        )

    with history_metric_2:

        if "soil_moisture_pct" in history_df:

            avg_moisture = (
                pd.to_numeric(
                    history_df[
                        "soil_moisture_pct"
                    ],
                    errors="coerce",
                ).mean()
            )

            if pd.notna(
                avg_moisture
            ):

                st.metric(
                    ui_text("avg_moisture"),
                    f"{avg_moisture:.1f}%",
                )

            else:

                st.metric(
                    ui_text("avg_moisture"),
                    "—",
                )

        else:

            st.metric(
                ui_text("avg_moisture"),
                "—",
            )

    with history_metric_3:

        if "air_temperature_c" in history_df:

            avg_temperature = (
                pd.to_numeric(
                    history_df[
                        "air_temperature_c"
                    ],
                    errors="coerce",
                ).mean()
            )

            if pd.notna(
                avg_temperature
            ):

                st.metric(
                    ui_text("avg_temperature"),
                    f"{avg_temperature:.1f} °C",
                )

            else:

                st.metric(
                    ui_text("avg_temperature"),
                    "—",
                )

        else:

            st.metric(
                ui_text("avg_temperature"),
                "—",
            )

    with history_metric_4:

        irrigation_events = 0

        if "irrigation_required" in history_df:

            irrigation_events = int(
                pd.to_numeric(
                    history_df[
                        "irrigation_required"
                    ],
                    errors="coerce",
                )
                .fillna(
                    0
                )
                .sum()
            )

        st.metric(
            ui_text("irrigation_events"),
            irrigation_events,
        )

    # -----------------------------------------------------
    # SENSOR TRENDS
    # -----------------------------------------------------

    st.markdown(
        ui_text("sensor_trends")
    )

    # =====================================================
    # SOIL MOISTURE
    # =====================================================

    if (
        "timestamp" in history_df.columns
        and "soil_moisture_pct" in history_df.columns
    ):

        moisture_df = history_df[
            [
                "timestamp",
                "soil_moisture_pct",
            ]
        ].copy()

        moisture_df[
            "soil_moisture_pct"
        ] = pd.to_numeric(
            moisture_df[
                "soil_moisture_pct"
            ],
            errors="coerce",
        )

        moisture_df = (
            moisture_df
            .dropna()
            .set_index(
                "timestamp"
            )
        )

        if not moisture_df.empty:

            st.markdown(
                "#### Soil Moisture"
            )

            st.line_chart(
                moisture_df[
                    "soil_moisture_pct"
                ],
                y_label="Moisture (%)",
                x_label=ui_text("time"),
            )

    # =====================================================
    # TEMPERATURE
    # =====================================================

    if (
        "timestamp" in history_df.columns
        and "air_temperature_c" in history_df.columns
    ):

        temperature_df = history_df[
            [
                "timestamp",
                "air_temperature_c",
            ]
        ].copy()

        temperature_df[
            "air_temperature_c"
        ] = pd.to_numeric(
            temperature_df[
                "air_temperature_c"
            ],
            errors="coerce",
        )

        temperature_df = (
            temperature_df
            .dropna()
            .set_index(
                "timestamp"
            )
        )

        if not temperature_df.empty:

            st.markdown(
                "#### Air Temperature"
            )

            st.line_chart(
                temperature_df[
                    "air_temperature_c"
                ],
                y_label="Temperature (°C)",
                x_label=ui_text("time"),
            )

    # =====================================================
    # OVERALL RISK
    # =====================================================

    if (
        "timestamp" in history_df.columns
        and "overall_risk" in history_df.columns
    ):

        risk_df = history_df[
            [
                "timestamp",
                "overall_risk",
            ]
        ].copy()

        risk_df[
            "overall_risk"
        ] = pd.to_numeric(
            risk_df[
                "overall_risk"
            ],
            errors="coerce",
        )

        risk_df = (
            risk_df
            .dropna()
            .set_index(
                "timestamp"
            )
        )

        if not risk_df.empty:

            st.markdown(
                "#### Overall Risk"
            )

            st.line_chart(
                risk_df[
                    "overall_risk"
                ],
                y_label=ui_text("risk_score"),
                x_label=ui_text("time"),
            )

    # =====================================================
    # IRRIGATION SCORE
    # =====================================================

    if (
        "timestamp" in history_df.columns
        and "irrigation_score" in history_df.columns
    ):

        irrigation_df = history_df[
            [
                "timestamp",
                "irrigation_score",
            ]
        ].copy()

        irrigation_df[
            "irrigation_score"
        ] = pd.to_numeric(
            irrigation_df[
                "irrigation_score"
            ],
            errors="coerce",
        )

        irrigation_df = (
            irrigation_df
            .dropna()
            .set_index(
                "timestamp"
            )
        )

        if not irrigation_df.empty:

            st.markdown(
                "#### Irrigation Score"
            )

            st.line_chart(
                irrigation_df[
                    "irrigation_score"
                ],
                y_label=ui_text("score"),
                x_label=ui_text("time"),
            )

    # =====================================================
    # RECENT EVENTS
    # =====================================================

    st.markdown(
        ui_text("recent_events")
    )

    event_columns = [
        "timestamp",
        "disease",
        "nutrient",
        "pest",
        "pest_count",
        "irrigation_status",
        "overall_level",
    ]

    available_event_columns = [
        column
        for column in event_columns
        if column in history_df.columns
    ]

    if available_event_columns:

        recent_events = (
            history_df[
                available_event_columns
            ]
            .sort_values(
                "timestamp",
                ascending=False,
            )
            .head(10)
            .copy()
        )

        if (
            "timestamp"
            in recent_events.columns
        ):

            recent_events[
                "timestamp"
            ] = recent_events[
                "timestamp"
            ].astype(
                str
            )

        st.dataframe(
            recent_events,
            use_container_width=True,
            hide_index=True,
        )

    # =====================================================
    # COMPLETE HISTORY
    # =====================================================

    with st.expander(
        ui_text("view_history")
    ):

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )