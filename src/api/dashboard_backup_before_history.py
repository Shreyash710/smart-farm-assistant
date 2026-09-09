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


def crop_display_name(
    crop: str,
) -> str:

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
# HEADER
# =========================================================

st.title(
    "🌱 Smart Farm Assistant"
)

st.caption(
    "AI-assisted multi-crop plant health and field assessment"
)


# =========================================================
# API STATUS
# =========================================================

api_online = api_is_available()

if api_online:

    st.success(
        "Smart Farm API: Connected",
        icon="✅",
    )

else:

    st.error(
        "Smart Farm API: Disconnected",
        icon="⚠️",
    )

    st.code(
        "python -m uvicorn api.app:app "
        "--host 127.0.0.1 --port 8000"
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header(
        "Field Scan"
    )

    available_crops = get_available_crops()

    default_crops = [
        "apple",
        "banana",
        "bell_pepper",
        "cherry",
        "corn",
        "grape",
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
        "Crop",
        crop_options,
        format_func=crop_display_name,
    )

    st.subheader(
        "Sensor Source"
    )

    sensor_mode_ui = st.radio(
        "Mode",
        [
            "Manual",
            "Simulator",
            "Live ESP32",
        ],
        horizontal=False,
    )

    st.divider()

    if sensor_mode_ui == "Manual":

        soil_moisture = st.number_input(
            "Soil Moisture (%)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=1.0,
        )

        temperature = st.number_input(
            "Air Temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=27.0,
            step=0.5,
        )

        humidity = st.number_input(
            "Relative Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=55.0,
            step=1.0,
        )

        soil_temperature = st.number_input(
            "Soil Temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=25.0,
            step=0.5,
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1,
        )

        ec = st.number_input(
            "Soil EC (mS/cm)",
            min_value=0.0,
            max_value=20.0,
            value=0.8,
            step=0.1,
        )

    elif sensor_mode_ui == "Simulator":

        simulator_scenario = st.selectbox(
            "Scenario",
            [
                "normal",
                "dry",
                "wet",
                "heat",
            ],
        )

        from sensors.simulator import (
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

        st.info(
            f"Simulator: "
            f"{simulator_scenario.upper()}"
        )

    else:

        live_sensor_response = requests.get(
            f"{API_URL}/sensors",
            timeout=5,
        )

        live_sensor_data = (
            live_sensor_response.json()
        )

        if not live_sensor_data.get(
            "available",
            False,
        ):

            st.warning(
                "No live ESP32 sensor reading available."
            )

            soil_moisture = 40.0
            temperature = 27.0
            humidity = 55.0
            soil_temperature = 25.0
            ph = 6.5
            ec = 0.8

        else:

            live_sensor = (
                live_sensor_data["sensor"]
            )

            soil_moisture = (
                live_sensor[
                    "soil_moisture_pct"
                ]
            )

            temperature = (
                live_sensor[
                    "air_temperature_c"
                ]
            )

            humidity = (
                live_sensor[
                    "relative_humidity_pct"
                ]
            )

            soil_temperature = (
                live_sensor[
                    "soil_temperature_c"
                ]
            )

            ph = (
                live_sensor[
                    "soil_ph"
                ]
            )

            ec = (
                live_sensor[
                    "soil_ec_ms_cm"
                ]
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
                    f"Live sensor is stale "
                    f"({age:.1f}s old)."
                )

            else:

                st.success(
                    f"Live ESP32 connected — "
                    f"reading age: {age:.1f}s"
                )

    st.divider()

    pest_confidence = st.slider(
        "Pest Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=DEFAULT_PEST_CONFIDENCE,
        step=0.05,
    )


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.subheader(
    "📷 Plant Image"
)

uploaded_file = st.file_uploader(
    "Upload a plant image",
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
    "🔍 Scan Plant",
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

    if sensor_mode_ui == "Live ESP32":

        request_sensor_mode = "live"

    else:

        request_sensor_mode = "manual"

    data = {
        "crop":
            crop,

        "sensor_mode":
            request_sensor_mode,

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


    # =====================================================
    # EXTRACT RESPONSE
    # =====================================================

    vision = result.get(
        "vision",
        {},
    )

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

    st.subheader(
        "🤖 AI Findings"
    )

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
            "### 🦠 Disease"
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
                "UNKNOWN",
            )

            st.write(
                f"**{disease_name}**"
            )

            st.metric(
                "Top-1 Confidence",
                format_confidence(
                    disease_confidence
                ),
            )

            if (
                disease_status
                == "CONFIDENT"
            ):

                st.success(
                    "CONFIDENT"
                )

            elif (
                disease_status
                == "UNCERTAIN"
            ):

                st.warning(
                    "UNCERTAIN"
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
                    "Top-2 disease predictions"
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
                "Disease analysis unavailable."
            )


    # =====================================================
    # NUTRIENT
    # =====================================================

    with nutrient_column:

        st.markdown(
            "### 🧪 Nutrient"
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
                "UNKNOWN",
            )

            st.write(
                f"**{nutrient_name}**"
            )

            st.metric(
                "Top-1 Confidence",
                format_confidence(
                    nutrient_confidence
                ),
            )

            if (
                nutrient_status
                == "CONFIDENT"
            ):

                st.success(
                    "CONFIDENT"
                )

            elif (
                nutrient_status
                == "UNCERTAIN"
            ):

                st.warning(
                    "UNCERTAIN"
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
                    "Top-2 nutrient predictions"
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
                "Not available for this crop."
            )


    # =====================================================
    # PESTS
    # =====================================================

    with pest_column:

        st.markdown(
            "### 🐛 Pests"
        )

        crop_has_pest = crop in {
            "banana",
            "rice",
            "tomato",
        }

        if not crop_has_pest:

            st.info(
                "Not available for this crop."
            )

        elif not pests:

            st.success(
                "No pests above threshold."
            )

        elif has_bounding_boxes(
            pests
        ):

            st.metric(
                "Detections",
                len(
                    pests
                ),
            )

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
                "#### Summary"
            )

            for name, count in sorted(
                summary.items()
            ):

                st.write(
                    f"**{name}:** {count}"
                )

            with st.expander(
                "Detection details"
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
                "Pest identified",
                str(
                    name
                ),
            )

            st.metric(
                "Confidence",
                format_confidence(
                    confidence
                ),
            )

            st.success(
                "Pest classifier result"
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
        "💧 Irrigation Advisory"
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
            "Irrigation Score",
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
        "⚠️ Risk Summary"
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
            "UNKNOWN",
        )

        st.metric(
            "Operational Priority",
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
        "### Diagnostic Attention"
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
        "🌦 Environmental Risk Details",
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
                "Water Stress",
                f"{safe_float(
                    environment.get(
                        'water_stress',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_2:

            st.metric(
                "Heat Stress",
                f"{safe_float(
                    environment.get(
                        'heat_stress',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_3:

            st.metric(
                "Waterlogging",
                f"{safe_float(
                    environment.get(
                        'waterlogging',
                        0.0,
                    )
                ):.1f}",
            )

        with environment_4:

            st.metric(
                "Fungal Environment",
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
        "🌡 Sensor Readings",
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
            "⚠️ Warnings"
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
        "💡 Recommendation"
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
        "View Raw JSON"
    ):

        st.json(
            result
        )


    # =====================================================
    # DOWNLOAD
    # =====================================================

    st.download_button(
        "⬇ Download JSON Result",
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
    "📈 Field History"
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
        "Scans",
        history_summary["scans"],
    )

with summary_2:

    avg_moisture = (
        history_summary["avg_moisture"]
    )

    st.metric(
        "Avg Moisture",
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
        "Avg Temperature",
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
        "Irrigation Events",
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