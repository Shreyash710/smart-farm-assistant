from pathlib import Path

path = Path("src/api/dashboard.py")
text = path.read_text(encoding="utf-8")

# =========================================================
# EXTRA TRANSLATIONS
# =========================================================

extra = {
    "title": {
        "English": "🌱 Smart Farm Assistant",
        "हिंदी": "🌱 स्मार्ट फार्म असिस्टेंट",
    },
    "subtitle": {
        "English": "AI-assisted multi-crop plant health and field assessment",
        "हिंदी": "AI-सहायित बहु-फसल पौध स्वास्थ्य और खेत मूल्यांकन",
    },
    "api_connected": {
        "English": "Smart Farm API: Connected",
        "हिंदी": "Smart Farm API: कनेक्टेड",
    },
    "api_disconnected": {
        "English": "Smart Farm API: Disconnected",
        "हिंदी": "Smart Farm API: डिस्कनेक्टेड",
    },
    "field_scan": {
        "English": "Field Scan",
        "हिंदी": "फील्ड स्कैन",
    },
    "select_language": {
        "English": "Select language",
        "हिंदी": "भाषा चुनें",
    },
    "crop": {
        "English": "Crop",
        "हिंदी": "फसल",
    },
    "sensor_source": {
        "English": "Sensor Source",
        "हिंदी": "सेंसर स्रोत",
    },
    "mode": {
        "English": "Mode",
        "हिंदी": "मोड",
    },
    "manual": {
        "English": "Manual",
        "हिंदी": "मैनुअल",
    },
    "simulator": {
        "English": "Simulator",
        "हिंदी": "सिम्युलेटर",
    },
    "live_esp32": {
        "English": "Live ESP32",
        "हिंदी": "लाइव ESP32",
    },
    "soil_moisture": {
        "English": "Soil Moisture (%)",
        "हिंदी": "मिट्टी की नमी (%)",
    },
    "air_temperature": {
        "English": "Air Temperature (°C)",
        "हिंदी": "वायु तापमान (°C)",
    },
    "relative_humidity": {
        "English": "Relative Humidity (%)",
        "हिंदी": "सापेक्ष आर्द्रता (%)",
    },
    "soil_temperature": {
        "English": "Soil Temperature (°C)",
        "हिंदी": "मिट्टी का तापमान (°C)",
    },
    "soil_ph": {
        "English": "Soil pH",
        "हिंदी": "मिट्टी का pH",
    },
    "soil_ec": {
        "English": "Soil EC (mS/cm)",
        "हिंदी": "मिट्टी का EC (mS/cm)",
    },
    "scenario": {
        "English": "Scenario",
        "हिंदी": "परिदृश्य",
    },
    "pest_threshold": {
        "English": "Pest Confidence Threshold",
        "हिंदी": "कीट विश्वास सीमा",
    },
    "plant_image": {
        "English": "📷 Plant Image",
        "हिंदी": "📷 पौधे की तस्वीर",
    },
    "upload_image": {
        "English": "Upload a plant image",
        "हिंदी": "पौधे की तस्वीर अपलोड करें",
    },
    "scan_plant": {
        "English": "🔍 Scan Plant",
        "हिंदी": "🔍 पौधे को स्कैन करें",
    },
    "ai_findings": {
        "English": "🤖 AI Findings",
        "हिंदी": "🤖 AI निष्कर्ष",
    },
    "disease": {
        "English": "### 🦠 Disease",
        "हिंदी": "### 🦠 रोग",
    },
    "nutrient": {
        "English": "### 🧪 Nutrient",
        "हिंदी": "### 🧪 पोषक तत्व",
    },
    "pests": {
        "English": "### 🐛 Pests",
        "हिंदी": "### 🐛 कीट",
    },
    "top1_confidence": {
        "English": "Top-1 Confidence",
        "हिंदी": "शीर्ष-1 विश्वास स्तर",
    },
    "confident": {
        "English": "CONFIDENT",
        "हिंदी": "विश्वसनीय",
    },
    "uncertain": {
        "English": "UNCERTAIN",
        "हिंदी": "अनिश्चित",
    },
    "unknown": {
        "English": "UNKNOWN",
        "हिंदी": "अज्ञात",
    },
    "top2_disease": {
        "English": "Top-2 disease predictions",
        "हिंदी": "शीर्ष-2 रोग अनुमान",
    },
    "top2_nutrient": {
        "English": "Top-2 nutrient predictions",
        "हिंदी": "शीर्ष-2 पोषक तत्व अनुमान",
    },
    "not_available": {
        "English": "Not available for this crop.",
        "हिंदी": "इस फसल के लिए उपलब्ध नहीं है।",
    },
    "disease_unavailable": {
        "English": "Disease analysis unavailable.",
        "हिंदी": "रोग विश्लेषण उपलब्ध नहीं है।",
    },
    "pest_detections": {
        "English": "Detections",
        "हिंदी": "पहचान",
    },
    "no_pests": {
        "English": "No pests above threshold.",
        "हिंदी": "निर्धारित सीमा से ऊपर कोई कीट नहीं मिला।",
    },
    "summary": {
        "English": "Summary",
        "हिंदी": "सारांश",
    },
    "detection_details": {
        "English": "Detection details",
        "हिंदी": "पहचान विवरण",
    },
    "confidence": {
        "English": "Confidence",
        "हिंदी": "विश्वास स्तर",
    },
    "detected_pest": {
        "English": "Detected pest",
        "हिंदी": "पहचाना गया कीट",
    },
    "pest_detection_result": {
        "English": "Pest detection result",
        "हिंदी": "कीट पहचान परिणाम",
    },
    "irrigation": {
        "English": "💧 Irrigation Advisory",
        "हिंदी": "💧 सिंचाई सलाह",
    },
    "status": {
        "English": "Status",
        "हिंदी": "स्थिति",
    },
    "irrigation_score": {
        "English": "Irrigation Score",
        "हिंदी": "सिंचाई स्कोर",
    },
    "risk_summary": {
        "English": "⚠️ Risk Summary",
        "हिंदी": "⚠️ जोखिम सारांश",
    },
    "operational_priority": {
        "English": "Operational Priority",
        "हिंदी": "संचालन प्राथमिकता",
    },
    "diagnostic_attention": {
        "English": "### Diagnostic Attention",
        "हिंदी": "### निदान ध्यान",
    },
    "environment_details": {
        "English": "🌦 Environmental Risk Details",
        "हिंदी": "🌦 पर्यावरणीय जोखिम विवरण",
    },
    "water_stress": {
        "English": "Water Stress",
        "हिंदी": "जल तनाव",
    },
    "heat_stress": {
        "English": "Heat Stress",
        "हिंदी": "गर्मी तनाव",
    },
    "waterlogging": {
        "English": "Waterlogging",
        "हिंदी": "जलभराव",
    },
    "fungal_environment": {
        "English": "Fungal Environment",
        "हिंदी": "फंगल वातावरण",
    },
    "sensor_readings": {
        "English": "🌡 Sensor Readings",
        "हिंदी": "🌡 सेंसर रीडिंग",
    },
    "warnings": {
        "English": "⚠️ Warnings",
        "हिंदी": "⚠️ चेतावनियाँ",
    },
    "recommendation_heading": {
        "English": "💡 Recommendation",
        "हिंदी": "💡 सिफारिश",
    },
    "raw_json": {
        "English": "View Raw JSON",
        "हिंदी": "कच्चा JSON देखें",
    },
    "download_json": {
        "English": "⬇ Download JSON Result",
        "हिंदी": "⬇ JSON परिणाम डाउनलोड करें",
    },
    "field_history": {
        "English": "📈 Field History",
        "हिंदी": "📈 फील्ड इतिहास",
    },
    "scans": {
        "English": "Scans",
        "हिंदी": "स्कैन",
    },
    "avg_moisture": {
        "English": "Avg Moisture",
        "हिंदी": "औसत नमी",
    },
    "avg_temperature": {
        "English": "Avg Temperature",
        "हिंदी": "औसत तापमान",
    },
    "irrigation_events": {
        "English": "Irrigation Events",
        "हिंदी": "सिंचाई घटनाएँ",
    },
    "field_history_trends": {
        "English": "📈 Field History Trends",
        "हिंदी": "📈 फील्ड इतिहास के रुझान",
    },
    "sensor_trends": {
        "English": "### Sensor Trends",
        "हिंदी": "### सेंसर रुझान",
    },
    "recent_events": {
        "English": "### Recent Field Events",
        "हिंदी": "### हाल की फील्ड घटनाएँ",
    },
    "view_history": {
        "English": "View complete history",
        "हिंदी": "पूरा इतिहास देखें",
    },
    "time": {
        "English": "Time",
        "हिंदी": "समय",
    },
    "risk_score": {
        "English": "Risk Score",
        "हिंदी": "जोखिम स्कोर",
    },
    "score": {
        "English": "Score",
        "हिंदी": "स्कोर",
    },
}

# ---------------------------------------------------------
# Insert extra dictionary before ui_text helper
# ---------------------------------------------------------

anchor = "def ui_text(key: str) -> str:"

if anchor not in text:
    raise SystemExit("ui_text helper not found.")

if "EXTRA_UI_TEXT = {" not in text:
    insertion = "\nEXTRA_UI_TEXT = " + repr(extra) + "\n\n"
    text = text.replace(
        anchor,
        insertion + anchor,
        1,
    )

# ---------------------------------------------------------
# Make ui_text use EXTRA_UI_TEXT first
# ---------------------------------------------------------

old_helper = '''def ui_text(key: str) -> str:
    language = st.session_state.get(
        "language",
        "English",
    )

    return UI_TEXT.get(
        language,
        UI_TEXT["English"],
    ).get(
        key,
        key,
    )
'''

new_helper = '''def ui_text(key: str) -> str:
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
'''

if old_helper in text:
    text = text.replace(
        old_helper,
        new_helper,
        1,
    )

# ---------------------------------------------------------
# Crop names become language-aware
# ---------------------------------------------------------

crop_func_start = "def crop_display_name("
crop_pos = text.find(crop_func_start)

if crop_pos >= 0:
    crop_next = text.find("\n\n", crop_pos)

    if crop_next >= 0:
        old_crop_func = text[crop_pos:crop_next]

        new_crop_func = '''def crop_display_name(crop: str) -> str:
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
    )'''

        text = text[:crop_pos] + new_crop_func + text[crop_next:]

# ---------------------------------------------------------
# Target only actual UI calls after the helper area.
# Do NOT touch the UI_TEXT dictionary or internal logic.
# ---------------------------------------------------------

header_marker = "# HEADER"
header_pos = text.find(header_marker)

if header_pos < 0:
    raise SystemExit("HEADER section not found.")

body = text[header_pos:]

ui_replacements = {
    'st.title(\n    "🌱 Smart Farm Assistant"\n)': 'st.title(ui_text("title"))',

    'st.caption(\n    "AI-assisted multi-crop plant health and field assessment"\n)': 'st.caption(ui_text("subtitle"))',

    'st.success(\n        "Smart Farm API: Connected",\n        icon="✅",\n    )': 'st.success(ui_text("api_connected"), icon="✅")',

    'st.error(\n        "Smart Farm API: Disconnected",\n        icon="⚠️",\n    )': 'st.error(ui_text("api_disconnected"), icon="⚠️")',

    'st.header(\n        "Field Scan"\n    )': 'st.header(ui_text("field_scan"))',

    'st.subheader(\n        "Language / भाषा"\n    )': 'st.subheader("भाषा / Language")',

    '"Select language"': 'ui_text("select_language")',

    'st.selectbox(\n        "Crop",': 'st.selectbox(\n        ui_text("crop"),',

    'st.subheader(\n        "Sensor Source"\n    )': 'st.subheader(ui_text("sensor_source"))',

    'st.radio(\n        "Mode",': 'st.radio(\n        ui_text("mode"),',

    'st.number_input(\n            "Soil Moisture (%)",': 'st.number_input(\n            ui_text("soil_moisture"),',

    'st.number_input(\n            "Air Temperature (°C)",': 'st.number_input(\n            ui_text("air_temperature"),',

    'st.number_input(\n            "Relative Humidity (%)",': 'st.number_input(\n            ui_text("relative_humidity"),',

    'st.number_input(\n            "Soil Temperature (°C)",': 'st.number_input(\n            ui_text("soil_temperature"),',

    'st.number_input(\n            "Soil pH",': 'st.number_input(\n            ui_text("soil_ph"),',

    'st.number_input(\n            "Soil EC (mS/cm)",': 'st.number_input(\n            ui_text("soil_ec"),',

    'st.selectbox(\n            "Scenario",': 'st.selectbox(\n            ui_text("scenario"),',

    'st.slider(\n        "Pest Confidence Threshold",': 'st.slider(\n        ui_text("pest_threshold"),',

    'st.subheader(\n    "📷 Plant Image"\n)': 'st.subheader(ui_text("plant_image"))',

    '"Upload a plant image"': 'ui_text("upload_image")',

    '"🔍 Scan Plant"': 'ui_text("scan_plant")',

    'st.subheader(\n        "🤖 AI Findings"\n    )': 'st.subheader(ui_text("ai_findings"))',

    '"### 🦠 Disease"': 'ui_text("disease")',

    '"### 🧪 Nutrient"': 'ui_text("nutrient")',

    '"### 🐛 Pests"': 'ui_text("pests")',

    '"Top-1 Confidence"': 'ui_text("top1_confidence")',

    '"CONFIDENT"': 'ui_text("confident")',

    '"UNCERTAIN"': 'ui_text("uncertain")',

    '"UNKNOWN"': 'ui_text("unknown")',

    '"Top-2 disease predictions"': 'ui_text("top2_disease")',

    '"Top-2 nutrient predictions"': 'ui_text("top2_nutrient")',

    '"Not available for this crop."': 'ui_text("not_available")',

    '"Disease analysis unavailable."': 'ui_text("disease_unavailable")',

    '"Detections"': 'ui_text("pest_detections")',

    '"No pests above threshold."': 'ui_text("no_pests")',

    '"#### Summary"': 'f"#### {ui_text(\'summary\')}"',

    '"Detection details"': 'ui_text("detection_details")',

    '"Detected pest"': 'ui_text("detected_pest")',

    '"Pest detection result"': 'ui_text("pest_detection_result")',

    '"Confidence"': 'ui_text("confidence")',

    '"💧 Irrigation Advisory"': 'ui_text("irrigation")',

    '"Irrigation Score"': 'ui_text("irrigation_score")',

    '"⚠️ Risk Summary"': 'ui_text("risk_summary")',

    '"Operational Priority"': 'ui_text("operational_priority")',

    '"### Diagnostic Attention"': 'ui_text("diagnostic_attention")',

    '"🌦 Environmental Risk Details"': 'ui_text("environment_details")',

    '"Water Stress"': 'ui_text("water_stress")',

    '"Heat Stress"': 'ui_text("heat_stress")',

    '"Waterlogging"': 'ui_text("waterlogging")',

    '"Fungal Environment"': 'ui_text("fungal_environment")',

    '"🌡 Sensor Readings"': 'ui_text("sensor_readings")',

    '"⚠️ Warnings"': 'ui_text("warnings")',

    '"💡 Recommendation"': 'ui_text("recommendation_heading")',

    '"View Raw JSON"': 'ui_text("raw_json")',

    '"⬇ Download JSON Result"': 'ui_text("download_json")',

    '"📈 Field History"': 'ui_text("field_history")',

    '"Scans"': 'ui_text("scans")',

    '"Avg Moisture"': 'ui_text("avg_moisture")',

    '"Avg Temperature"': 'ui_text("avg_temperature")',

    '"Irrigation Events"': 'ui_text("irrigation_events")',

    '"📈 Field History Trends"': 'ui_text("field_history_trends")',

    '"### Sensor Trends"': 'ui_text("sensor_trends")',

    '"### Recent Field Events"': 'ui_text("recent_events")',

    '"View complete history"': 'ui_text("view_history")',

    'x_label="Time"': 'x_label=ui_text("time")',

    'y_label="Risk Score"': 'y_label=ui_text("risk_score")',

    'y_label="Score"': 'y_label=ui_text("score")',
}

for old, new in ui_replacements.items():
    body = body.replace(old, new)

text = text[:header_pos] + body

# ---------------------------------------------------------
# Add language-safe display names for radio options.
# Internal returned values remain English.
# ---------------------------------------------------------

radio_marker = '''sensor_mode_ui = st.radio(
        ui_text("mode"),
        [
            "Manual",
            "Simulator",
            "Live ESP32",
        ],
        horizontal=False,
    )'''

radio_replacement = '''sensor_mode_ui = st.radio(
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
    )'''

text = text.replace(
    radio_marker,
    radio_replacement,
)

# ---------------------------------------------------------
# Compile-safe save
# ---------------------------------------------------------

path.write_text(
    text,
    encoding="utf-8",
)

print(
    "Full UI language wiring applied safely."
)
