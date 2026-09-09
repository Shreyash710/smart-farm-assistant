from pathlib import Path

path = Path("src/api/dashboard.py")
text = path.read_text(encoding="utf-8")

# ---------------------------------------------------------
# Expand the existing translation dictionary
# ---------------------------------------------------------

anchor = '    "English": {\n'

if anchor not in text:
    raise SystemExit("UI_TEXT dictionary not found.")

english_additions = {
    "select_language": "Select language",
    "crop": "Crop",
    "mode": "Mode",
    "manual": "Manual",
    "simulator": "Simulator",
    "live_esp32": "Live ESP32",
    "soil_moisture": "Soil Moisture (%)",
    "air_temperature": "Air Temperature (°C)",
    "relative_humidity": "Relative Humidity (%)",
    "soil_temperature": "Soil Temperature (°C)",
    "soil_ph": "Soil pH",
    "soil_ec": "Soil EC (mS/cm)",
    "scenario": "Scenario",
    "normal": "Normal",
    "dry": "Dry",
    "wet": "Wet",
    "heat": "Heat",
    "moisture": "Moisture",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "pest_threshold": "Pest Confidence Threshold",
    "scan_image": "Scan Image",
    "uploaded_image": "Uploaded image",
    "upload_help": "Upload a clear, well-lit image of the plant or affected leaf.",
    "image_size": "Image size",
    "running_analysis": "Running crop-specific AI analysis...",
    "please_upload": "Please upload a plant image first.",
    "image_unreadable": "The uploaded image could not be read.",
    "api_not_running": "The Smart Farm API is not running.",
    "connection_error": "Could not connect to the Smart Farm API.",
    "scan_timeout": "The scan timed out.",
    "disease_confidence": "Top-1 Confidence",
    "nutrient_confidence": "Top-1 Confidence",
    "pest_detections": "Detections",
    "no_pests": "No pests above threshold.",
    "summary": "Summary",
    "detection_details": "Detection details",
    "confidence": "Confidence",
    "detected_pest": "Detected pest",
    "pest_detection_result": "Pest detection result",
    "environmental": "Environmental Risk",
    "irrigation_status": "Status",
    "irrigation_score": "Irrigation Score",
    "risk_summary": "Risk Summary",
    "operational_priority": "Operational Priority",
    "diagnostic_attention": "Diagnostic Attention",
    "environment_details": "Environmental Risk Details",
    "water_stress": "Water Stress",
    "heat_stress": "Heat Stress",
    "waterlogging": "Waterlogging",
    "fungal_environment": "Fungal Environment",
    "sensor_readings": "Sensor Readings",
    "recommendation": "Recommendation",
    "warnings": "Warnings",
    "view_raw_json": "View Raw JSON",
    "download_json": "Download JSON Result",
    "sensor_trends": "Sensor Trends",
    "total_scans": "Total Scans",
    "avg_moisture": "Avg Moisture",
    "avg_temperature": "Avg Temperature",
    "irrigation_events": "Irrigation Events",
    "overall_risk": "Overall Risk",
    "risk_score": "Risk Score",
    "time": "Time",
    "recent_events": "Recent Field Events",
    "view_history": "View complete history",
    "moisture_axis": "Moisture (%)",
    "temperature_axis": "Temperature (°C)",
    "score_axis": "Score",
    "status": "Status",
    "unknown": "UNKNOWN",
    "confident": "CONFIDENT",
    "uncertain": "UNCERTAIN",
    "not_available": "Not available for this crop.",
    "disease_unavailable": "Disease analysis unavailable.",
    "irrigation_unavailable": "No irrigation advisory available.",
    "live_sensor_unavailable": "No live ESP32 sensor reading is available.",
    "stale_sensor": "Live ESP32 reading is stale.",
    "live_connected": "Live ESP32 connected.",
    "send_sensor": "Send a reading to /sensors before using Live ESP32 mode.",
    "top2_disease": "Top-2 disease predictions",
    "top2_nutrient": "Top-2 nutrient predictions",
    "classifier_note": "This model identifies the most likely pest in the image. It does not provide individual pest counts or bounding boxes.",
}

hindi_additions = {
    "select_language": "भाषा चुनें",
    "crop": "फसल",
    "mode": "मोड",
    "manual": "मैनुअल",
    "simulator": "सिम्युलेटर",
    "live_esp32": "लाइव ESP32",
    "soil_moisture": "मिट्टी की नमी (%)",
    "air_temperature": "वायु तापमान (°C)",
    "relative_humidity": "सापेक्ष आर्द्रता (%)",
    "soil_temperature": "मिट्टी का तापमान (°C)",
    "soil_ph": "मिट्टी का pH",
    "soil_ec": "मिट्टी का EC (mS/cm)",
    "scenario": "परिदृश्य",
    "normal": "सामान्य",
    "dry": "सूखा",
    "wet": "गीला",
    "heat": "गर्मी",
    "moisture": "नमी",
    "temperature": "तापमान",
    "humidity": "आर्द्रता",
    "pest_threshold": "कीट विश्वास सीमा",
    "scan_image": "स्कैन की तस्वीर",
    "uploaded_image": "अपलोड की गई तस्वीर",
    "upload_help": "पौधे या प्रभावित पत्ती की स्पष्ट और अच्छी रोशनी वाली तस्वीर अपलोड करें।",
    "image_size": "तस्वीर का आकार",
    "running_analysis": "फसल-विशिष्ट AI विश्लेषण चल रहा है...",
    "please_upload": "कृपया पहले पौधे की तस्वीर अपलोड करें।",
    "image_unreadable": "अपलोड की गई तस्वीर पढ़ी नहीं जा सकी।",
    "api_not_running": "Smart Farm API चालू नहीं है।",
    "connection_error": "Smart Farm API से कनेक्ट नहीं हो सका।",
    "scan_timeout": "स्कैन का समय समाप्त हो गया।",
    "disease_confidence": "शीर्ष-1 विश्वास स्तर",
    "nutrient_confidence": "शीर्ष-1 विश्वास स्तर",
    "pest_detections": "पहचाने गए कीट",
    "no_pests": "निर्धारित सीमा से ऊपर कोई कीट नहीं मिला।",
    "summary": "सारांश",
    "detection_details": "पहचान विवरण",
    "confidence": "विश्वास स्तर",
    "detected_pest": "पहचाना गया कीट",
    "pest_detection_result": "कीट पहचान परिणाम",
    "environmental": "पर्यावरणीय जोखिम",
    "irrigation_status": "स्थिति",
    "irrigation_score": "सिंचाई स्कोर",
    "risk_summary": "जोखिम सारांश",
    "operational_priority": "संचालन प्राथमिकता",
    "diagnostic_attention": "निदान ध्यान",
    "environment_details": "पर्यावरणीय जोखिम विवरण",
    "water_stress": "जल तनाव",
    "heat_stress": "गर्मी तनाव",
    "waterlogging": "जलभराव",
    "fungal_environment": "फंगल वातावरण",
    "sensor_readings": "सेंसर रीडिंग",
    "recommendation": "सिफारिश",
    "warnings": "चेतावनियाँ",
    "view_raw_json": "कच्चा JSON देखें",
    "download_json": "JSON परिणाम डाउनलोड करें",
    "sensor_trends": "सेंसर रुझान",
    "total_scans": "कुल स्कैन",
    "avg_moisture": "औसत नमी",
    "avg_temperature": "औसत तापमान",
    "irrigation_events": "सिंचाई घटनाएँ",
    "overall_risk": "कुल जोखिम",
    "risk_score": "जोखिम स्कोर",
    "time": "समय",
    "recent_events": "हाल की फील्ड घटनाएँ",
    "view_history": "पूरा इतिहास देखें",
    "moisture_axis": "नमी (%)",
    "temperature_axis": "तापमान (°C)",
    "score_axis": "स्कोर",
    "status": "स्थिति",
    "unknown": "अज्ञात",
    "confident": "विश्वसनीय",
    "uncertain": "अनिश्चित",
    "not_available": "इस फसल के लिए उपलब्ध नहीं है।",
    "disease_unavailable": "रोग विश्लेषण उपलब्ध नहीं है।",
    "irrigation_unavailable": "सिंचाई सलाह उपलब्ध नहीं है।",
    "live_sensor_unavailable": "ESP32 से लाइव सेंसर रीडिंग उपलब्ध नहीं है।",
    "stale_sensor": "लाइव ESP32 रीडिंग पुरानी हो चुकी है।",
    "live_connected": "लाइव ESP32 कनेक्टेड है।",
    "send_sensor": "Live ESP32 मोड का उपयोग करने से पहले /sensors पर रीडिंग भेजें।",
    "top2_disease": "शीर्ष-2 रोग अनुमान",
    "top2_nutrient": "शीर्ष-2 पोषक तत्व अनुमान",
    "classifier_note": "यह मॉडल तस्वीर में सबसे संभावित कीट की पहचान करता है। यह व्यक्तिगत कीटों की संख्या या बाउंडिंग बॉक्स प्रदान नहीं करता।",
}

# Add keys to the existing dictionaries.
# We insert immediately before the closing entry of each language block.
def add_to_language_block(source, language_name, additions):
    start_token = f'    "{language_name}": {{'
    start = source.find(start_token)

    if start < 0:
        raise SystemExit(f"Language block not found: {language_name}")

    next_block = source.find('\n    },\n    "', start + len(start_token))
    if next_block < 0:
        raise SystemExit(f"End of language block not found: {language_name}")

    insert_at = next_block + len("\n    }")

    body = "".join(
        f'\n        "{k}": "{v}",'
        for k, v in additions.items()
    )

    return source[:insert_at] + body + source[insert_at:]

if '"select_language":' not in text:
    text = add_to_language_block(
        text,
        "English",
        english_additions,
    )

    text = add_to_language_block(
        text,
        "हिंदी",
        hindi_additions,
    )

# ---------------------------------------------------------
# Helper function
# ---------------------------------------------------------

if 'def ui_text(key: str) -> str:' not in text:
    raise SystemExit("ui_text() helper not found.")

# ---------------------------------------------------------
# Targeted UI substitutions
# ---------------------------------------------------------

replacements = {
    '"Select language"': 'ui_text("select_language")',
    '"Crop"': 'ui_text("crop")',
    '"Sensor Source"': 'ui_text("sensor_source")',
    '"Mode"': 'ui_text("mode")',
    '"Manual"': 'ui_text("manual")',
    '"Simulator"': 'ui_text("simulator")',
    '"Live ESP32"': 'ui_text("live_esp32")',
    '"Soil Moisture (%)"': 'ui_text("soil_moisture")',
    '"Air Temperature (°C)"': 'ui_text("air_temperature")',
    '"Relative Humidity (%)"': 'ui_text("relative_humidity")',
    '"Soil Temperature (°C)"': 'ui_text("soil_temperature")',
    '"Soil pH"': 'ui_text("soil_ph")',
    '"Soil EC (mS/cm)"': 'ui_text("soil_ec")',
    '"Scenario"': 'ui_text("scenario")',
    '"Pest Confidence Threshold"': 'ui_text("pest_threshold")',
    '"📸 Scan Image"': 'f"📸 {ui_text(\'scan_image\')}"',
    '"Upload a plant image"': 'ui_text("upload_image")',
    '"Scan Plant"': 'ui_text("scan_plant")',
    '"Running crop-specific AI analysis..."': 'ui_text("running_analysis")',
    '"Please upload a plant image first."': 'ui_text("please_upload")',
    '"The uploaded image could not be read."': 'ui_text("image_unreadable")',
    '"The Smart Farm API is not running."': 'ui_text("api_not_running")',
    '"Could not connect to the Smart Farm API."': 'ui_text("connection_error")',
    '"The scan timed out."': 'ui_text("scan_timeout")',
    '"Top-1 Confidence"': 'ui_text("disease_confidence")',
    '"Detections"': 'ui_text("pest_detections")',
    '"No pests above threshold."': 'ui_text("no_pests")',
    '"#### Summary"': 'f"#### {ui_text(\'summary\')}"',
    '"Detection details"': 'ui_text("detection_details")',
    '"Confidence"': 'ui_text("confidence")',
    '"Detected pest"': 'ui_text("detected_pest")',
    '"Pest detection result"': 'ui_text("pest_detection_result")',
    '"💧 Irrigation Advisory"': 'f"💧 {ui_text(\'irrigation\')}"',
    '"Status"': 'ui_text("status")',
    '"Irrigation Score"': 'ui_text("irrigation_score")',
    '"⚠️ Risk Summary"': 'f"⚠️ {ui_text(\'risk_summary\')}"',
    '"Operational Priority"': 'ui_text("operational_priority")',
    '"### Diagnostic Attention"': f'"### {hindi_additions["diagnostic_attention"]}"',
    '"🌦 Environmental Risk Details"': 'f"🌦 {ui_text(\'environment_details\')}"',
    '"Water Stress"': 'ui_text("water_stress")',
    '"Heat Stress"': 'ui_text("heat_stress")',
    '"Waterlogging"': 'ui_text("waterlogging")',
    '"Fungal Environment"': 'ui_text("fungal_environment")',
    '"🌡 Sensor Readings"': 'f"🌡 {ui_text(\'sensor_readings\')}"',
    '"Soil Moisture"': 'ui_text("soil_moisture")',
    '"Air Temperature"': 'ui_text("air_temperature").replace(" (%)", "")',
    '"Humidity"': 'ui_text("humidity")',
    '"Soil Temperature"': 'ui_text("soil_temperature").replace(" (%)", "")',
    '"Soil EC"': 'ui_text("soil_ec").split(" (")[0]',
    '"⚠️ Warnings"': f'"⚠️ {hindi_additions["warnings"]}"',
    '"💡 Recommendation"': f'"💡 {hindi_additions["recommendation"]}"',
    '"View Raw JSON"': 'ui_text("view_raw_json")',
    '"⬇ Download JSON Result"': 'ui_text("download_json")',
    '"📈 Field History"': f'"📈 {hindi_additions["field_history"]}"',
    '"Scans"': 'ui_text("total_scans")',
    '"Avg Moisture"': 'ui_text("avg_moisture")',
    '"Avg Temperature"': 'ui_text("avg_temperature")',
    '"Irrigation Events"': 'ui_text("irrigation_events")',
    '"📈 Field History Trends"': f'"📈 {hindi_additions["field_history"]} Trends"',
    '"### Sensor Trends"': f'"### {hindi_additions["sensor_trends"]}"',
    '"#### Soil Moisture"': f'"#### {hindi_additions["soil_moisture"].replace(" (%)", "")}"',
    '"#### Air Temperature"': f'"#### {hindi_additions["air_temperature"].replace(" (°C)", "")}"',
    '"#### Overall Risk"': f'"#### {hindi_additions["overall_risk"]}"',
    '"#### Irrigation Score"': f'"#### {hindi_additions["irrigation_score"]}"',
    '"### Recent Field Events"': f'"### {hindi_additions["recent_events"]}"',
    '"View complete history"': 'ui_text("view_history")',
    'y_label="Moisture (%)"': 'y_label=ui_text("moisture_axis")',
    'y_label="Temperature (°C)"': 'y_label=ui_text("temperature_axis")',
    'y_label="Risk Score"': 'y_label=ui_text("risk_score")',
    'x_label="Time"': 'x_label=ui_text("time")',
    'y_label="Score"': 'y_label=ui_text("score_axis")',
}

for old, new in replacements.items():
    text = text.replace(old, new)

path.write_text(
    text,
    encoding="utf-8",
)

print("Full dashboard translation patch applied.")
