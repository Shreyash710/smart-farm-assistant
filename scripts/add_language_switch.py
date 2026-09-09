from pathlib import Path

path = Path("src/api/dashboard.py")
text = path.read_text(encoding="utf-8")

# ---------------------------------------------------------
# 1. Add persistent language state after session-state block
# ---------------------------------------------------------

marker = 'if "agro_gpt_response" not in st.session_state:'

if marker not in text:
    raise SystemExit("Could not find session-state section.")

if 'if "language" not in st.session_state:' not in text:
    insertion = '''
if "language" not in st.session_state:
    st.session_state.language = "English"

'''
    text = text.replace(
        marker,
        insertion + marker,
        1,
    )

# ---------------------------------------------------------
# 2. Add language selector to sidebar
# ---------------------------------------------------------

sidebar_marker = '''    st.header(
        "Field Scan"
    )
'''

if sidebar_marker not in text:
    raise SystemExit("Could not find sidebar Field Scan header.")

language_block = '''
    st.subheader(
        "Language / भाषा"
    )

    selected_language = st.radio(
        "Select language",
        [
            "English",
            "हिंदी",
        ],
        horizontal=True,
        key="language_selector",
    )

    st.session_state.language = selected_language

'''

if 'key="language_selector"' not in text:
    text = text.replace(
        sidebar_marker,
        sidebar_marker + language_block,
        1,
    )

# ---------------------------------------------------------
# 3. Add helper for dashboard UI text
# ---------------------------------------------------------

helper_marker = '# =========================================================\n# HEADER\n# ========================================================='

if helper_marker not in text:
    raise SystemExit("Could not find HEADER marker.")

language_helper = '''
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


def ui_text(key: str) -> str:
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

if "def ui_text(key: str)" not in text:
    text = text.replace(
        helper_marker,
        language_helper + helper_marker,
        1,
    )

# ---------------------------------------------------------
# 4. Use translated text for the main AgroGPT controls
# ---------------------------------------------------------

text = text.replace(
    '"AgroGPT Advisory"',
    'ui_text("agrogpt")',
)

text = text.replace(
    '"Ask AgroGPT"',
    'ui_text("ask_agrogpt")',
)

text = text.replace(
    '"What should I do about this crop?"',
    'ui_text("default_question")',
)

text = text.replace(
    '"AgroGPT Response"',
    'ui_text("response")',
)

text = text.replace(
    '"View structured AgroGPT recommendation"',
    'ui_text("structured")',
)

path.write_text(
    text,
    encoding="utf-8",
)

print("Dashboard language switch added.")
