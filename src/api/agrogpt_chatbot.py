from __future__ import annotations

from typing import Any

import requests
import streamlit as st


# =========================================================
# CONFIGURATION
# =========================================================

ADVISORY_API_URL = "http://127.0.0.1:8001"

st.set_page_config(
    page_title="AgroGPT Chatbot",
    page_icon="🌾",
    layout="wide",
)


# =========================================================
# HELPERS
# =========================================================

def advisory_api_available() -> bool:
    """
    Checks whether the advisory API is reachable.

    If your FastAPI advisory_api.py does not have a /health
    endpoint, this simply checks whether the server responds.
    """
    try:
        response = requests.get(
            f"{ADVISORY_API_URL}/health",
            timeout=3,
        )

        return response.ok

    except requests.RequestException:
        # /health may not exist, so try reaching the docs.
        try:
            response = requests.get(
                f"{ADVISORY_API_URL}/docs",
                timeout=3,
            )

            return response.ok

        except requests.RequestException:
            return False


def ask_agrogpt(
    crop: str,
    disease: str,
    condition: str,
    forecast: str,
    soil_moisture: float,
    temperature: float,
    query: str,
) -> dict[str, Any]:
    """
    Sends the farmer's question and current field information
    to the AgroGPT FastAPI advisory endpoint.
    """

    payload = {
        "crop": crop,
        "disease": disease,
        "weather": {
            "condition": condition,
            "forecast": forecast,
        },
        "sensor_readings": {
            "soil_moisture": soil_moisture,
            "temperature": temperature,
        },
        "query": query,
    }

    response = requests.post(
        f"{ADVISORY_API_URL}/advisory",
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()


def extract_answer(result: dict[str, Any]) -> str:
    """
    Extract the human-readable Gemini response from
    the AgroGPT Advisory API.
    """

    chatbot_reply = result.get("chatbot_reply")

    if isinstance(chatbot_reply, str) and chatbot_reply.strip():
        return chatbot_reply.strip()

    return "Sorry, AgroGPT did not return a readable response."


# =========================================================
# SESSION STATE
# =========================================================

if "agrogpt_messages" not in st.session_state:
    st.session_state.agrogpt_messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 🌱 I'm AgroGPT. Ask me about crop diseases, "
                "spraying, irrigation, weather risk, or field management."
            ),
        }
    ]


# =========================================================
# HEADER
# =========================================================

st.title("🌾 AgroGPT Advisory Chatbot")

st.caption(
    "AI-powered agricultural recommendations using field conditions, "
    "weather, sensor readings, FAISS retrieval and Gemini."
)


# =========================================================
# API STATUS
# =========================================================

if advisory_api_available():
    st.success(
        "AgroGPT Advisory API connected",
        icon="✅",
    )

else:
    st.warning(
        "AgroGPT Advisory API could not be reached.",
        icon="⚠️",
    )

    st.code(
        "uvicorn advisory_api:app --reload --port 8001"
    )


# =========================================================
# FIELD CONTEXT
# =========================================================

with st.sidebar:

    st.header("🌱 Field Context")

    crop = st.selectbox(
        "Crop",
        [
            "tomato",
            "potato",
            "rice",
            "corn",
            "apple",
            "banana",
            "grape",
            "mango",
            "peach",
            "strawberry",
        ],
        index=0,
    )

    disease = st.text_input(
        "Detected Disease",
        value="early blight",
        placeholder="e.g. early blight",
    )

    st.divider()

    st.subheader("🌦 Weather")

    weather_condition = st.selectbox(
        "Current Condition",
        [
            "clear",
            "sunny",
            "cloudy",
            "rainy",
            "humid",
            "windy",
        ],
        index=3,
    )

    weather_forecast = st.text_area(
        "Forecast",
        value="rain expected in 24h",
        placeholder="e.g. rain expected in 24h",
        height=80,
    )

    st.divider()

    st.subheader("🌡 Sensor Readings")

    soil_moisture = st.number_input(
        "Soil Moisture (%)",
        min_value=0.0,
        max_value=100.0,
        value=18.0,
        step=1.0,
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=-20.0,
        max_value=60.0,
        value=34.5,
        step=0.5,
    )

    st.divider()

    if st.button(
        "🗑 Clear Chat",
        use_container_width=True,
    ):

        st.session_state.agrogpt_messages = [
            {
                "role": "assistant",
                "content": (
                    "Chat cleared. What would you like "
                    "to know about your crop?"
                ),
            }
        ]

        st.rerun()


# =========================================================
# CURRENT FIELD SUMMARY
# =========================================================

with st.expander(
    "📋 Current Field Information",
    expanded=False,
):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Crop",
            crop.title(),
        )

        st.metric(
            "Disease",
            disease.title() if disease else "Unknown",
        )

    with col2:
        st.metric(
            "Soil Moisture",
            f"{soil_moisture:.1f}%",
        )

        st.metric(
            "Temperature",
            f"{temperature:.1f} °C",
        )

    with col3:
        st.metric(
            "Weather",
            weather_condition.title(),
        )

        st.write("**Forecast:**")
        st.write(weather_forecast)


# =========================================================
# CHAT HISTORY
# =========================================================

for message in st.session_state.agrogpt_messages:

    avatar = (
        "🌾"
        if message["role"] == "assistant"
        else "👨‍🌾"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar,
    ):

        st.markdown(
            message["content"]
        )


# =========================================================
# CHAT INPUT
# =========================================================

user_query = st.chat_input(
    "Ask AgroGPT something about your crop..."
)


# =========================================================
# SEND QUESTION TO FASTAPI
# =========================================================

if user_query:

    # Store user message.
    st.session_state.agrogpt_messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    # Immediately display user message.
    with st.chat_message(
        "user",
        avatar="👨‍🌾",
    ):
        st.markdown(user_query)

    # Generate assistant response.
    with st.chat_message(
        "assistant",
        avatar="🌾",
    ):

        with st.spinner(
            "AgroGPT is analysing your field conditions..."
        ):

            try:

                result = ask_agrogpt(
                    crop=crop,
                    disease=disease,
                    condition=weather_condition,
                    forecast=weather_forecast,
                    soil_moisture=soil_moisture,
                    temperature=temperature,
                    query=user_query,
                )

                answer = extract_answer(
                    result
                )

                st.markdown(answer)

                # Optional raw response for debugging.
                with st.expander(
                    "🔧 API response",
                    expanded=False,
                ):
                    st.json(result)

            except requests.exceptions.ConnectionError:

                answer = (
                    "⚠️ I could not connect to the AgroGPT advisory "
                    "service. Make sure `advisory_api.py` is running "
                    "on port 8001."
                )

                st.error(answer)

            except requests.exceptions.Timeout:

                answer = (
                    "⚠️ The AgroGPT advisory request timed out. "
                    "The retrieval or Gemini request may be taking "
                    "too long."
                )

                st.error(answer)

            except requests.exceptions.HTTPError as exc:

                answer = (
                    f"⚠️ The advisory API returned an error: {exc}"
                )

                st.error(answer)

                try:
                    st.json(
                        exc.response.json()
                    )
                except Exception:
                    if exc.response is not None:
                        st.code(
                            exc.response.text
                        )

            except Exception as exc:

                answer = (
                    f"⚠️ Unexpected AgroGPT error: {exc}"
                )

                st.error(answer)

    # Save assistant reply in chat history.
    st.session_state.agrogpt_messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )