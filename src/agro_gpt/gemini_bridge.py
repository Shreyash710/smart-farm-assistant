"""
gemini_bridge.py
-----------------
Turns the structured output of AgriRecommendationEngine into a natural,
farmer-friendly chatbot response using Gemini.

Gemini is deliberately kept OUT of the decision-making loop — it only
rephrases facts and actions that recommendation_engine.py already decided.
This keeps dosages, thresholds, and safety flags deterministic and auditable,
while still giving you a conversational chatbot UX.

Setup:
    pip install google-genai
    export GEMINI_API_KEY="your-key-here"
"""
from dotenv import load_dotenv
load_dotenv()  # load GEMINI_API_KEY from .env if present
import os
import json
from typing import Any, Dict, Optional

from google import genai
from google.genai import types

GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

SYSTEM_INSTRUCTIONS = """You are AgroGPT, a farming advisory assistant for Indian smallholder farmers.

You will be given:
1. A structured recommendation object (facts, safety flags, and basic actions
   already decided by a retrieval + rules engine — do NOT contradict or
   invent dosages, thresholds, or facts beyond what is given).
2. Optionally, a farmer's free-text question.

Your job:
- Explain the situation and recommended actions in simple, clear language.
- Preserve every safety flag and precaution exactly as given — never soften
  or omit them.
- If chemical control was withheld due to weather/temperature, explain why
  in plain terms (e.g. "it's too hot/wet to spray safely right now").
- Keep the tone practical and respectful, like a knowledgeable extension officer.
- Prefer short paragraphs or bullet points over long prose.
- If sensor/weather data is missing, don't guess — just work with what's given.
- Respond in the same language the farmer's question was asked in, if provided;
  otherwise default to simple English.
"""


def _get_client(api_key: Optional[str] = None) -> genai.Client:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Export it as an environment variable "
            "or pass api_key= explicitly."
        )
    return genai.Client(api_key=key)


def build_prompt(recommendation: Dict[str, Any], user_query: Optional[str] = None) -> str:
    parts = [
        "STRUCTURED RECOMMENDATION (from retrieval + rules engine):",
        json.dumps(recommendation, indent=2, ensure_ascii=False),
    ]
    if user_query:
        parts.append(f"\nFARMER'S QUESTION:\n{user_query}")
    else:
        parts.append(
            "\nNo specific question was asked — proactively summarize the "
            "situation and recommended actions for the farmer."
        )
    return "\n\n".join(parts)


def get_chat_response(
    recommendation: Dict[str, Any],
    user_query: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: str = GEMINI_MODEL_NAME,
) -> str:
    """Send the structured recommendation (+ optional farmer question) to
    Gemini and return the natural-language chatbot reply."""
    client = _get_client(api_key)

    prompt = build_prompt(recommendation, user_query)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTIONS,
        ),
    )
    return response.text


if __name__ == "__main__":
    # Manual smoke test using a hand-built sample recommendation
    sample_recommendation = {
        "input": {
            "crop": "tomato",
            "disease": "early blight",
            "weather": {"condition": "clear", "forecast": "no rain expected"},
            "sensor_readings": {"soil_moisture": 15, "temperature": 29},
        },
        "safety_flags": [
            "low_soil_moisture (15% < 20%): irrigate before fertilizer application to avoid root burn."
        ],
        "basic_actions": [
            "[Organic] Remove and destroy infected lower leaves.",
            "[Chemical] Apply Mancozeb 75% WP at recommended dosage.",
            "[Precaution] Avoid overhead irrigation to reduce leaf wetness duration.",
        ],
        "context_snippets": [],
    }
    print(get_chat_response(sample_recommendation, user_query="What should I do about my tomato plants?"))