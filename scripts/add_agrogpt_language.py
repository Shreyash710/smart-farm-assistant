from pathlib import Path

path = Path("src/agro_gpt/advisory_router.py")
text = path.read_text(encoding="utf-8")

# Add language field to AdvisoryRequest
old = '''    query: Optional[str] = Field(
        None,
        description="Optional farmer question",
    )
'''

new = '''    query: Optional[str] = Field(
        None,
        description="Optional farmer question",
    )

    language: str = Field(
        "English",
        description="Response language: English or हिंदी",
    )
'''

if old in text and "language: str = Field(" not in text:
    text = text.replace(
        old,
        new,
        1,
    )

# Modify payload so language does not enter the recommendation engine
old_payload = '''    payload = req.model_dump(
        exclude={"query"},
    )
'''

new_payload = '''    payload = req.model_dump(
        exclude={"query", "language"},
    )
'''

if old_payload not in text:
    raise SystemExit(
        "Could not find recommendation payload block."
    )

text = text.replace(
    old_payload,
    new_payload,
    1,
)

# Replace Gemini call
old_gemini = '''        chatbot_reply = get_chat_response(
            recommendation,
            user_query=req.query,
        )
'''

new_gemini = '''        language_instruction = (
            "Respond entirely in Hindi (Devanagari script). "
            "Keep technical disease and pest names in English "
            "when that is clearer."
            if req.language == "हिंदी"
            else
            "Respond entirely in English."
        )

        user_query = req.query or ""

        user_query = (
            user_query
            + "\\n\\nLanguage instruction: "
            + language_instruction
        )

        chatbot_reply = get_chat_response(
            recommendation,
            user_query=user_query,
        )
'''

if old_gemini not in text:
    raise SystemExit(
        "Could not find Gemini call block."
    )

text = text.replace(
    old_gemini,
    new_gemini,
    1,
)

path.write_text(
    text,
    encoding="utf-8",
)

print("AgroGPT language support added.")
