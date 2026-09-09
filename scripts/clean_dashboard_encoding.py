from pathlib import Path

p = Path("src/api/dashboard.py")

text = p.read_text(encoding="utf-8")

replacements = {
    "ðŸŒ± Smart Farm Assistant":
        "🌱 Smart Farm Assistant",

    'icon="âœ…"':
        'icon="✅"',

    'icon="âš ï¸"':
        'icon="⚠️"',

    "Air Temperature (Â°C)":
        "Air Temperature (°C)",

    'f"ðŸ“Š {crop_display_name(crop)} Field Scan"':
        'f"📊 {crop_display_name(crop)} Field Scan"',

    '"ðŸ“¸ Scan Image"':
        '"📸 Scan Image"',

    '"Pest detection image â€” "':
        '"Pest detection image — "',

    '"ðŸ¤– AI Findings"':
        '"🤖 AI Findings"',

    '"### ðŸ¦  Disease"':
        '"### 🦠 Disease"',

    '"### ðŸ Pests"':
        '"### 🐛 Pests"',
}

for old, new in replacements.items():
    text = text.replace(old, new)

p.write_text(
    text,
    encoding="utf-8",
)

print("Dashboard UI strings cleaned.")
