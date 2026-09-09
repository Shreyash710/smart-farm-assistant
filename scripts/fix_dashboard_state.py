from pathlib import Path

path = Path("src/api/dashboard.py")

text = path.read_text(
    encoding="utf-8"
)

marker = "    # Restore the previous scan after Streamlit reruns"

if marker not in text:
    raise SystemExit(
        "Could not find the scan-result section."
    )

before, after = text.split(
    marker,
    1,
)

# The scan-result UI is currently incorrectly
# nested inside `if scan_clicked:`.
#
# Remove one indentation level from the entire
# result/UI section, then place it under a
# session-state condition.

lines = after.splitlines(
    keepends=True
)

dedented = []

for line in lines:

    if line.startswith("    "):
        dedented.append(
            line[4:]
        )
    elif line.strip():
        dedented.append(line)
    else:
        dedented.append(line)

result_block = (
    "    # Restore the previous scan after Streamlit reruns\n"
    "    result = st.session_state.scan_result\n"
    "    uploaded_image = st.session_state.scan_image\n\n"
    + "".join(dedented)
)

# Indent the entire result block so it belongs
# to the new session-state condition.
result_block = (
    "if st.session_state.scan_result is not None:\n\n"
    + "".join(
        (
            "    " + line
            if line.strip()
            else line
        )
        for line in result_block.splitlines(
            keepends=True
        )
    )
)

new_text = before + "\n" + result_block

path.write_text(
    new_text,
    encoding="utf-8"
)

print(
    "Dashboard state structure fixed successfully."
)
