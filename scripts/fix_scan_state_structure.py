from pathlib import Path

path = Path("src/api/dashboard.py")
text = path.read_text(encoding="utf-8")

marker = "    # Restore the previous scan after Streamlit reruns"

if marker not in text:
    raise SystemExit("Could not find the scan-result marker.")

before, after = text.split(marker, 1)

# Remove exactly one indentation level from everything
# beginning at the scan-result section.
lines = after.splitlines(keepends=True)

dedented = []

for line in lines:
    if line.startswith("    "):
        dedented.append(line[4:])
    else:
        dedented.append(line)

new_text = (
    before
    + "if st.session_state.scan_result is not None:\n\n"
    + "".join(
        ("    " + line if line.strip() else line)
        for line in "".join(dedented).splitlines(keepends=True)
    )
)

path.write_text(new_text, encoding="utf-8")

print("Dashboard results section moved outside scan_clicked.")
