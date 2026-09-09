from pathlib import Path

path = Path("src/api/dashboard.py")

lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

# Locate exact boundaries in the restored dashboard.
start = None
end = None

for i, line in enumerate(lines):
    if "    # EXTRACT RESPONSE" in line and start is None:
        start = i

    if start is not None and line.startswith("# FIELD HISTORY"):
        end = i
        break

if start is None:
    raise SystemExit("Could not find EXTRACT RESPONSE marker.")

if end is None:
    raise SystemExit("Could not find FIELD HISTORY marker.")

# Everything from EXTRACT RESPONSE through the end of the
# scan-results UI belongs under the persisted scan-result state.
block = lines[start:end]

# Remove the indentation level that currently places the block
# inside `if scan_clicked:`.
dedented = []

for line in block:
    if line.startswith("    "):
        dedented.append(line[4:])
    else:
        dedented.append(line)

# Wrap ONLY this block in the session-state condition.
wrapped = [
    "if st.session_state.scan_result is not None:\n",
    "\n",
]

for line in dedented:
    if line.strip():
        wrapped.append("    " + line)
    else:
        wrapped.append(line)

# Replace only the scan-result section.
new_lines = lines[:start] + wrapped + lines[end:]

path.write_text(
    "".join(new_lines),
    encoding="utf-8",
)

print(
    "Targeted scan-results state fix applied."
)
print(
    f"Modified lines originally {start + 1} through {end}"
)
print(
    "FIELD HISTORY and everything after it were left untouched."
)
