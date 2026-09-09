from pathlib import Path
from collections import Counter

LABEL_DIR = Path(
    "data/pests/ip102_yolo_v2/labels/test"
)

counts = Counter()
examples = {}

for path in LABEL_DIR.glob("*.txt"):

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if len(parts) < 5:
            continue

        class_id = parts[0]

        counts[class_id] += 1

        if class_id not in examples:
            examples[class_id] = path.name

print()
print("V2 TEST CLASS IDS")
print("=" * 50)

for class_id in sorted(
    counts,
    key=lambda x: int(float(x))
):
    print(
        f"class {class_id:>2} | "
        f"objects={counts[class_id]:>5} | "
        f"example={examples[class_id]}"
    )
