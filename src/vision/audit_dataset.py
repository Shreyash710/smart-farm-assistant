from __future__ import annotations

from pathlib import Path
from collections import Counter
from PIL import Image, UnidentifiedImageError
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "tomato" / "processed"
REPORT_DIR = PROJECT_ROOT / "docs"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    class_counts = Counter()
    corrupt_files = []
    width_counts = Counter()
    height_counts = Counter()

    total = 0

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            total += 1
            class_counts[class_dir.name] += 1

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    width, height = img.size
                    width_counts[width] += 1
                    height_counts[height] += 1

            except (UnidentifiedImageError, OSError, ValueError):
                corrupt_files.append(str(image_path))

    report_path = REPORT_DIR / "TOMATO_DATASET_AUDIT.txt"

    with report_path.open("w", encoding="utf-8") as f:
        f.write("SIH26180 TOMATO DATASET AUDIT\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Total images: {total:,}\n\n")

        f.write("CLASS DISTRIBUTION\n")
        f.write("-" * 50 + "\n")

        for class_name, count in sorted(class_counts.items()):
            percentage = (count / total) * 100
            f.write(f"{class_name}: {count:,} ({percentage:.2f}%)\n")

        f.write("\nIMAGE DIMENSIONS\n")
        f.write("-" * 50 + "\n")

        f.write("Most common widths:\n")
        for width, count in width_counts.most_common(10):
            f.write(f"{width}: {count:,}\n")

        f.write("\nMost common heights:\n")
        for height, count in height_counts.most_common(10):
            f.write(f"{height}: {count:,}\n")

        f.write("\nCORRUPT / UNREADABLE FILES\n")
        f.write("-" * 50 + "\n")
        f.write(f"Count: {len(corrupt_files)}\n")

        for path in corrupt_files:
            f.write(path + "\n")

    csv_path = REPORT_DIR / "TOMATO_CLASS_COUNTS.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count", "percentage"])

        for class_name, count in sorted(class_counts.items()):
            writer.writerow(
                [
                    class_name,
                    count,
                    round((count / total) * 100, 2),
                ]
            )

    print(f"Total images: {total:,}")
    print("\nClass distribution:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count:,}")

    print(f"\nCorrupt images: {len(corrupt_files)}")
    print(f"\nAudit saved to: {report_path}")
    print(f"Class CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()