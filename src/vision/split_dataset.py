from __future__ import annotations

import csv
import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_ROOT / "data" / "tomato" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tomato" / "splits"

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_files(files: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    rng = random.Random(SEED)
    files = files.copy()
    rng.shuffle(files)

    n = len(files)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    train = files[:train_end]
    val = files[train_end:val_end]
    test = files[val_end:]

    return train, val, test


def copy_files(files: list[Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    for source in files:
        target = destination / source.name
        shutil.copy2(source, target)


def main() -> None:
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_DIR}")

    if OUTPUT_DIR.exists():
        print(f"Removing existing split directory: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True)

    rows = []

    total = 0

    for class_dir in sorted(SOURCE_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        files = sorted(
            [
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )

        train, val, test = split_files(files)

        split_sets = {
            "train": train,
            "val": val,
            "test": test,
        }

        for split_name, split_files_list in split_sets.items():
            destination = OUTPUT_DIR / split_name / class_dir.name
            copy_files(split_files_list, destination)

            for file in split_files_list:
                rows.append(
                    [
                        file.name,
                        class_dir.name,
                        split_name,
                    ]
                )

        total += len(files)

        print(
            f"{class_dir.name}: "
            f"{len(train)} train / "
            f"{len(val)} val / "
            f"{len(test)} test"
        )

    report_path = PROJECT_ROOT / "docs" / "TOMATO_SPLIT_REPORT.csv"

    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class", "split"])
        writer.writerows(rows)

    print()
    print(f"Total images split: {total:,}")
    print(f"Split dataset: {OUTPUT_DIR}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()