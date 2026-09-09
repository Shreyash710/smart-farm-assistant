from __future__ import annotations

import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "splits"
)

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def make_split(
    files: list[Path],
) -> tuple[list[Path], list[Path], list[Path]]:
    """Split files into train/validation/test."""

    rng = random.Random(SEED)

    shuffled = files.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    train_files = shuffled[:train_end]
    val_files = shuffled[train_end:val_end]
    test_files = shuffled[val_end:]

    return (
        train_files,
        val_files,
        test_files,
    )


def main() -> None:

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_DIR}"
        )

    if OUTPUT_DIR.exists():
        print(
            f"Removing existing splits: "
            f"{OUTPUT_DIR}"
        )
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = 0

    for class_dir in sorted(
        SOURCE_DIR.iterdir()
    ):

        if not class_dir.is_dir():
            continue

        files = [
            path
            for path in class_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]

        train_files, val_files, test_files = (
            make_split(files)
        )

        split_groups = {
            "train": train_files,
            "val": val_files,
            "test": test_files,
        }

        print(
            f"\n{class_dir.name}"
        )

        for split_name, group in split_groups.items():

            destination = (
                OUTPUT_DIR
                / split_name
                / class_dir.name
            )

            destination.mkdir(
                parents=True,
                exist_ok=True,
            )

            for source in group:

                shutil.copy2(
                    source,
                    destination / source.name,
                )

            print(
                f"  {split_name}: "
                f"{len(group)}"
            )

        total += len(files)

    print()
    print(
        f"Total images: {total}"
    )

    print(
        f"Splits saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()