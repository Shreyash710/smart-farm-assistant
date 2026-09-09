from __future__ import annotations

import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "disease"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "disease_split"
)

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Exclude the class with only 16 images.
EXCLUDED_CLASSES = {
    "Rice",
}


def split_class(
    files: list[Path],
):
    rng = random.Random(SEED)
    files = files.copy()
    rng.shuffle(files)

    n = len(files)

    train_end = int(
        n * TRAIN_RATIO
    )

    val_end = train_end + int(
        n * VAL_RATIO
    )

    train = files[:train_end]
    val = files[train_end:val_end]
    test = files[val_end:]

    return train, val, test


def copy_files(
    files,
    class_name,
    split_name,
):
    destination = (
        OUTPUT_DIR
        / split_name
        / class_name
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    for source in files:

        shutil.copy2(
            source,
            destination
            / source.name,
        )


def main():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source directory not found:\n"
            f"{SOURCE_DIR}"
        )

    if OUTPUT_DIR.exists():

        print(
            f"Removing existing split:\n"
            f"{OUTPUT_DIR}"
        )

        shutil.rmtree(
            OUTPUT_DIR
        )

    total_train = 0
    total_val = 0
    total_test = 0

    class_dirs = sorted(
        p
        for p in SOURCE_DIR.iterdir()
        if p.is_dir()
    )

    print(
        "Rice disease split"
    )
    print(
        "=" * 60
    )

    for class_dir in class_dirs:

        class_name = class_dir.name

        if class_name in EXCLUDED_CLASSES:

            print(
                f"Skipping {class_name}"
                f" ({len(list(class_dir.glob('*')))} images)"
            )

            continue

        files = [
            p
            for p in class_dir.iterdir()
            if (
                p.is_file()
                and p.suffix.lower()
                in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".webp",
                }
            )
        ]

        train, val, test = split_class(
            files
        )

        copy_files(
            train,
            class_name,
            "train",
        )

        copy_files(
            val,
            class_name,
            "val",
        )

        copy_files(
            test,
            class_name,
            "test",
        )

        total_train += len(train)
        total_val += len(val)
        total_test += len(test)

        print(
            f"{class_name:20s} "
            f"train={len(train):4d} "
            f"val={len(val):3d} "
            f"test={len(test):3d} "
            f"total={len(files):4d}"
        )

    print()
    print(
        "=" * 60
    )

    print(
        f"Train: {total_train}"
    )

    print(
        f"Validation: {total_val}"
    )

    print(
        f"Test: {total_test}"
    )

    print()
    print(
        f"Dataset saved to:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()