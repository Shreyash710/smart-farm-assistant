from __future__ import annotations

import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "nutrient"
    / "rice_plant_lacks_nutrients"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "nutrient_split"
)

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


CLASS_MAP = {
    "Nitrogen(N)": "Nitrogen Deficiency",
    "Phosphorus(P)": "Phosphorus Deficiency",
    "Potassium(K)": "Potassium Deficiency",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def split_files(
    files: list[Path],
):
    rng = random.Random(
        SEED
    )

    files = files.copy()

    rng.shuffle(
        files
    )

    n = len(files)

    train_count = int(
        n * TRAIN_RATIO
    )

    val_count = int(
        n * VAL_RATIO
    )

    train = files[
        :train_count
    ]

    val = files[
        train_count:
        train_count + val_count
    ]

    test = files[
        train_count + val_count:
    ]

    return (
        train,
        val,
        test,
    )


def copy_files(
    files: list[Path],
    class_name: str,
    split: str,
):
    destination = (
        OUTPUT_ROOT
        / split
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

    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Source not found:\n"
            f"{SOURCE_ROOT}"
        )

    if OUTPUT_ROOT.exists():

        print(
            "Removing existing nutrient split..."
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    totals = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    print(
        "===== RICE NUTRIENT SPLIT ====="
    )

    print(
        f"Source:\n{SOURCE_ROOT}"
    )

    print()

    for source_name, class_name in (
        CLASS_MAP.items()
    ):

        source_dir = (
            SOURCE_ROOT
            / source_name
        )

        if not source_dir.exists():
            raise FileNotFoundError(
                f"Missing class directory:\n"
                f"{source_dir}"
            )

        files = [
            p
            for p in source_dir.rglob("*")
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]

        train, val, test = split_files(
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

        totals["train"] += len(train)
        totals["val"] += len(val)
        totals["test"] += len(test)

        print(
            f"{class_name:22s} "
            f"train={len(train):3d} "
            f"val={len(val):3d} "
            f"test={len(test):3d} "
            f"total={len(files):3d}"
        )

    print()

    print(
        "Totals:"
    )

    print(
        f"Train:      {totals['train']}"
    )

    print(
        f"Validation: {totals['val']}"
    )

    print(
        f"Test:       {totals['test']}"
    )

    print(
        f"Total:      "
        f"{sum(totals.values())}"
    )

    print()

    print(
        f"Dataset saved to:\n"
        f"{OUTPUT_ROOT}"
    )


if __name__ == "__main__":
    main()