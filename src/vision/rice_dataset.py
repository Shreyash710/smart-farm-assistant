from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "disease_split"
)

CLASSES = [
    "Healthy",
    "Insect",
    "Leaf Scald",
    "Rice Blast",
    "Rice Leaffolder",
    "Rice Stripes",
    "Rice Tungro",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def count_split(
    split: str,
) -> dict[str, int]:

    split_dir = (
        DATASET_ROOT / split
    )

    counts = {}

    for class_name in CLASSES:

        class_dir = (
            split_dir / class_name
        )

        if not class_dir.exists():
            counts[class_name] = 0
            continue

        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        )

    return counts


def main():

    print(
        "===== RICE DISEASE DATASET ====="
    )

    print(
        f"Dataset: {DATASET_ROOT}"
    )

    print()

    total = 0

    for split in [
        "train",
        "val",
        "test",
    ]:

        counts = count_split(
            split
        )

        split_total = sum(
            counts.values()
        )

        total += split_total

        print(
            f"{split.capitalize():12s}: "
            f"{split_total}"
        )

        for class_name, count in (
            counts.items()
        ):

            print(
                f"  {class_name:20s}: "
                f"{count}"
            )

        print()

    print(
        f"Total images: {total}"
    )

    print()
    print("Classes:")

    for index, class_name in enumerate(
        CLASSES
    ):

        print(
            f"{index}: {class_name}"
        )


if __name__ == "__main__":
    main()