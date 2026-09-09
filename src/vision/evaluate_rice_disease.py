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


def get_image_files(
    directory: Path,
) -> list[Path]:
    """
    Return all supported image files in a directory.
    """

    if not directory.exists():
        return []

    return sorted(
        [
            path
            for path in directory.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


def count_class_images(
    split: str,
) -> dict[str, int]:
    """
    Count images for every class in a dataset split.
    """

    split_dir = (
        DATASET_ROOT / split
    )

    counts = {}

    for class_name in CLASSES:

        class_dir = (
            split_dir / class_name
        )

        counts[class_name] = len(
            get_image_files(
                class_dir
            )
        )

    return counts


def get_dataset_summary() -> dict:
    """
    Return a complete summary of the Rice disease dataset.
    """

    summary = {}

    for split in [
        "train",
        "val",
        "test",
    ]:

        counts = count_class_images(
            split
        )

        summary[split] = {
            "counts": counts,
            "total": sum(
                counts.values()
            ),
        }

    summary["total"] = sum(
        summary[split]["total"]
        for split in [
            "train",
            "val",
            "test",
        ]
    )

    return summary


def validate_dataset():
    """
    Validate that all expected splits/classes exist
    and contain images.
    """

    errors = []

    for split in [
        "train",
        "val",
        "test",
    ]:

        split_dir = (
            DATASET_ROOT / split
        )

        if not split_dir.exists():
            errors.append(
                f"Missing split directory: {split_dir}"
            )
            continue

        for class_name in CLASSES:

            class_dir = (
                split_dir / class_name
            )

            if not class_dir.exists():
                errors.append(
                    f"Missing class directory: "
                    f"{class_dir}"
                )
                continue

            image_count = len(
                get_image_files(
                    class_dir
                )
            )

            if image_count == 0:
                errors.append(
                    f"No images found: "
                    f"{class_dir}"
                )

    return errors


def print_summary():
    """
    Print a human-readable dataset summary.
    """

    print(
        "===== RICE DISEASE DATASET ====="
    )

    print(
        f"Dataset root:\n{DATASET_ROOT}"
    )

    print()

    summary = get_dataset_summary()

    for split in [
        "train",
        "val",
        "test",
    ]:

        print(
            f"{split.capitalize():12s}: "
            f"{summary[split]['total']}"
        )

        for class_name, count in (
            summary[split]["counts"].items()
        ):

            print(
                f"  {class_name:20s}: "
                f"{count}"
            )

        print()

    print(
        f"Total images: "
        f"{summary['total']}"
    )

    print()

    print(
        "Classes:"
    )

    for index, class_name in enumerate(
        CLASSES
    ):

        print(
            f"{index}: {class_name}"
        )


def main():

    errors = validate_dataset()

    if errors:

        print(
            "DATASET VALIDATION FAILED"
        )

        print()

        for error in errors:
            print(
                f"ERROR: {error}"
            )

        raise SystemExit(1)

    print_summary()

    print()
    print(
        "Dataset validation: PASSED"
    )


if __name__ == "__main__":
    main()