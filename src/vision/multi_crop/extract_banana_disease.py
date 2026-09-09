from __future__ import annotations

import csv
import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "banana_ld_dataset.zip"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "banana_disease"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}

# Source folder -> clean folder/model label
CLASS_MAP = {
    "healthy": "Healthy",
    "panama": "Panama Disease",
    "sigatoka": "Sigatoka Disease",
}

SPLITS = (
    "train",
    "val",
    "test",
)


def main() -> None:

    print("=" * 80)
    print("BANANA DISEASE DATASET EXTRACTION")
    print("=" * 80)

    print()
    print("Project root:")
    print(PROJECT_ROOT)

    print()
    print("ZIP:")
    print(ZIP_PATH)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Banana disease ZIP not found:\n{ZIP_PATH}"
        )

    if OUTPUT_ROOT.exists():

        print()
        print("Removing previous extraction:")
        print(OUTPUT_ROOT)

        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Opening ZIP...")

    manifest_rows = []

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as archive:

        members = archive.namelist()

        print(
            f"Archive members: {len(members)}"
        )

        counts = {
            split: {
                class_name: 0
                for class_name in CLASS_MAP.values()
            }
            for split in SPLITS
        }

        print()
        print("=" * 80)
        print("SOURCE DATASET")
        print("=" * 80)

        for split in SPLITS:

            for source_class, clean_class in CLASS_MAP.items():

                prefix = (
                    f"Banana_Leaf_Dataset/"
                    f"{split}/"
                    f"{source_class}/"
                )

                class_members = [
                    member
                    for member in members
                    if member.startswith(prefix)
                    and Path(member).suffix in IMAGE_EXTENSIONS
                ]

                counts[
                    split
                ][
                    clean_class
                ] = len(class_members)

                print(
                    f"{split:5s} "
                    f"{clean_class:22s} "
                    f"{len(class_members):4d}"
                )

        print()
        print("Extracting...")

        extracted = 0

        for split in SPLITS:

            for source_class, clean_class in CLASS_MAP.items():

                prefix = (
                    f"Banana_Leaf_Dataset/"
                    f"{split}/"
                    f"{source_class}/"
                )

                class_members = [
                    member
                    for member in members
                    if member.startswith(prefix)
                    and Path(member).suffix in IMAGE_EXTENSIONS
                ]

                output_dir = (
                    OUTPUT_ROOT
                    / split
                    / clean_class
                )

                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                for member in class_members:

                    original_name = Path(
                        member
                    ).name

                    # Add a deterministic prefix so duplicate
                    # filenames from different folders cannot collide.
                    output_name = (
                        f"{split}_"
                        f"{source_class}_"
                        f"{original_name}"
                    )

                    output_path = (
                        output_dir
                        / output_name
                    )

                    with archive.open(
                        member
                    ) as source:

                        with output_path.open(
                            "wb"
                        ) as target:

                            shutil.copyfileobj(
                                source,
                                target,
                                length=1024 * 1024,
                            )

                    extracted += 1

                    manifest_rows.append(
                        {
                            "split": split,
                            "class_name": clean_class,
                            "source_class": source_class,
                            "image_path": str(
                                output_path.relative_to(
                                    OUTPUT_ROOT
                                )
                            ),
                            "source_member": member,
                        }
                    )

                    if extracted % 250 == 0:

                        print(
                            f"Extracted "
                            f"{extracted}"
                        )

    # ------------------------------------------------------
    # Manifest
    # ------------------------------------------------------

    manifest_path = (
        OUTPUT_ROOT
        / "manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "class_name",
                "source_class",
                "image_path",
                "source_member",
            ],
        )

        writer.writeheader()

        writer.writerows(
            manifest_rows
        )

    # ------------------------------------------------------
    # Final report
    # ------------------------------------------------------

    print()
    print("=" * 80)
    print("BANANA DISEASE DATASET READY")
    print("=" * 80)

    print()
    print(
        f"Location:\n{OUTPUT_ROOT}"
    )

    print()
    print(
        f"Manifest:\n{manifest_path}"
    )

    print()
    print("Split statistics:")

    for split in SPLITS:

        print()

        for class_name in CLASS_MAP.values():

            count = counts[
                split
            ][
                class_name
            ]

            print(
                f"{split:5s} "
                f"{class_name:22s} "
                f"{count:4d}"
            )

    print()
    print(
        f"Total extracted: {extracted}"
    )

    print()
    print(
        "Dataset extraction complete."
    )

    print(
        "Training has NOT been started."
    )


if __name__ == "__main__":
    main()