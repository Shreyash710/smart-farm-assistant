from __future__ import annotations

import csv
import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Banana Pest Detection.v1i.yolov11.zip"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "banana_pest"
)

SPLITS = {
    "train": "train",
    "valid": "valid",
    "test": "test",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


def main() -> None:

    print("=" * 80)
    print("BANANA PEST DATASET EXTRACTION")
    print("=" * 80)

    print()
    print("Project root:")
    print(PROJECT_ROOT)

    print()
    print("ZIP:")
    print(ZIP_PATH)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"ZIP not found:\n{ZIP_PATH}"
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

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as archive:

        members = archive.namelist()

        print()
        print(
            f"Archive members: {len(members)}"
        )

        # --------------------------------------------------
        # Read YAML
        # --------------------------------------------------

        yaml_members = [
            name
            for name in members
            if Path(name).name.lower()
            in {"data.yaml", "data.yml"}
        ]

        if yaml_members:

            yaml_text = archive.read(
                yaml_members[0]
            ).decode(
                "utf-8",
                errors="replace",
            )

            print()
            print("=" * 80)
            print("DATASET CONFIGURATION")
            print("=" * 80)
            print(yaml_text)

        # --------------------------------------------------
        # Count images / labels
        # --------------------------------------------------

        print()
        print("=" * 80)
        print("SOURCE COUNTS")
        print("=" * 80)

        split_counts = {}

        for split, zip_split in SPLITS.items():

            images = [
                name
                for name in members
                if name.startswith(
                    f"{zip_split}/images/"
                )
                and Path(name).suffix
                in IMAGE_EXTENSIONS
            ]

            labels = [
                name
                for name in members
                if name.startswith(
                    f"{zip_split}/labels/"
                )
                and Path(name).suffix.lower()
                == ".txt"
            ]

            split_counts[split] = {
                "images": len(images),
                "labels": len(labels),
            }

            print(
                f"{split:6s} "
                f"images={len(images):4d} "
                f"labels={len(labels):4d}"
            )

        # --------------------------------------------------
        # Extract
        # --------------------------------------------------

        print()
        print("=" * 80)
        print("EXTRACTING")
        print("=" * 80)

        manifest_rows = []
        extracted_images = 0
        extracted_labels = 0

        for split, zip_split in SPLITS.items():

            image_members = [
                name
                for name in members
                if name.startswith(
                    f"{zip_split}/images/"
                )
                and Path(name).suffix
                in IMAGE_EXTENSIONS
            ]

            label_members = [
                name
                for name in members
                if name.startswith(
                    f"{zip_split}/labels/"
                )
                and Path(name).suffix.lower()
                == ".txt"
            ]

            image_output = (
                OUTPUT_ROOT
                / split
                / "images"
            )

            label_output = (
                OUTPUT_ROOT
                / split
                / "labels"
            )

            image_output.mkdir(
                parents=True,
                exist_ok=True,
            )

            label_output.mkdir(
                parents=True,
                exist_ok=True,
            )

            # ----------------------------------------------
            # Images
            # ----------------------------------------------

            for member in image_members:

                filename = Path(
                    member
                ).name

                output_path = (
                    image_output
                    / filename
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

                extracted_images += 1

                manifest_rows.append(
                    {
                        "split": split,
                        "type": "image",
                        "path": str(
                            output_path.relative_to(
                                OUTPUT_ROOT
                            )
                        ),
                        "source_member": member,
                    }
                )

            # ----------------------------------------------
            # Labels
            # ----------------------------------------------

            for member in label_members:

                filename = Path(
                    member
                ).name

                output_path = (
                    label_output
                    / filename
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

                extracted_labels += 1

                manifest_rows.append(
                    {
                        "split": split,
                        "type": "label",
                        "path": str(
                            output_path.relative_to(
                                OUTPUT_ROOT
                            )
                        ),
                        "source_member": member,
                    }
                )

        # --------------------------------------------------
        # Copy data.yaml
        # --------------------------------------------------

        if yaml_members:

            yaml_output = (
                OUTPUT_ROOT
                / "data.yaml"
            )

            yaml_output.write_text(
                archive.read(
                    yaml_members[0]
                ).decode(
                    "utf-8",
                    errors="replace",
                ),
                encoding="utf-8",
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
                "type",
                "path",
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
    print("BANANA PEST DATASET READY")
    print("=" * 80)

    print()
    print("Location:")
    print(OUTPUT_ROOT)

    print()
    print("Manifest:")
    print(manifest_path)

    print()
    print(
        f"Extracted images: {extracted_images}"
    )

    print(
        f"Extracted labels: {extracted_labels}"
    )

    print()
    print("Structure:")
    print(
        "banana_pest/"
    )
    print(
        "├── train/"
    )
    print(
        "│   ├── images/"
    )
    print(
        "│   └── labels/"
    )
    print(
        "├── valid/"
    )
    print(
        "│   ├── images/"
    )
    print(
        "│   └── labels/"
    )
    print(
        "├── test/"
    )
    print(
        "│   ├── images/"
    )
    print(
        "│   └── labels/"
    )
    print(
        "├── data.yaml"
    )
    print(
        "└── manifest.csv"
    )

    print()
    print(
        "Training has NOT been started."
    )


if __name__ == "__main__":
    main()