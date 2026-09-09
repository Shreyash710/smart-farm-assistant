from __future__ import annotations

import csv
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TP8_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "splits"
)

IP102_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102"
    / "selected"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8_v2"
)

CLASSES = [
    "beet_armyworm",
    "fruit_borer",
    "aphid",
    "melon_fruit_fly",
    "thrips",
    "spider_mite",
    "tobacco_cutworm",
    "whitefly",
]

# Tomato Pest 8 → broader v0.2 class names.
TP8_MAPPING = {
    "beet_armyworm": "beet_armyworm",
    "fruit_borer": "fruit_borer",
    "green_peach_aphid": "aphid",
    "melon_fruit_fly": "melon_fruit_fly",
    "melon_thrips": "thrips",
    "spider_mite": "spider_mite",
    "tobacco_cutworm": "tobacco_cutworm",
    "whitefly": "whitefly",
}

# IP102 selected classes already have these target names.
IP102_MAPPING = {
    "green_peach_aphid": "aphid",
    "melon_thrips": "thrips",
    "whitefly": "whitefly",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def collect_images(folder: Path):
    return sorted(
        [
            p
            for p in folder.rglob("*")
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


def copy_dataset(
    source_root: Path,
    source_mapping: dict[str, str],
    domain: str,
    splits: list[str],
    manifest_rows: dict[str, list[dict]],
):
    for split in splits:

        for source_class, target_class in source_mapping.items():

            source_dir = (
                source_root
                / split
                / source_class
            )

            if not source_dir.exists():
                raise FileNotFoundError(
                    f"Missing directory: {source_dir}"
                )

            images = collect_images(
                source_dir
            )

            destination_dir = (
                OUTPUT_ROOT
                / split
                / target_class
            )

            destination_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            for index, image_path in enumerate(images):

                # Prefix filenames so images from different
                # datasets can never collide.
                destination_name = (
                    f"{domain}_{image_path.name}"
                )

                destination = (
                    destination_dir
                    / destination_name
                )

                shutil.copy2(
                    image_path,
                    destination,
                )

                manifest_rows[split].append(
                    {
                        "image_path": str(
                            destination.resolve()
                        ),
                        "class": target_class,
                        "domain": domain,
                        "source_split": split,
                    }
                )


def main():

    if OUTPUT_ROOT.exists():
        print(
            f"Removing existing v2 dataset: "
            f"{OUTPUT_ROOT}"
        )
        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # We deliberately exclude IP102 test.
    manifest_rows = {
        "train": [],
        "val": [],
        "test": [],
    }

    print(
        "Adding Tomato Pest 8..."
    )

    copy_dataset(
        TP8_ROOT,
        TP8_MAPPING,
        "tomatopest8",
        ["train", "val", "test"],
        manifest_rows,
    )

    print(
        "Adding selected IP102..."
    )

    # IP102 train and validation only.
    copy_dataset(
        IP102_ROOT,
        IP102_MAPPING,
        "ip102",
        ["train", "val"],
        manifest_rows,
    )

    # Write manifests.
    for split, rows in manifest_rows.items():

        output_csv = (
            OUTPUT_ROOT
            / f"{split}.csv"
        )

        with output_csv.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image_path",
                    "class",
                    "domain",
                    "source_split",
                ],
            )

            writer.writeheader()
            writer.writerows(rows)

        print(
            f"{split}: {len(rows)} images"
        )

    print()
    print(
        "Combined Pest v0.2 dataset ready."
    )

    print(
        f"Location: {OUTPUT_ROOT}"
    )


if __name__ == "__main__":
    main()