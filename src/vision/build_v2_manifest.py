from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PV_ROOT = (
    PROJECT_ROOT
    / "data"
    / "tomato"
    / "splits"
)

TV_ROOT = (
    PROJECT_ROOT
    / "data"
    / "tomato"
    / "external_test"
    / "tomatovillage"
    / "Variant-a(Multiclass Classification)"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "tomato"
    / "v2"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# PlantVillage class names used by our model.
PV_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


# Only these Tomato-Village labels map directly
# to our existing model's label space.
TV_MAPPING = {
    "Early_blight": "Tomato___Early_blight",
    "Late_blight": "Tomato___Late_blight",
    "Healthy": "Tomato___healthy",
}


def collect_images(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(
            f"Missing directory: {folder}"
        )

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


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifests = {
        "train": [],
        "pv_val": [],
        "field_val": [],
        "field_test": [],
    }

    # ---------------------------------------------------------
    # PlantVillage
    # ---------------------------------------------------------

    print("Collecting PlantVillage images...")

    for split in ["train", "val"]:
        split_dir = PV_ROOT / split

        for class_name in PV_CLASSES:
            class_dir = split_dir / class_name

            images = collect_images(class_dir)

            target_split = (
                "train"
                if split == "train"
                else "pv_val"
            )

            for image_path in images:
                manifests[target_split].append(
                    {
                        "image_path": str(
                            image_path.resolve()
                        ),
                        "class": class_name,
                        "domain": "plantvillage",
                        "split": target_split,
                    }
                )

    # ---------------------------------------------------------
    # Tomato-Village
    # ---------------------------------------------------------

    print("Collecting Tomato-Village images...")

    for split in ["train", "val", "test"]:

        for tv_class, model_class in TV_MAPPING.items():

            class_dir = TV_ROOT / split / tv_class

            images = collect_images(class_dir)

            if split == "train":
                target_split = "train"

            elif split == "val":
                target_split = "field_val"

            else:
                target_split = "field_test"

            for image_path in images:
                manifests[target_split].append(
                    {
                        "image_path": str(
                            image_path.resolve()
                        ),
                        "class": model_class,
                        "domain": "tomatovillage",
                        "split": target_split,
                    }
                )

    # ---------------------------------------------------------
    # Write manifests
    # ---------------------------------------------------------

    fields = [
        "image_path",
        "class",
        "domain",
        "split",
    ]

    for split_name, rows in manifests.items():

        output_path = (
            OUTPUT_DIR
            / f"{split_name}.csv"
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fields,
            )

            writer.writeheader()
            writer.writerows(rows)

        print(
            f"{split_name}: {len(rows):,} images"
        )
        print(
            f"  → {output_path}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()