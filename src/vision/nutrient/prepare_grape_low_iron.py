from __future__ import annotations

import io
import re
import shutil
import zipfile
from pathlib import Path

from PIL import Image


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[3]
)

ARCHIVE = (
    Path.home()
    / "Downloads"
    / "dataset.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "grape_nutrient"
)


# =========================================================
# DATASET STRUCTURE
# =========================================================

ZIP_ROOT = "dataset"

SOURCE_SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


# =========================================================
# CLASS IDS FROM data.yaml
# =========================================================

CLASS_NAMES = {
    0: "Healthy",
    1: "Low-Iron Deficiency",
    2: "Mildew",
}

TARGET_CLASS_IDS = {
    0,
    1,
}


# =========================================================
# CONFIGURATION
# =========================================================

# Extra context around each annotated region.
PADDING_RATIO = 0.10

# Ignore extremely tiny bounding boxes.
MIN_CROP_SIZE = 32

JPEG_QUALITY = 95


# =========================================================
# HELPERS
# =========================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def normalize_zip_path(
    value: str,
) -> str:

    return value.replace(
        "\\",
        "/",
    )


def clamp(
    value: int,
    minimum: int,
    maximum: int,
) -> int:

    return max(
        minimum,
        min(
            value,
            maximum,
        ),
    )


def yolo_to_pixel_box(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    image_width: int,
    image_height: int,
) -> tuple[
    int,
    int,
    int,
    int,
]:

    cx = (
        x_center
        * image_width
    )

    cy = (
        y_center
        * image_height
    )

    width = (
        box_width
        * image_width
    )

    height = (
        box_height
        * image_height
    )

    xmin = cx - (
        width / 2.0
    )

    ymin = cy - (
        height / 2.0
    )

    xmax = cx + (
        width / 2.0
    )

    ymax = cy + (
        height / 2.0
    )

    pad_x = (
        width
        * PADDING_RATIO
    )

    pad_y = (
        height
        * PADDING_RATIO
    )

    xmin -= pad_x
    ymin -= pad_y
    xmax += pad_x
    ymax += pad_y

    xmin = clamp(
        int(round(xmin)),
        0,
        image_width - 1,
    )

    ymin = clamp(
        int(round(ymin)),
        0,
        image_height - 1,
    )

    xmax = clamp(
        int(round(xmax)),
        1,
        image_width,
    )

    ymax = clamp(
        int(round(ymax)),
        1,
        image_height,
    )

    return (
        xmin,
        ymin,
        xmax,
        ymax,
    )


def read_label_file(
    text: str,
) -> list[
    tuple[
        int,
        float,
        float,
        float,
        float,
    ]
]:

    objects = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            continue

        try:

            class_id = int(
                parts[0]
            )

            x_center = float(
                parts[1]
            )

            y_center = float(
                parts[2]
            )

            box_width = float(
                parts[3]
            )

            box_height = float(
                parts[4]
            )

        except ValueError:

            continue

        objects.append(
            (
                class_id,
                x_center,
                y_center,
                box_width,
                box_height,
            )
        )

    return objects


def find_image_for_label(
    names: list[str],
    split: str,
    label_name: str,
) -> str | None:

    normalized_label = normalize_zip_path(
        label_name
    )

    label_stem = Path(
        normalized_label
    ).stem

    possible_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    )

    for extension in possible_extensions:

        candidate = (
            f"{ZIP_ROOT}/"
            f"{split}/images/"
            f"{label_stem}{extension}"
        )

        if candidate in names:

            return candidate

    return None


def make_output_directories() -> None:

    if OUTPUT_DIR.exists():

        print(
            "Removing previous "
            "Grape nutrient dataset..."
        )

        shutil.rmtree(
            OUTPUT_DIR
        )

    for split in (
        "train",
        "val",
        "test",
    ):

        for class_name in (
            "Healthy",
            "Low-Iron Deficiency",
        ):

            (
                OUTPUT_DIR
                / split
                / class_name
            ).mkdir(
                parents=True,
                exist_ok=True,
            )


def count_files(
    path: Path,
) -> int:

    return len(
        [
            p
            for p in path.rglob("*")
            if p.is_file()
        ]
    )


# =========================================================
# MAIN
# =========================================================

def main() -> None:

    print(
        "=" * 80
    )

    print(
        "GRAPE NUTRIENT DATASET PREPARATION"
    )

    print(
        "=" * 80
    )

    print(
        f"Archive:\n{ARCHIVE}"
    )

    print(
        f"Output:\n{OUTPUT_DIR}"
    )


    if not ARCHIVE.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n"
            f"{ARCHIVE}"
        )


    make_output_directories()


    # -----------------------------------------------------
    # Statistics
    # -----------------------------------------------------

    statistics = {

        "train": {
            "Healthy": 0,
            "Low-Iron Deficiency": 0,
        },

        "val": {
            "Healthy": 0,
            "Low-Iron Deficiency": 0,
        },

        "test": {
            "Healthy": 0,
            "Low-Iron Deficiency": 0,
        },
    }


    source_images = {
        "train": set(),
        "val": set(),
        "test": set(),
    }


    # -----------------------------------------------------
    # Open ZIP
    # -----------------------------------------------------

    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as archive:

        names = {
            normalize_zip_path(name)
            for name in archive.namelist()
        }


        # -------------------------------------------------
        # Validate data.yaml
        # -------------------------------------------------

        yaml_name = (
            f"{ZIP_ROOT}/data.yaml"
        )

        if yaml_name not in names:

            raise RuntimeError(
                "dataset/data.yaml was not found."
            )

        yaml_text = archive.read(
            yaml_name
        ).decode(
            "utf-8",
            "ignore",
        )

        print()
        print(
            "Dataset configuration:"
        )

        print(
            yaml_text
        )


        # -------------------------------------------------
        # Process each split
        # -------------------------------------------------

        for source_split, output_split in (
            SOURCE_SPLITS.items()
        ):

            print()
            print(
                "=" * 80
            )

            print(
                f"PROCESSING {source_split.upper()}"
            )

            print(
                "=" * 80
            )


            label_prefix = (
                f"{ZIP_ROOT}/"
                f"{source_split}/labels/"
            )


            labels = [
                name
                for name in names
                if name.startswith(
                    label_prefix
                )
                and name.lower().endswith(
                    ".txt"
                )
            ]


            print(
                f"Label files: "
                f"{len(labels)}"
            )


            processed_images = set()

            skipped_no_image = 0
            skipped_invalid_label = 0
            skipped_tiny_crop = 0

            crop_number = 0


            for index, label_name in enumerate(
                labels,
                start=1,
            ):

                image_name = (
                    find_image_for_label(
                        names,
                        source_split,
                        label_name,
                    )
                )

                if image_name is None:

                    skipped_no_image += 1

                    continue


                image_id = Path(
                    image_name
                ).stem

                processed_images.add(
                    image_id
                )

                source_images[
                    output_split
                ].add(
                    image_id
                )


                label_text = archive.read(
                    label_name
                ).decode(
                    "utf-8",
                    "ignore",
                )


                objects = read_label_file(
                    label_text
                )


                if not objects:

                    skipped_invalid_label += 1

                    continue


                try:

                    image_bytes = (
                        archive.read(
                            image_name
                        )
                    )

                    image = Image.open(
                        io.BytesIO(
                            image_bytes
                        )
                    ).convert(
                        "RGB"
                    )

                except Exception:

                    skipped_invalid_label += 1

                    continue


                image_width, image_height = (
                    image.size
                )


                target_index = 0


                for (
                    class_id,
                    x_center,
                    y_center,
                    box_width,
                    box_height,
                ) in objects:

                    # Ignore mildew entirely.
                    if (
                        class_id
                        not in TARGET_CLASS_IDS
                    ):
                        continue


                    if (
                        class_id
                        not in CLASS_NAMES
                    ):
                        continue


                    (
                        xmin,
                        ymin,
                        xmax,
                        ymax,
                    ) = yolo_to_pixel_box(
                        x_center,
                        y_center,
                        box_width,
                        box_height,
                        image_width,
                        image_height,
                    )


                    crop_width = (
                        xmax - xmin
                    )

                    crop_height = (
                        ymax - ymin
                    )


                    if (
                        crop_width
                        < MIN_CROP_SIZE
                        or
                        crop_height
                        < MIN_CROP_SIZE
                    ):

                        skipped_tiny_crop += 1

                        continue


                    crop = image.crop(
                        (
                            xmin,
                            ymin,
                            xmax,
                            ymax,
                        )
                    )


                    class_name = (
                        CLASS_NAMES[
                            class_id
                        ]
                    )


                    crop_number += 1

                    target_index += 1


                    filename = (
                        f"{safe_name(image_id)}"
                        f"_crop_{target_index:03d}"
                        f"_{crop_number:06d}.jpg"
                    )


                    output_path = (
                        OUTPUT_DIR
                        / output_split
                        / class_name
                        / filename
                    )


                    crop.save(
                        output_path,
                        format="JPEG",
                        quality=JPEG_QUALITY,
                        optimize=True,
                    )


                    statistics[
                        output_split
                    ][
                        class_name
                    ] += 1


                if (
                    index == 1
                    or index % 50 == 0
                    or index == len(labels)
                ):

                    print(
                        f"\rProcessed "
                        f"{index}/{len(labels)}",
                        end="",
                    )


            print()

            print(
                f"Images processed: "
                f"{len(processed_images)}"
            )

            print(
                f"Missing images: "
                f"{skipped_no_image}"
            )

            print(
                f"Invalid labels/images: "
                f"{skipped_invalid_label}"
            )

            print(
                f"Tiny crops skipped: "
                f"{skipped_tiny_crop}"
            )


    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print()
    print(
        "=" * 80
    )

    print(
        "PREPARATION COMPLETE"
    )

    print(
        "=" * 80
    )


    total = 0


    for split in (
        "train",
        "val",
        "test",
    ):

        healthy = statistics[
            split
        ][
            "Healthy"
        ]

        low_iron = statistics[
            split
        ][
            "Low-Iron Deficiency"
        ]

        split_total = (
            healthy
            + low_iron
        )

        total += split_total


        print(
            f"{split.upper():5s}: "
            f"{split_total:4d} crops | "
            f"Healthy={healthy:4d} | "
            f"Low-Iron={low_iron:4d}"
        )


    print()
    print(
        f"TOTAL: {total} crops"
    )


    print()
    print(
        "Output structure:"
    )

    print(
        OUTPUT_DIR
    )


def safe_name(
    value: str,
) -> str:

    value = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value,
    )

    return value.strip(
        "_"
    )


if __name__ == "__main__":

    main()