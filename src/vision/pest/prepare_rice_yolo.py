from __future__ import annotations

import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "rice_ip102_detection"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "rice_ip102_yolo"
)

SEED = 42

VAL_RATIO = 0.15

CLASS_NAMES = [
    "rice_leaf_roller",
    "paddy_stem_maggot",
    "asiatic_rice_borer",
    "yellow_rice_borer",
    "rice_stemfly",
    "small_brown_plant_hopper",
    "rice_water_weevil",
    "rice_shell_pest",
]

CLASS_ID_MAP = {
    1: 0,
    3: 1,
    4: 2,
    5: 3,
    7: 4,
    10: 5,
    11: 6,
    14: 7,
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def parse_xml(
    xml_path: Path,
):
    text = xml_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    try:
        return ET.fromstring(
            text
        )

    except ET.ParseError:

        start = text.find(
            "<annotation"
        )

        end = text.find(
            "</annotation>",
            start,
        )

        if start == -1 or end == -1:
            raise

        end += len(
            "</annotation>"
        )

        return ET.fromstring(
            text[start:end]
        )


def get_image_size(
    root,
):
    size = root.find(
        "size"
    )

    if size is None:
        raise ValueError(
            "Missing <size> in annotation"
        )

    width = int(
        size.find("width").text
    )

    height = int(
        size.find("height").text
    )

    return width, height


def convert_annotation(
    xml_path: Path,
    label_path: Path,
):
    root = parse_xml(
        xml_path
    )

    width, height = get_image_size(
        root
    )

    lines = []

    for obj in root.findall(
        "object"
    ):

        name_node = obj.find(
            "name"
        )

        if name_node is None:
            continue

        try:
            original_id = int(
                (
                    name_node.text
                    or ""
                ).strip()
            )
        except ValueError:
            continue

        if original_id not in CLASS_ID_MAP:
            continue

        yolo_class = CLASS_ID_MAP[
            original_id
        ]

        bbox = obj.find(
            "bndbox"
        )

        if bbox is None:
            continue

        xmin = float(
            bbox.find("xmin").text
        )

        ymin = float(
            bbox.find("ymin").text
        )

        xmax = float(
            bbox.find("xmax").text
        )

        ymax = float(
            bbox.find("ymax").text
        )

        xmin = max(
            0.0,
            min(
                xmin,
                width,
            ),
        )

        xmax = max(
            0.0,
            min(
                xmax,
                width,
            ),
        )

        ymin = max(
            0.0,
            min(
                ymin,
                height,
            ),
        )

        ymax = max(
            0.0,
            min(
                ymax,
                height,
            ),
        )

        box_width = (
            xmax - xmin
        )

        box_height = (
            ymax - ymin
        )

        if (
            box_width <= 0
            or box_height <= 0
        ):
            continue

        center_x = (
            (xmin + xmax)
            / 2.0
            / width
        )

        center_y = (
            (ymin + ymax)
            / 2.0
            / height
        )

        normalized_width = (
            box_width
            / width
        )

        normalized_height = (
            box_height
            / height
        )

        lines.append(
            " ".join([
                str(yolo_class),
                f"{center_x:.6f}",
                f"{center_y:.6f}",
                f"{normalized_width:.6f}",
                f"{normalized_height:.6f}",
            ])
        )

    label_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def prepare_directory(
    split: str,
):
    (
        OUTPUT_ROOT
        / "images"
        / split
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        OUTPUT_ROOT
        / "labels"
        / split
    ).mkdir(
        parents=True,
        exist_ok=True,
    )


def copy_and_convert(
    image_files,
    source_split,
    target_split,
):
    converted = 0

    for image_path in image_files:

        image_id = image_path.stem

        source_annotation = (
            SOURCE_ROOT
            / "annotations"
            / source_split
            / f"{image_id}.xml"
        )

        if not source_annotation.exists():
            print(
                f"WARNING: annotation missing "
                f"for {image_id}"
            )
            continue

        output_image = (
            OUTPUT_ROOT
            / "images"
            / target_split
            / f"{image_id}.jpg"
        )

        output_label = (
            OUTPUT_ROOT
            / "labels"
            / target_split
            / f"{image_id}.txt"
        )

        shutil.copy2(
            image_path,
            output_image,
        )

        convert_annotation(
            source_annotation,
            output_label,
        )

        converted += 1

    return converted


def main():

    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Source dataset not found:\n"
            f"{SOURCE_ROOT}"
        )

    if OUTPUT_ROOT.exists():

        print(
            "Removing existing YOLO dataset..."
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    # -----------------------------------------------------
    # Prepare directories
    # -----------------------------------------------------

    for split in [
        "train",
        "val",
        "test",
    ]:
        prepare_directory(
            split
        )

    # -----------------------------------------------------
    # Read extracted trainval/test images
    # -----------------------------------------------------

    trainval_dir = (
        SOURCE_ROOT
        / "images"
        / "trainval"
    )

    test_dir = (
        SOURCE_ROOT
        / "images"
        / "test"
    )

    trainval_images = sorted(
        [
            p
            for p in trainval_dir.iterdir()
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )

    test_images = sorted(
        [
            p
            for p in test_dir.iterdir()
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        trainval_images
    )

    val_count = int(
        len(trainval_images)
        * VAL_RATIO
    )

    val_images = trainval_images[
        :val_count
    ]

    train_images = trainval_images[
        val_count:
    ]

    print(
        f"Available trainval images: "
        f"{len(trainval_images)}"
    )

    print(
        f"Available test images:     "
        f"{len(test_images)}"
    )

    print()

    print(
        f"YOLO train: {len(train_images)}"
    )

    print(
        f"YOLO val:   {len(val_images)}"
    )

    print(
        f"YOLO test:  {len(test_images)}"
    )

    # -----------------------------------------------------
    # Convert
    # -----------------------------------------------------

    print()
    print(
        "Converting train..."
    )

    train_converted = (
        copy_and_convert(
            train_images,
            "trainval",
            "train",
        )
    )

    print(
        f"Converted: {train_converted}"
    )

    print()
    print(
        "Converting validation..."
    )

    val_converted = (
        copy_and_convert(
            val_images,
            "trainval",
            "val",
        )
    )

    print(
        f"Converted: {val_converted}"
    )

    print()
    print(
        "Converting test..."
    )

    test_converted = (
        copy_and_convert(
            test_images,
            "test",
            "test",
        )
    )

    print(
        f"Converted: {test_converted}"
    )

    # -----------------------------------------------------
    # Write data.yaml
    # -----------------------------------------------------

    yaml_path = (
        OUTPUT_ROOT
        / "data.yaml"
    )

    lines = [
        f"path: {OUTPUT_ROOT}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]

    for index, name in enumerate(
        CLASS_NAMES
    ):

        lines.append(
            f"  {index}: {name}"
        )

    yaml_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "RICE YOLO DATASET READY"
    )

    print(
        "=" * 70
    )

    print(
        f"Location: {OUTPUT_ROOT}"
    )

    print(
        f"Config:   {yaml_path}"
    )


if __name__ == "__main__":
    main()