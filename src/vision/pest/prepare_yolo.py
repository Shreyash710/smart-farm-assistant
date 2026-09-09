from __future__ import annotations

import random
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_detection"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_yolo"
)

SEED = 42
VAL_RATIO = 0.10

# Original extraction order:
# 0 = aphids
# 1 = beet_armyworm
# 2 = whitefly
# 3 = red_spider
# 4 = prodenia_litura
CLASSES = [
    "aphids",
    "beet_armyworm",
    "whitefly",
    "red_spider",
    "prodenia_litura",
]


def parse_xml(
    xml_path: Path,
):
    """
    Parse an IP102 Pascal VOC annotation.

    Some IP102 XML files contain trailing content
    after the first complete annotation block.
    """

    text = xml_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    try:
        root = ET.fromstring(text)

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

        root = ET.fromstring(
            text[start:end]
        )

    width_node = root.find(
        "size/width"
    )

    height_node = root.find(
        "size/height"
    )

    if (
        width_node is None
        or height_node is None
    ):
        raise ValueError(
            f"Missing image dimensions: "
            f"{xml_path}"
        )

    width = int(
        width_node.text
    )

    height = int(
        height_node.text
    )

    mapping = {
        24: 0,   # aphids
        39: 1,   # beet armyworm
        71: 2,   # whitefly
        21: 3,   # red spider
        86: 4,   # prodenia litura
    }

    objects = []

    for obj in root.findall(
        "object"
    ):

        name_node = obj.find(
            "name"
        )

        box = obj.find(
            "bndbox"
        )

        if (
            name_node is None
            or box is None
        ):
            continue

        try:
            ip102_class_id = int(
                name_node.text.strip()
            )
        except (
            AttributeError,
            ValueError,
        ):
            continue

        if ip102_class_id not in mapping:
            continue

        nodes = {
            "xmin": box.find("xmin"),
            "ymin": box.find("ymin"),
            "xmax": box.find("xmax"),
            "ymax": box.find("ymax"),
        }

        if any(
            node is None
            for node in nodes.values()
        ):
            continue

        xmin = float(
            nodes["xmin"].text
        )
        ymin = float(
            nodes["ymin"].text
        )
        xmax = float(
            nodes["xmax"].text
        )
        ymax = float(
            nodes["ymax"].text
        )

        xmin = max(
            0.0,
            min(xmin, width),
        )

        ymin = max(
            0.0,
            min(ymin, height),
        )

        xmax = max(
            0.0,
            min(xmax, width),
        )

        ymax = max(
            0.0,
            min(ymax, height),
        )

        if (
            xmax <= xmin
            or ymax <= ymin
        ):
            continue

        x_center = (
            (xmin + xmax) / 2.0
        ) / width

        y_center = (
            (ymin + ymax) / 2.0
        ) / height

        box_width = (
            xmax - xmin
        ) / width

        box_height = (
            ymax - ymin
        ) / height

        objects.append(
            (
                mapping[ip102_class_id],
                x_center,
                y_center,
                box_width,
                box_height,
            )
        )

    return objects


def prepare_split(
    image_ids,
    source_split,
    output_split,
):
    source_images = (
        SOURCE_ROOT
        / "images"
        / source_split
    )

    source_annotations = (
        SOURCE_ROOT
        / "annotations"
        / source_split
    )

    output_images = (
        OUTPUT_ROOT
        / "images"
        / output_split
    )

    output_labels = (
        OUTPUT_ROOT
        / "labels"
        / output_split
    )

    output_images.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    converted = 0

    for image_id in image_ids:

        image_path = (
            source_images
            / f"{image_id}.jpg"
        )

        xml_path = (
            source_annotations
            / f"{image_id}.xml"
        )

        if not image_path.exists():
            print(
                f"Missing image: {image_id}"
            )
            continue

        if not xml_path.exists():
            print(
                f"Missing annotation: "
                f"{image_id}"
            )
            continue

        objects = parse_xml(
            xml_path
        )

        if not objects:
            continue

        shutil.copy2(
            image_path,
            output_images
            / image_path.name,
        )

        label_path = (
            output_labels
            / f"{image_id}.txt"
        )

        with label_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            for (
                class_id,
                xc,
                yc,
                w,
                h,
            ) in objects:

                f.write(
                    f"{class_id} "
                    f"{xc:.6f} "
                    f"{yc:.6f} "
                    f"{w:.6f} "
                    f"{h:.6f}\n"
                )

        converted += 1

    return converted


def main():

    if OUTPUT_ROOT.exists():
        print(
            "Removing existing YOLO dataset..."
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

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

    trainval_ids = sorted(
        p.stem
        for p in trainval_dir.glob(
            "*.jpg"
        )
    )

    test_ids = sorted(
        p.stem
        for p in test_dir.glob(
            "*.jpg"
        )
    )

    print(
        f"Available trainval images: "
        f"{len(trainval_ids)}"
    )

    print(
        f"Available test images: "
        f"{len(test_ids)}"
    )

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        trainval_ids
    )

    val_count = max(
        1,
        int(
            len(trainval_ids)
            * VAL_RATIO
        ),
    )

    val_ids = trainval_ids[
        :val_count
    ]

    train_ids = trainval_ids[
        val_count:
    ]

    print()
    print(
        f"YOLO train: "
        f"{len(train_ids)}"
    )

    print(
        f"YOLO val:   "
        f"{len(val_ids)}"
    )

    print(
        f"YOLO test:  "
        f"{len(test_ids)}"
    )

    print(
        "\nConverting train..."
    )

    train_converted = prepare_split(
        train_ids,
        "trainval",
        "train",
    )

    print(
        f"Converted: {train_converted}"
    )

    print(
        "\nConverting validation..."
    )

    val_converted = prepare_split(
        val_ids,
        "trainval",
        "val",
    )

    print(
        f"Converted: {val_converted}"
    )

    print(
        "\nConverting test..."
    )

    test_converted = prepare_split(
        test_ids,
        "test",
        "test",
    )

    print(
        f"Converted: {test_converted}"
    )

    # ------------------------------------------------------
    # YOLO data.yaml
    # ------------------------------------------------------

    yaml_path = (
        OUTPUT_ROOT
        / "data.yaml"
    )

    yaml_text = (
        f"path: {OUTPUT_ROOT.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "\n"
        "names:\n"
    )

    for index, name in enumerate(
        CLASSES
    ):

        yaml_text += (
            f"  {index}: {name}\n"
        )

    yaml_path.write_text(
        yaml_text,
        encoding="utf-8",
    )

    print()
    print(
        "=" * 70
    )

    print(
        "YOLO DATASET READY"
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