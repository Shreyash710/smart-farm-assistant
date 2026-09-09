from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_detection"
    / "manifest.csv"
)


RICE_CLASSES = {
    0: "rice_leaf_roller",
    1: "rice_leaf_caterpillar",
    2: "paddy_stem_maggot",
    3: "asiatic_rice_borer",
    4: "yellow_rice_borer",
    5: "rice_gall_midge",
    6: "rice_stemfly",
    7: "brown_plant_hopper",
    8: "white_backed_plant_hopper",
    9: "small_brown_plant_hopper",
    10: "rice_water_weevil",
    11: "rice_leafhopper",
    12: "grain_spreader_thrips",
    13: "rice_shell_pest",
}


def parse_annotation(
    xml_path: Path,
):
    """
    Robustly parse an IP102 Pascal VOC annotation.

    Some IP102 XML files contain trailing content after
    the first complete </annotation> element.
    """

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

        clean_text = text[
            start:end
        ]

        return ET.fromstring(
            clean_text
        )


def main():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found:\n"
            f"{MANIFEST_PATH}"
        )

    df = pd.read_csv(
        MANIFEST_PATH
    )

    image_counts = defaultdict(
        lambda: defaultdict(int)
    )

    object_counts = defaultdict(
        lambda: defaultdict(int)
    )

    total_objects = 0
    parsed_images = 0
    failed_images = 0

    for _, row in df.iterrows():

        annotation_path = Path(
            row["annotation_path"]
        )

        if not annotation_path.exists():
            failed_images += 1
            continue

        try:
            root = parse_annotation(
                annotation_path
            )

        except Exception as exc:

            print(
                f"WARNING: failed to parse "
                f"{annotation_path.name}: {exc}"
            )

            failed_images += 1
            continue

        seen_classes = set()

        for obj in root.findall(
            "object"
        ):

            name_node = obj.find(
                "name"
            )

            if name_node is None:
                continue

            try:
                class_id = int(
                    name_node.text.strip()
                )

            except (
                AttributeError,
                ValueError,
            ):
                continue

            if class_id not in RICE_CLASSES:
                continue

            class_name = RICE_CLASSES[
                class_id
            ]

            split = str(
                row["split"]
            )

            object_counts[
                class_name
            ][split] += 1

            total_objects += 1

            seen_classes.add(
                class_name
            )

        split = str(
            row["split"]
        )

        for class_name in seen_classes:

            image_counts[
                class_name
            ][split] += 1

        parsed_images += 1

    print()
    print("=" * 110)
    print("IP102 RICE PEST CLASS AUDIT")
    print("=" * 110)

    print(
        f"Annotation images parsed: {parsed_images}"
    )

    print(
        f"Annotation files failed:   {failed_images}"
    )

    print()

    header = (
        f"{'ID':>3}  "
        f"{'Class':30s} "
        f"{'Trainval Img':>12} "
        f"{'Test Img':>9} "
        f"{'Trainval Obj':>13} "
        f"{'Test Obj':>9} "
        f"{'Total Img':>10} "
        f"{'Total Obj':>10}"
    )

    print(header)
    print("-" * len(header))

    for class_id, class_name in (
        RICE_CLASSES.items()
    ):

        trainval_images = image_counts[
            class_name
        ]["trainval"]

        test_images = image_counts[
            class_name
        ]["test"]

        trainval_objects = object_counts[
            class_name
        ]["trainval"]

        test_objects = object_counts[
            class_name
        ]["test"]

        total_images = (
            trainval_images
            + test_images
        )

        total_class_objects = (
            trainval_objects
            + test_objects
        )

        print(
            f"{class_id:3d}  "
            f"{class_name:30s} "
            f"{trainval_images:12d} "
            f"{test_images:9d} "
            f"{trainval_objects:13d} "
            f"{test_objects:9d} "
            f"{total_images:10d} "
            f"{total_class_objects:10d}"
        )

    print()
    print(
        f"Total Rice-class objects found: "
        f"{total_objects}"
    )


if __name__ == "__main__":
    main()