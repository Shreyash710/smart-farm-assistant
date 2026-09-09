from __future__ import annotations

import tempfile
import tarfile
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

IP102_IMAGE_TAR = (
    Path.home()
    / "Downloads"
    / "ip102_v1.1-002.tar"
)

IP102_METADATA_ZIP = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)


# =========================================================
# IP102 Rice pest classes
#
# IMPORTANT:
# IP102 classes.txt uses 1-based class IDs.
# =========================================================

RICE_CLASSES = {
    1: "rice_leaf_roller",
    2: "rice_leaf_caterpillar",
    3: "paddy_stem_maggot",
    4: "asiatic_rice_borer",
    5: "yellow_rice_borer",
    6: "rice_gall_midge",
    7: "rice_stemfly",
    8: "brown_plant_hopper",
    9: "white_backed_plant_hopper",
    10: "small_brown_plant_hopper",
    11: "rice_water_weevil",
    12: "rice_leafhopper",
    13: "grain_spreader_thrips",
    14: "rice_shell_pest",
}


# =========================================================
# Robust XML parser
# =========================================================

def parse_annotation(
    xml_bytes: bytes,
):
    """
    Parse an IP102 Pascal VOC XML annotation.

    Some IP102 files contain extra content after the
    first complete </annotation> block. In that case,
    extract only the first complete annotation block.
    """

    text = xml_bytes.decode(
        "utf-8",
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


# =========================================================
# Load official detection splits
# =========================================================

def load_splits():
    """
    Read trainval.txt and test.txt from the IP102 metadata ZIP.
    """

    if not IP102_METADATA_ZIP.exists():
        raise FileNotFoundError(
            "IP102 metadata ZIP not found:\n"
            f"{IP102_METADATA_ZIP}"
        )

    with zipfile.ZipFile(
        IP102_METADATA_ZIP,
        "r",
    ) as z:

        trainval_text = z.read(
            "IP102_v1.1/"
            "Detection/VOC2007/"
            "ImageSets/Main/"
            "trainval.txt"
        ).decode(
            "utf-8",
            errors="replace",
        )

        test_text = z.read(
            "IP102_v1.1/"
            "Detection/VOC2007/"
            "ImageSets/Main/"
            "test.txt"
        ).decode(
            "utf-8",
            errors="replace",
        )

    trainval_ids = {
        line.strip()
        for line in trainval_text.splitlines()
        if line.strip()
    }

    test_ids = {
        line.strip()
        for line in test_text.splitlines()
        if line.strip()
    }

    return (
        trainval_ids,
        test_ids,
    )


# =========================================================
# Main audit
# =========================================================

def main():

    if not IP102_IMAGE_TAR.exists():
        raise FileNotFoundError(
            "IP102 image archive not found:\n"
            f"{IP102_IMAGE_TAR}"
        )

    if not IP102_METADATA_ZIP.exists():
        raise FileNotFoundError(
            "IP102 metadata ZIP not found:\n"
            f"{IP102_METADATA_ZIP}"
        )

    trainval_ids, test_ids = (
        load_splits()
    )

    print(
        "Opening original IP102 archive..."
    )

    print(
        f"Trainval IDs: {len(trainval_ids)}"
    )

    print(
        f"Test IDs:     {len(test_ids)}"
    )

    # -----------------------------------------------------
    # Counters
    # -----------------------------------------------------

    image_counts = defaultdict(
        lambda: {
            "trainval": set(),
            "test": set(),
        }
    )

    object_counts = defaultdict(
        lambda: {
            "trainval": 0,
            "test": 0,
        }
    )

    annotations_scanned = 0
    annotations_failed = 0

    # -----------------------------------------------------
    # Extract nested Annotations.tar temporarily
    # -----------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(
            temp_dir
        )

        annotations_tar = (
            temp_dir
            / "Annotations.tar"
        )

        print(
            "Extracting Annotations.tar..."
        )

        with zipfile.ZipFile(
            IP102_METADATA_ZIP,
            "r",
        ) as z:

            with z.open(
                "IP102_v1.1/"
                "Detection/VOC2007/"
                "Annotations.tar"
            ) as source:

                annotations_tar.write_bytes(
                    source.read()
                )

        print(
            "Scanning annotations..."
        )

        # -------------------------------------------------
        # Scan all annotations
        # -------------------------------------------------

        with tarfile.open(
            annotations_tar,
            "r",
        ) as tar:

            for member in tar:

                if not member.isfile():
                    continue

                if not member.name.lower().endswith(
                    ".xml"
                ):
                    continue

                extracted = tar.extractfile(
                    member
                )

                if extracted is None:
                    annotations_failed += 1
                    continue

                xml_bytes = extracted.read()

                try:
                    root = parse_annotation(
                        xml_bytes
                    )

                except Exception:

                    annotations_failed += 1
                    continue

                annotations_scanned += 1

                # -------------------------------------------------
                # Determine image ID
                # -------------------------------------------------

                filename_node = root.find(
                    "filename"
                )

                if filename_node is None:
                    continue

                image_id = (
                    filename_node.text or ""
                ).strip()

                # Some annotations could include .jpg.
                image_id = Path(
                    image_id
                ).stem

                # -------------------------------------------------
                # Determine official split
                # -------------------------------------------------

                if image_id in trainval_ids:

                    split = "trainval"

                elif image_id in test_ids:

                    split = "test"

                else:

                    continue

                # -------------------------------------------------
                # Read objects
                # -------------------------------------------------

                seen_classes = set()

                for obj in root.findall(
                    "object"
                ):

                    name_node = obj.find(
                        "name"
                    )

                    if name_node is None:
                        continue

                    raw_class_id = (
                        name_node.text or ""
                    ).strip()

                    try:
                        class_id = int(
                            raw_class_id
                        )

                    except ValueError:
                        continue

                    if class_id not in RICE_CLASSES:
                        continue

                    class_name = RICE_CLASSES[
                        class_id
                    ]

                    object_counts[
                        class_name
                    ][split] += 1

                    seen_classes.add(
                        class_name
                    )

                # -------------------------------------------------
                # An image counts once per class,
                # regardless of how many objects it contains.
                # -------------------------------------------------

                for class_name in seen_classes:

                    image_counts[
                        class_name
                    ][split].add(
                        image_id
                    )

    # =====================================================
    # Print results
    # =====================================================

    print()
    print(
        "=" * 112
    )

    print(
        "ORIGINAL IP102 RICE PEST AUDIT"
    )

    print(
        "=" * 112
    )

    print(
        f"Annotations scanned: {annotations_scanned}"
    )

    print(
        f"Annotations failed:  {annotations_failed}"
    )

    print()

    header = (
        f"{'ID':>3} "
        f"{'Class':30s} "
        f"{'Trainval Images':>16} "
        f"{'Test Images':>12} "
        f"{'Trainval Objects':>17} "
        f"{'Test Objects':>12} "
        f"{'Total Images':>13} "
        f"{'Total Objects':>13}"
    )

    print(
        header
    )

    print(
        "-" * len(header)
    )

    total_rice_images = set()
    total_rice_objects = 0

    for class_id, class_name in (
        RICE_CLASSES.items()
    ):

        trainval_images = len(
            image_counts[
                class_name
            ]["trainval"]
        )

        test_images = len(
            image_counts[
                class_name
            ]["test"]
        )

        trainval_objects = (
            object_counts[
                class_name
            ]["trainval"]
        )

        test_objects = (
            object_counts[
                class_name
            ]["test"]
        )

        total_images = (
            trainval_images
            + test_images
        )

        total_objects = (
            trainval_objects
            + test_objects
        )

        total_rice_objects += (
            total_objects
        )

        print(
            f"{class_id:3d} "
            f"{class_name:30s} "
            f"{trainval_images:16d} "
            f"{test_images:12d} "
            f"{trainval_objects:17d} "
            f"{test_objects:12d} "
            f"{total_images:13d} "
            f"{total_objects:13d}"
        )

    print()

    print(
        f"Total Rice-class objects: "
        f"{total_rice_objects}"
    )

    print()

    print(
        "NOTE:"
    )

    print(
        "The existing data\\pests\\ip102_detection "
        "directory is only the previously extracted "
        "Tomato pest subset."
    )

    print(
        "This audit reads the ORIGINAL IP102 archive "
        "from Downloads."
    )

    print(
        "IP102 class IDs are treated as 1-based, "
        "matching classes.txt."
    )


if __name__ == "__main__":
    main()