from __future__ import annotations

import csv
import shutil
import tarfile
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

METADATA_ZIP = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "rice_ip102_detection"
)


# =========================================================
# Selected Rice pest classes
#
# IP102 annotation IDs are 1-based.
# =========================================================

SELECTED_CLASSES = {
    1: "rice_leaf_roller",
    3: "paddy_stem_maggot",
    4: "asiatic_rice_borer",
    5: "yellow_rice_borer",
    7: "rice_stemfly",
    10: "small_brown_plant_hopper",
    11: "rice_water_weevil",
    14: "rice_shell_pest",
}


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =========================================================
# Robust XML parsing
# =========================================================

def parse_annotation(
    xml_bytes: bytes,
):
    text = xml_bytes.decode(
        "utf-8",
        errors="replace",
    )

    try:
        return ET.fromstring(text)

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


# =========================================================
# Load official trainval/test IDs
# =========================================================

def load_splits():
    with zipfile.ZipFile(
        METADATA_ZIP,
        "r",
    ) as z:

        trainval = {
            line.strip()
            for line in z.read(
                "IP102_v1.1/"
                "Detection/VOC2007/"
                "ImageSets/Main/"
                "trainval.txt"
            )
            .decode(
                "utf-8",
                errors="replace",
            )
            .splitlines()
            if line.strip()
        }

        test = {
            line.strip()
            for line in z.read(
                "IP102_v1.1/"
                "Detection/VOC2007/"
                "ImageSets/Main/"
                "test.txt"
            )
            .decode(
                "utf-8",
                errors="replace",
            )
            .splitlines()
            if line.strip()
        }

    return trainval, test


# =========================================================
# Main
# =========================================================

def main():

    if not METADATA_ZIP.exists():
        raise FileNotFoundError(
            f"IP102 ZIP not found:\n"
            f"{METADATA_ZIP}"
        )

    trainval_ids, test_ids = (
        load_splits()
    )

    print(
        "Reading IP102 detection metadata..."
    )

    print(
        f"Trainval IDs: {len(trainval_ids)}"
    )

    print(
        f"Test IDs:     {len(test_ids)}"
    )

    # -----------------------------------------------------
    # Remove old output
    # -----------------------------------------------------

    if OUTPUT_DIR.exists():

        print()
        print(
            "Removing previous Rice IP102 dataset:"
        )

        print(
            OUTPUT_DIR
        )

        shutil.rmtree(
            OUTPUT_DIR
        )

    # -----------------------------------------------------
    # Create output structure
    # -----------------------------------------------------

    for split in [
        "trainval",
        "test",
    ]:

        (
            OUTPUT_DIR
            / "images"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            OUTPUT_DIR
            / "annotations"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    # -----------------------------------------------------
    # Temporary extraction area
    # -----------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(
            temp_dir
        )

        annotations_tar = (
            temp_dir
            / "Annotations.tar"
        )

        images_tar = (
            temp_dir
            / "JPEGImages.tar"
        )

        # =================================================
        # Extract nested TARs from the ZIP
        # =================================================

        print()
        print(
            "Extracting nested detection archives..."
        )

        with zipfile.ZipFile(
            METADATA_ZIP,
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

            with z.open(
                "IP102_v1.1/"
                "Detection/VOC2007/"
                "JPEGImages.tar"
            ) as source:

                images_tar.write_bytes(
                    source.read()
                )

        # =================================================
        # Scan annotations
        # =================================================

        selected_annotations = {}

        class_image_sets = defaultdict(
            lambda: {
                "trainval": set(),
                "test": set(),
            }
        )

        class_object_counts = defaultdict(
            lambda: {
                "trainval": 0,
                "test": 0,
            }
        )

        annotation_count = 0
        failed_annotations = 0

        print(
            "Scanning annotations..."
        )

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
                    continue

                xml_bytes = extracted.read()

                try:

                    root = parse_annotation(
                        xml_bytes
                    )

                except Exception:

                    failed_annotations += 1
                    continue

                annotation_count += 1

                filename_node = root.find(
                    "filename"
                )

                if filename_node is None:
                    continue

                image_id = Path(
                    (
                        filename_node.text
                        or ""
                    ).strip()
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

                selected_objects = []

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
                            (
                                name_node.text
                                or ""
                            ).strip()
                        )

                    except ValueError:

                        continue

                    if (
                        class_id
                        not in SELECTED_CLASSES
                    ):
                        continue

                    selected_objects.append(
                        obj
                    )

                    class_name = (
                        SELECTED_CLASSES[
                            class_id
                        ]
                    )

                    class_object_counts[
                        class_name
                    ][split] += 1

                if not selected_objects:
                    continue

                # -------------------------------------------------
                # Count image once per selected class
                # -------------------------------------------------

                seen_classes = set()

                for obj in selected_objects:

                    class_id = int(
                        (
                            obj.find(
                                "name"
                            ).text
                            or ""
                        ).strip()
                    )

                    seen_classes.add(
                        SELECTED_CLASSES[
                            class_id
                        ]
                    )

                for class_name in seen_classes:

                    class_image_sets[
                        class_name
                    ][split].add(
                        image_id
                    )

                selected_annotations[
                    image_id
                ] = {
                    "split": split,
                    "xml_bytes": xml_bytes,
                }

        print(
            f"Annotations scanned: "
            f"{annotation_count}"
        )

        print(
            f"Annotation failures: "
            f"{failed_annotations}"
        )

        print(
            f"Selected images: "
            f"{len(selected_annotations)}"
        )

        # =================================================
        # Build image lookup from JPEGImages.tar
        # =================================================

        print()
        print(
            "Scanning JPEGImages.tar..."
        )

        image_lookup = {}

        with tarfile.open(
            images_tar,
            "r",
        ) as image_tar:

            for member in image_tar:

                if not member.isfile():
                    continue

                if not member.name.lower().endswith(
                    tuple(
                        IMAGE_EXTENSIONS
                    )
                ):
                    continue

                stem = Path(
                    member.name
                ).stem

                image_lookup[
                    stem
                ] = member

            print(
                f"Detection images available: "
                f"{len(image_lookup)}"
            )

            # =================================================
            # Extract selected images
            # =================================================

            extracted_images = 0
            missing_images = 0

            print()
            print(
                "Extracting selected images..."
            )

            for image_id in sorted(
                selected_annotations
            ):

                info = selected_annotations[
                    image_id
                ]

                member = image_lookup.get(
                    image_id
                )

                if member is None:

                    print(
                        f"WARNING: image not found "
                        f"for {image_id}"
                    )

                    missing_images += 1
                    continue

                image_file = (
                    image_tar.extractfile(
                        member
                    )
                )

                if image_file is None:

                    missing_images += 1
                    continue

                split = info[
                    "split"
                ]

                image_destination = (
                    OUTPUT_DIR
                    / "images"
                    / split
                    / f"{image_id}.jpg"
                )

                annotation_destination = (
                    OUTPUT_DIR
                    / "annotations"
                    / split
                    / f"{image_id}.xml"
                )

                image_destination.write_bytes(
                    image_file.read()
                )

                annotation_destination.write_bytes(
                    info["xml_bytes"]
                )

                extracted_images += 1

        # =================================================
        # Manifest
        # =================================================

    manifest_rows = []

    for split in [
        "trainval",
        "test",
    ]:

        image_dir = (
            OUTPUT_DIR
            / "images"
            / split
        )

        annotation_dir = (
            OUTPUT_DIR
            / "annotations"
            / split
        )

        for image_path in sorted(
            image_dir.iterdir()
        ):

            if not image_path.is_file():
                continue

            image_id = (
                image_path.stem
            )

            annotation_path = (
                annotation_dir
                / f"{image_id}.xml"
            )

            manifest_rows.append([
                image_id,
                split,
                str(
                    image_path.resolve()
                ),
                str(
                    annotation_path.resolve()
                ),
            ])

    manifest_path = (
        OUTPUT_DIR
        / "manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow([
            "image_id",
            "split",
            "image_path",
            "annotation_path",
        ])

        writer.writerows(
            manifest_rows
        )

    # =====================================================
    # Summary
    # =====================================================

    print()
    print(
        "=" * 90
    )

    print(
        "RICE IP102 DETECTION SUBSET READY"
    )

    print(
        "=" * 90
    )

    print(
        f"Selected images:  {len(selected_annotations)}"
    )

    print(
        f"Extracted images: {extracted_images}"
    )

    print(
        f"Missing images:   {missing_images}"
    )

    print()

    print(
        "Selected classes:"
    )

    for class_id, class_name in (
        SELECTED_CLASSES.items()
    ):

        trainval_images = len(
            class_image_sets[
                class_name
            ]["trainval"]
        )

        test_images = len(
            class_image_sets[
                class_name
            ]["test"]
        )

        trainval_objects = (
            class_object_counts[
                class_name
            ]["trainval"]
        )

        test_objects = (
            class_object_counts[
                class_name
            ]["test"]
        )

        print(
            f"  {class_name:30s}"
            f" trainval_images={trainval_images:4d}"
            f" test_images={test_images:3d}"
            f" trainval_objects={trainval_objects:4d}"
            f" test_objects={test_objects:3d}"
        )

    print()

    print(
        f"Trainval extracted: "
        f"{sum(1 for x in manifest_rows if x[1] == 'trainval')}"
    )

    print(
        f"Test extracted:     "
        f"{sum(1 for x in manifest_rows if x[1] == 'test')}"
    )

    print()

    print(
        f"Manifest:\n{manifest_path}"
    )


if __name__ == "__main__":
    main()