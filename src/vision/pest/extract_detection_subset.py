from __future__ import annotations

import csv
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = Path(
    Path.home() / "Downloads" / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_detection"
)

ANNOTATIONS_MEMBER = (
    "IP102_v1.1/Detection/"
    "VOC2007/Annotations.tar"
)

IMAGES_MEMBER = (
    "IP102_v1.1/Detection/"
    "VOC2007/JPEGImages.tar"
)

TRAINVAL_MEMBER = (
    "IP102_v1.1/Detection/"
    "VOC2007/ImageSets/Main/trainval.txt"
)

TEST_MEMBER = (
    "IP102_v1.1/Detection/"
    "VOC2007/ImageSets/Main/test.txt"
)

# IP102 detection XML uses ZERO-BASED class IDs.
#
# We deliberately begin with a small set of classes that
# have reasonably substantial annotation counts.
TARGET_CLASSES = {
    24: "aphids",
    39: "beet_armyworm",
    71: "whitefly",
    21: "red_spider",
    86: "prodenia_litura",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def parse_annotation(
    xml_bytes: bytes,
):
    """
    Parse an IP102 Pascal VOC annotation.

    Some files contain trailing content after the first
    complete <annotation>...</annotation> block, so we
    fall back to extracting the first complete block.
    """

    text = xml_bytes.decode(
        "utf-8",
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

    objects = []

    for obj in root.findall("object"):

        name_node = obj.find("name")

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

        box = obj.find("bndbox")

        if box is None:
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

        objects.append(
            {
                "class_id": class_id,
                "bbox": (
                    int(nodes["xmin"].text),
                    int(nodes["ymin"].text),
                    int(nodes["xmax"].text),
                    int(nodes["ymax"].text),
                ),
            }
        )

    return root, objects


def read_split(
    zip_file: zipfile.ZipFile,
    member_name: str,
) -> set[str]:

    text = zip_file.read(
        member_name
    ).decode("utf-8")

    return {
        line.strip()
        for line in text.splitlines()
        if line.strip()
    }


def main():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Missing IP102 ZIP:\n{ZIP_PATH}"
        )

    if OUTPUT_DIR.exists():

        print(
            f"Removing previous dataset:\n"
            f"{OUTPUT_DIR}"
        )

        shutil.rmtree(
            OUTPUT_DIR
        )

    images_root = (
        OUTPUT_DIR / "images"
    )

    annotations_root = (
        OUTPUT_DIR / "annotations"
    )

    images_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotations_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Reading detection splits...")

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as z:

        trainval_ids = read_split(
            z,
            TRAINVAL_MEMBER,
        )

        test_ids = read_split(
            z,
            TEST_MEMBER,
        )

    print(
        f"Trainval IDs: {len(trainval_ids):,}"
    )

    print(
        f"Test IDs:     {len(test_ids):,}"
    )

    selected = {}

    with tempfile.TemporaryDirectory(
        prefix="ip102_detect_"
    ) as temp_dir:

        temp_dir = Path(temp_dir)

        annotations_tar = (
            temp_dir
            / "Annotations.tar"
        )

        images_tar = (
            temp_dir
            / "JPEGImages.tar"
        )

        # --------------------------------------------------
        # Extract nested annotation TAR.
        # --------------------------------------------------

        print(
            "\nExtracting Annotations.tar..."
        )

        with zipfile.ZipFile(
            ZIP_PATH,
            "r",
        ) as z:

            with z.open(
                ANNOTATIONS_MEMBER,
                "r",
            ) as source:

                with annotations_tar.open(
                    "wb"
                ) as destination:

                    shutil.copyfileobj(
                        source,
                        destination,
                        length=1024 * 1024,
                    )

        # --------------------------------------------------
        # Scan annotations.
        # --------------------------------------------------

        print(
            "Scanning annotations..."
        )

        annotation_count = 0
        parse_errors = 0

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

                file_obj = tar.extractfile(
                    member
                )

                if file_obj is None:
                    continue

                xml_bytes = file_obj.read()

                try:
                    root, objects = (
                        parse_annotation(
                            xml_bytes
                        )
                    )

                except Exception as exc:

                    parse_errors += 1

                    if parse_errors <= 10:
                        print(
                            "Parse warning:",
                            member.name,
                            exc,
                        )

                    continue

                annotation_count += 1

                image_id = Path(
                    member.name
                ).stem

                if image_id not in trainval_ids and image_id not in test_ids:
                    continue

                object_class_ids = {
                    obj["class_id"]
                    for obj in objects
                }

                # Keep only images where EVERY annotation
                # belongs to one of our selected classes.
                #
                # This avoids silently ignoring an
                # additional pest in a training image.

                if not object_class_ids:
                    continue

                if not (
                    object_class_ids
                    <= set(TARGET_CLASSES)
                ):
                    continue

                if image_id in test_ids:
                    split = "test"
                else:
                    split = "trainval"

                selected[image_id] = {
                    "split": split,
                    "xml": xml_bytes,
                    "objects": objects,
                    "width": int(
                        root.find("size/width").text
                    ),
                    "height": int(
                        root.find("size/height").text
                    ),
                }

        print(
            f"Annotation files parsed: "
            f"{annotation_count:,}"
        )

        print(
            f"Selected images: "
            f"{len(selected):,}"
        )

        # --------------------------------------------------
        # Count selected objects/classes.
        # --------------------------------------------------

        class_images = {
            class_id: set()
            for class_id in TARGET_CLASSES
        }

        class_objects = {
            class_id: 0
            for class_id in TARGET_CLASSES
        }

        split_counts = {
            "trainval": 0,
            "test": 0,
        }

        for image_id, meta in selected.items():

            split_counts[
                meta["split"]
            ] += 1

            for obj in meta["objects"]:

                class_id = obj["class_id"]

                class_images[
                    class_id
                ].add(image_id)

                class_objects[
                    class_id
                ] += 1

        print()
        print(
            "Selected classes:"
        )

        for class_id, class_name in (
            TARGET_CLASSES.items()
        ):

            print(
                f"  {class_name}: "
                f"{len(class_images[class_id]):,} images / "
                f"{class_objects[class_id]:,} objects"
            )

        print()
        print(
            "Split counts:"
        )

        print(
            f"  Trainval: "
            f"{split_counts['trainval']:,}"
        )

        print(
            f"  Test:     "
            f"{split_counts['test']:,}"
        )

        # --------------------------------------------------
        # Extract nested JPEGImages.tar.
        # --------------------------------------------------

        print(
            "\nExtracting JPEGImages.tar..."
        )

        with zipfile.ZipFile(
            ZIP_PATH,
            "r",
        ) as z:

            with z.open(
                IMAGES_MEMBER,
                "r",
            ) as source:

                with images_tar.open(
                    "wb"
                ) as destination:

                    shutil.copyfileobj(
                        source,
                        destination,
                        length=1024 * 1024,
                    )

        # --------------------------------------------------
        # Extract only selected images.
        # --------------------------------------------------

        print(
            "Extracting selected images..."
        )

        found = set()

        with tarfile.open(
            images_tar,
            "r",
        ) as tar:

            for member in tar:

                if not member.isfile():
                    continue

                filename = Path(
                    member.name
                ).name

                if Path(
                    filename
                ).suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                image_id = Path(
                    filename
                ).stem

                if image_id not in selected:
                    continue

                file_obj = tar.extractfile(
                    member
                )

                if file_obj is None:
                    continue

                split = selected[
                    image_id
                ]["split"]

                destination_dir = (
                    images_root
                    / split
                )

                destination_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                destination = (
                    destination_dir
                    / filename
                )

                with destination.open(
                    "wb"
                ) as output:

                    shutil.copyfileobj(
                        file_obj,
                        output,
                    )

                annotation_destination = (
                    annotations_root
                    / split
                    / f"{image_id}.xml"
                )

                annotation_destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                annotation_destination.write_bytes(
                    selected[
                        image_id
                    ]["xml"]
                )

                found.add(
                    image_id
                )

        print(
            f"Images extracted: "
            f"{len(found):,}"
        )

        missing = (
            set(selected)
            - found
        )

        if missing:

            print(
                f"WARNING: Missing images: "
                f"{len(missing):,}"
            )

        # --------------------------------------------------
        # Save a manifest.
        # --------------------------------------------------

        manifest_path = (
            OUTPUT_DIR
            / "manifest.csv"
        )

        with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.writer(f)

            writer.writerow(
                [
                    "image_id",
                    "split",
                    "image_path",
                    "annotation_path",
                    "width",
                    "height",
                    "object_count",
                ]
            )

            for image_id in sorted(
                found
            ):

                meta = selected[
                    image_id
                ]

                writer.writerow(
                    [
                        image_id,
                        meta["split"],
                        str(
                            (
                                images_root
                                / meta["split"]
                                / f"{image_id}.jpg"
                            ).resolve()
                        ),
                        str(
                            (
                                annotations_root
                                / meta["split"]
                                / f"{image_id}.xml"
                            ).resolve()
                        ),
                        meta["width"],
                        meta["height"],
                        len(
                            meta["objects"]
                        ),
                    ]
                )

    # ------------------------------------------------------
    # Save class mapping.
    # ------------------------------------------------------

    classes_path = (
        OUTPUT_DIR
        / "classes.txt"
    )

    with classes_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for index, (
            class_id,
            class_name,
        ) in enumerate(
            TARGET_CLASSES.items()
        ):

            f.write(
                f"{index} {class_name} "
                f"(IP102_ID={class_id})\n"
            )

    print()
    print(
        "=" * 70
    )

    print(
        "IP102 DETECTION SUBSET READY"
    )

    print(
        "=" * 70
    )

    print(
        f"Location: {OUTPUT_DIR}"
    )

    print(
        f"Manifest: {manifest_path}"
    )

    if parse_errors:
        print(
            f"Parse errors skipped: "
            f"{parse_errors}"
        )


if __name__ == "__main__":
    main()
