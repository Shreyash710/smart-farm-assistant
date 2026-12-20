from __future__ import annotations

import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = Path(
    Path.home() / "Downloads" / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

CLASSES_PATH = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102"
    / "raw"
    / "classes.txt"
)


DETECTION_TAR_MEMBER = (
    "IP102_v1.1/Detection/"
    "VOC2007/Annotations.tar"
)


def load_classes() -> dict[int, str]:
    """
    classes.txt is numbered 1..102.
    Detection XML uses IDs that appear to be 0..101,
    so we store both through a zero-based conversion.
    """

    classes = {}

    with CLASSES_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split(
                maxsplit=1
            )

            if len(parts) != 2:
                continue

            one_based_id = int(parts[0])
            class_name = parts[1].strip()

            classes[
                one_based_id - 1
            ] = class_name

    return classes


def parse_xml_safely(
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


def main():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Missing ZIP: {ZIP_PATH}"
        )

    if not CLASSES_PATH.exists():
        raise FileNotFoundError(
            f"Missing classes.txt: {CLASSES_PATH}"
        )

    classes = load_classes()

    annotation_counts = Counter()
    image_counts = Counter()

    total_images = 0
    total_objects = 0

    bad_xml = []

    print(
        "Opening IP102 ZIP..."
    )

    # We copy the nested Annotations.tar to a temporary
    # normal file. This avoids the seek-backwards problem
    # caused by reading a TAR directly from a ZIP stream.
    with tempfile.TemporaryDirectory(
        prefix="ip102_audit_"
    ) as temp_dir:

        temp_dir = Path(temp_dir)

        annotations_tar_path = (
            temp_dir / "Annotations.tar"
        )

        print(
            "Extracting Annotations.tar "
            "to temporary storage..."
        )

        with zipfile.ZipFile(
            ZIP_PATH,
            "r",
        ) as outer_zip:

            with outer_zip.open(
                DETECTION_TAR_MEMBER,
                "r",
            ) as source:

                with annotations_tar_path.open(
                    "wb"
                ) as destination:

                    shutil.copyfileobj(
                        source,
                        destination,
                        length=1024 * 1024,
                    )

        print(
            "Scanning annotation XML files..."
        )

        # Normal random-access TAR mode.
        with tarfile.open(
            annotations_tar_path,
            mode="r",
        ) as annotations_tar:

            for member in annotations_tar:

                if not member.isfile():
                    continue

                if not member.name.lower().endswith(
                    ".xml"
                ):
                    continue

                file_obj = (
                    annotations_tar.extractfile(
                        member
                    )
                )

                if file_obj is None:
                    continue

                xml_bytes = file_obj.read()

                try:
                    root = parse_xml_safely(
                        xml_bytes
                    )

                except Exception as exc:

                    bad_xml.append(
                        (
                            member.name,
                            str(exc),
                        )
                    )

                    continue

                total_images += 1

                image_classes = set()

                for obj in root.findall(
                    "object"
                ):

                    name_node = obj.find(
                        "name"
                    )

                    if name_node is None:
                        continue

                    raw_id = (
                        name_node.text.strip()
                    )

                    try:
                        class_id = int(
                            raw_id
                        )
                    except ValueError:
                        continue

                    annotation_counts[
                        class_id
                    ] += 1

                    image_classes.add(
                        class_id
                    )

                    total_objects += 1

                for class_id in image_classes:

                    image_counts[
                        class_id
                    ] += 1

    print()
    print("=" * 90)
    print("IP102 DETECTION AUDIT")
    print("=" * 90)

    print(
        f"Annotated images: {total_images:,}"
    )

    print(
        f"Total objects:     {total_objects:,}"
    )

    print(
        f"Classes detected:  "
        f"{len(annotation_counts)}"
    )

    print()
    print(
        f"{'ID':>4} | "
        f"{'Class Name':40} | "
        f"{'Objects':>10} | "
        f"{'Images':>8}"
    )

    print("-" * 90)

    for class_id, object_count in sorted(
        annotation_counts.items()
    ):

        class_name = classes.get(
            class_id,
            "UNKNOWN",
        )

        image_count = image_counts[
            class_id
        ]

        print(
            f"{class_id:>4} | "
            f"{class_name[:40]:40} | "
            f"{object_count:10,} | "
            f"{image_count:8,}"
        )

    print()

    if bad_xml:

        print(
            f"XML files that could not be parsed: "
            f"{len(bad_xml)}"
        )

        for filename, error in bad_xml[:20]:

            print(
                f"  {filename}: {error}"
            )

    else:

        print(
            "All annotation XML files parsed successfully."
        )

    print(
        "\nTemporary annotation archive "
        "was automatically removed."
    )


if __name__ == "__main__":
    main()
