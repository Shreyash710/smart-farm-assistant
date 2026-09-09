from __future__ import annotations

import io
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(
    __file__
).resolve().parents[3]

ARCHIVE = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

CLASSES_FILE = (
    "IP102_v1.1/Classification/classes.txt"
)

ANNOTATIONS_FILE = (
    "IP102_v1.1/Detection/VOC2007/Annotations.tar"
)


WANTED_CLASSES = {
    # Rice
    "rice leaf roller",
    "rice leaf caterpillar",
    "paddy stem maggot",
    "asiatic rice borer",
    "yellow rice borer",
    "rice gall midge",
    "Rice Stemfly",
    "brown plant hopper",
    "white backed plant hopper",
    "small brown plant hopper",
    "rice water weevil",
    "rice leafhopper",
    "grain spreader thrips",

    # Corn
    "corn borer",
    "army worm",

    # Grape
    "Viteus vitifoliae",
    "Colomerus vitis",
    "Brevipoalpus lewisi McGregor",

    # Generic agricultural pests
    "aphids",
    "Thrips",
    "longlegged spider mite",
    "red spider",
    "Trialeurodes vaporariorum",
}


def load_class_map(
    archive: zipfile.ZipFile,
) -> dict[str, str]:

    text = archive.read(
        CLASSES_FILE
    ).decode(
        "utf-8",
        "ignore",
    )

    result: dict[str, str] = {}

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        parts = line.split(
            maxsplit=1
        )

        if len(parts) != 2:
            continue

        class_id, name = parts

        if class_id.isdigit():

            result[class_id] = name.strip()

    return result


def main() -> None:

    if not ARCHIVE.exists():

        raise FileNotFoundError(
            f"IP102 archive not found: "
            f"{ARCHIVE}"
        )


    print(
        "=" * 80
    )

    print(
        "IP102 SELECTIVE PEST INSPECTION"
    )

    print(
        "=" * 80
    )

    print(
        f"Archive: {ARCHIVE}"
    )


    wanted_normalized = {
        name.strip().lower()
        for name in WANTED_CLASSES
    }


    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as archive:

        class_map = load_class_map(
            archive
        )

        selected_ids = {
            class_id
            for class_id, name
            in class_map.items()
            if name.strip().lower()
            in wanted_normalized
        }


        print()
        print(
            "SELECTED CLASSES"
        )

        print(
            "-" * 80
        )

        for class_id in sorted(
            selected_ids,
            key=int,
        ):

            print(
                f"{class_id:>3}  "
                f"{class_map[class_id]}"
            )


        print()
        print(
            f"Selected class count: "
            f"{len(selected_ids)}"
        )


        annotation_bytes = archive.read(
            ANNOTATIONS_FILE
        )


    print()
    print(
        "READING ANNOTATIONS..."
    )


    counts = Counter()

    image_count = 0

    selected_image_count = 0

    mixed_image_count = 0

    images_with_unselected_objects = 0


    with tarfile.open(
        fileobj=io.BytesIO(
            annotation_bytes
        ),
        mode="r",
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

            text = extracted.read().decode(
                "utf-8",
                "ignore",
            )

            image_count += 1


            class_ids = re.findall(
                r"<name>\s*(\d+)\s*</name>",
                text,
            )

            if not class_ids:
                continue


            selected_here = [
                class_id
                for class_id in class_ids
                if class_id in selected_ids
            ]

            if not selected_here:
                continue


            selected_image_count += 1


            unique_ids = set(
                class_ids
            )

            selected_unique = (
                unique_ids
                &
                selected_ids
            )

            unselected_unique = (
                unique_ids
                -
                selected_ids
            )


            if (
                selected_unique
                and unselected_unique
            ):

                mixed_image_count += 1


            if unselected_unique:

                images_with_unselected_objects += 1


            for class_id in selected_here:

                counts[
                    class_map.get(
                        class_id,
                        f"UNKNOWN_{class_id}",
                    )
                ] += 1


    print()
    print(
        "=" * 80
    )

    print(
        "RESULTS"
    )

    print(
        "=" * 80
    )

    print(
        f"Total annotation files: "
        f"{image_count}"
    )

    print(
        f"Images containing selected pests: "
        f"{selected_image_count}"
    )

    print(
        f"Images containing both selected "
        f"and unselected pests: "
        f"{mixed_image_count}"
    )

    print(
        f"Images with unselected objects: "
        f"{images_with_unselected_objects}"
    )


    print()
    print(
        "SELECTED OBJECT COUNTS"
    )

    print(
        "-" * 80
    )

    for name, count in sorted(
        counts.items()
    ):

        print(
            f"{name:40s} "
            f"{count}"
        )


    print()
    print(
        "Done."
    )


if __name__ == "__main__":

    main()