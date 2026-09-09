from __future__ import annotations

import io
import random
import re
import shutil
import tarfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[3]

ARCHIVE = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102_yolo"
)


# =========================================================
# IP102 FILES
# =========================================================

CLASSES_FILE = (
    "IP102_v1.1/Classification/classes.txt"
)

IMAGE_TAR_FILE = (
    "IP102_v1.1/Detection/VOC2007/JPEGImages.tar"
)

ANNOTATION_TAR_FILE = (
    "IP102_v1.1/Detection/VOC2007/Annotations.tar"
)

TRAINVAL_FILE = (
    "IP102_v1.1/Detection/VOC2007/"
    "ImageSets/Main/trainval.txt"
)

TEST_FILE = (
    "IP102_v1.1/Detection/VOC2007/"
    "ImageSets/Main/test.txt"
)


# =========================================================
# SELECTED CLASSES
# =========================================================

# Classes with enough representation for a useful
# first shared agricultural pest detector.

SELECTED_CLASS_NAMES = {
    # -----------------------------------------------------
    # Rice
    # -----------------------------------------------------
    "rice leaf roller",
    "paddy stem maggot",
    "asiatic rice borer",
    "yellow rice borer",
    "rice gall midge",
    "Rice Stemfly",
    "brown plant hopper",
    "white backed plant hopper",
    "small brown plant hopper",
    "rice water weevil",

    # -----------------------------------------------------
    # Corn
    # -----------------------------------------------------
    "corn borer",
    "army worm",

    # -----------------------------------------------------
    # Generic agricultural pests
    # -----------------------------------------------------
    "aphids",
    "red spider",
    "longlegged spider mite",
    "Brevipoalpus lewisi McGregor",
}


# =========================================================
# CONFIG
# =========================================================

RANDOM_SEED = 42

# Fraction of the IP102 trainval set used as validation.
VAL_FRACTION = 0.15


# =========================================================
# HELPERS
# =========================================================

def normalize_name(
    value: str,
) -> str:

    return " ".join(
        value.strip().lower().split()
    )


def safe_filename(
    value: str,
) -> str:

    value = (
        value.replace(
            "\\",
            "_",
        )
        .replace(
            "/",
            "_",
        )
        .replace(
            ":",
            "_",
        )
    )

    return value


def load_class_map(
    archive: zipfile.ZipFile,
) -> dict[int, str]:

    text = archive.read(
        CLASSES_FILE
    ).decode(
        "utf-8",
        "ignore",
    )

    result: dict[int, str] = {}

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        parts = line.split(
            maxsplit=1
        )

        if len(parts) != 2:
            continue

        class_id_text, class_name = parts

        if not class_id_text.isdigit():
            continue

        result[
            int(class_id_text)
        ] = class_name.strip()

    return result


def load_split_ids(
    archive: zipfile.ZipFile,
) -> tuple[list[str], list[str]]:

    trainval_text = archive.read(
        TRAINVAL_FILE
    ).decode(
        "utf-8",
        "ignore",
    )

    test_text = archive.read(
        TEST_FILE
    ).decode(
        "utf-8",
        "ignore",
    )

    trainval = [
        line.strip()
        for line in trainval_text.splitlines()
        if line.strip()
    ]

    test = [
        line.strip()
        for line in test_text.splitlines()
        if line.strip()
    ]

    return trainval, test


def make_validation_split(
    trainval_ids: list[str],
) -> tuple[list[str], list[str]]:

    ids = list(
        trainval_ids
    )

    random.Random(
        RANDOM_SEED
    ).shuffle(
        ids
    )

    val_count = max(
        1,
        round(
            len(ids)
            * VAL_FRACTION
        ),
    )

    val_ids = ids[
        :val_count
    ]

    train_ids = ids[
        val_count:
    ]

    return (
        train_ids,
        val_ids,
    )


def parse_annotation(
    xml_bytes: bytes,
    selected_class_ids: set[int],
) -> tuple[
    int,
    int,
    list[tuple[
        int,
        float,
        float,
        float,
        float,
    ]],
]:

    root = ElementTree.fromstring(
        xml_bytes
    )

    size = root.find(
        "size"
    )

    if size is None:
        raise ValueError(
            "Annotation has no <size> section."
        )

    width = int(
        size.findtext(
            "width",
            "0",
        )
    )

    height = int(
        size.findtext(
            "height",
            "0",
        )
    )

    if width <= 0 or height <= 0:

        raise ValueError(
            "Invalid image dimensions."
        )

    objects = []

    for obj in root.findall(
        "object"
    ):

        name_text = obj.findtext(
            "name"
        )

        if name_text is None:
            continue

        name_text = name_text.strip()

        if not name_text.isdigit():
            continue

        class_id = int(
            name_text
        )

        if class_id not in selected_class_ids:
            continue

        bbox = obj.find(
            "bndbox"
        )

        if bbox is None:
            continue

        xmin = float(
            bbox.findtext(
                "xmin",
                "0",
            )
        )

        ymin = float(
            bbox.findtext(
                "ymin",
                "0",
            )
        )

        xmax = float(
            bbox.findtext(
                "xmax",
                "0",
            )
        )

        ymax = float(
            bbox.findtext(
                "ymax",
                "0",
            )
        )

        # Clamp coordinates.
        xmin = max(
            0.0,
            min(
                float(width),
                xmin,
            ),
        )

        ymin = max(
            0.0,
            min(
                float(height),
                ymin,
            ),
        )

        xmax = max(
            0.0,
            min(
                float(width),
                xmax,
            ),
        )

        ymax = max(
            0.0,
            min(
                float(height),
                ymax,
            ),
        )

        if xmax <= xmin:
            continue

        if ymax <= ymin:
            continue

        objects.append(
            (
                class_id,
                xmin,
                ymin,
                xmax,
                ymax,
            )
        )

    return (
        width,
        height,
        objects,
    )


def convert_bbox_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    width: int,
    height: int,
) -> tuple[
    float,
    float,
    float,
    float,
]:

    x_center = (
        (xmin + xmax)
        / 2.0
        / width
    )

    y_center = (
        (ymin + ymax)
        / 2.0
        / height
    )

    box_width = (
        (xmax - xmin)
        / width
    )

    box_height = (
        (ymax - ymin)
        / height
    )

    return (
        x_center,
        y_center,
        box_width,
        box_height,
    )


def write_yolo_label(
    output_path: Path,
    objects: list[
        tuple[
            int,
            float,
            float,
            float,
            float,
        ]
    ],
    class_id_map: dict[int, int],
    width: int,
    height: int,
) -> None:

    lines = []

    for (
        original_class_id,
        xmin,
        ymin,
        xmax,
        ymax,
    ) in objects:

        if (
            original_class_id
            not in class_id_map
        ):
            continue

        yolo_class_id = class_id_map[
            original_class_id
        ]

        (
            x_center,
            y_center,
            box_width,
            box_height,
        ) = convert_bbox_to_yolo(
            xmin,
            ymin,
            xmax,
            ymax,
            width,
            height,
        )

        lines.append(
            f"{yolo_class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

    output_path.write_text(
        "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )


def build_output_dirs() -> None:

    if OUTPUT_DIR.exists():

        print(
            "Removing previous selective "
            "IP102 dataset..."
        )

        shutil.rmtree(
            OUTPUT_DIR
        )

    for split in (
        "train",
        "val",
        "test",
    ):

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
            / "labels"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )


def write_data_yaml(
    names: list[str],
) -> None:

    yaml_lines = [
        "path: "
        + OUTPUT_DIR.as_posix(),

        "train: images/train",

        "val: images/val",

        "test: images/test",

        f"nc: {len(names)}",

        "names:",
    ]

    for index, name in enumerate(
        names
    ):

        yaml_lines.append(
            f"  {index}: "
            f"{name}"
        )

    (
        OUTPUT_DIR
        / "data.yaml"
    ).write_text(
        "\n".join(
            yaml_lines
        )
        + "\n",
        encoding="utf-8",
    )


def copy_member_image(
    image_tar: tarfile.TarFile,
    image_member_map: dict[str, tarfile.TarInfo],
    image_id: str,
    output_path: Path,
) -> bool:

    # IP102 image archive normally stores the files
    # as <image_id>.jpg. We try common variants.
    candidates = [
        image_id,
        f"{image_id}.jpg",
        f"{image_id}.jpeg",
        f"{image_id}.png",
        f"JPEGImages/{image_id}.jpg",
        f"JPEGImages/{image_id}.jpeg",
        f"JPEGImages/{image_id}.png",
    ]

    member = None

    for candidate in candidates:

        if candidate in image_member_map:

            member = image_member_map[
                candidate
            ]

            break

    if member is None:

        return False

    source = image_tar.extractfile(
        member
    )

    if source is None:

        return False

    with source as input_stream:

        with output_path.open(
            "wb"
        ) as output_stream:

            shutil.copyfileobj(
                input_stream,
                output_stream,
            )

    return True


# =========================================================
# MAIN
# =========================================================

def main() -> None:

    if not ARCHIVE.exists():

        raise FileNotFoundError(
            f"IP102 archive not found:\n"
            f"{ARCHIVE}"
        )


    print(
        "=" * 80
    )

    print(
        "IP102 → SELECTIVE YOLO DATASET"
    )

    print(
        "=" * 80
    )

    print(
        f"Archive:\n{ARCHIVE}"
    )


    # -----------------------------------------------------
    # Open ZIP
    # -----------------------------------------------------

    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as archive:

        class_map = load_class_map(
            archive
        )

        trainval_ids, test_ids = (
            load_split_ids(
                archive
            )
        )

        train_ids, val_ids = (
            make_validation_split(
                trainval_ids
            )
        )


        # -------------------------------------------------
        # Match selected class names
        # -------------------------------------------------

        wanted = {
            normalize_name(name)
            for name
            in SELECTED_CLASS_NAMES
        }

        selected_original_ids = []

        for class_id, name in sorted(
            class_map.items()
        ):

            if normalize_name(
                name
            ) in wanted:

                selected_original_ids.append(
                    class_id
                )


        if not selected_original_ids:

            raise RuntimeError(
                "No selected classes found "
                "in IP102."
            )


        print()
        print(
            "SELECTED IP102 CLASSES"
        )

        print(
            "-" * 80
        )


        selected_names = []

        for class_id in selected_original_ids:

            name = class_map[
                class_id
            ]

            selected_names.append(
                name
            )

            print(
                f"{class_id:>3}  "
                f"{name}"
            )


        print()
        print(
            f"Selected classes: "
            f"{len(selected_names)}"
        )


        # -------------------------------------------------
        # Reindex classes for YOLO
        # -------------------------------------------------

        class_id_map = {
            original_id: new_id
            for new_id, original_id
            in enumerate(
                selected_original_ids
            )
        }


        # -------------------------------------------------
        # Prepare output
        # -------------------------------------------------

        build_output_dirs()

        write_data_yaml(
            selected_names
        )


        # -------------------------------------------------
        # Read annotations tar
        # -------------------------------------------------

        print()
        print(
            "Loading annotation archive..."
        )

        annotations_bytes = archive.read(
            ANNOTATION_TAR_FILE
        )


    # =====================================================
    # PARSE ANNOTATIONS
    # =====================================================

    print(
        "Indexing annotations..."
    )

    selected_annotations: dict[
        str,
        tuple[
            int,
            int,
            list[
                tuple[
                    int,
                    float,
                    float,
                    float,
                    float,
                ]
            ],
        ],
    ] = {}

    selected_class_counts = {
        class_map[
            class_id
        ]: 0
        for class_id in selected_original_ids
    }


    with tarfile.open(
        fileobj=io.BytesIO(
            annotations_bytes
        ),
        mode="r",
    ) as annotation_tar:

        for member in annotation_tar:

            if not member.isfile():
                continue

            if not member.name.lower().endswith(
                ".xml"
            ):
                continue

            stream = annotation_tar.extractfile(
                member
            )

            if stream is None:
                continue

            xml_bytes = stream.read()

            try:

                (
                    width,
                    height,
                    objects,
                ) = parse_annotation(
                    xml_bytes,
                    set(
                        selected_original_ids
                    ),
                )

            except Exception:

                continue

            if not objects:
                continue

            match = re.search(
                r"([^/\\]+)\.xml$",
                member.name,
                re.IGNORECASE,
            )

            if not match:
                continue

            image_id = match.group(
                1
            )

            selected_annotations[
                image_id
            ] = (
                width,
                height,
                objects,
            )

            for object_data in objects:

                class_id = object_data[0]

                selected_class_counts[
                    class_map[
                        class_id
                    ]
                ] += 1


    print()
    print(
        f"Usable annotated images: "
        f"{len(selected_annotations)}"
    )


    # =====================================================
    # SPLIT FILTERING
    # =====================================================

    train_ids_set = set(
        train_ids
    )

    val_ids_set = set(
        val_ids
    )

    test_ids_set = set(
        test_ids
    )


    # IP102 IDs occasionally occur with zero-padding
    # differences, so resolve using exact string first
    # and then integer-like normalization.

    annotation_lookup = {}

    for image_id in selected_annotations:

        annotation_lookup[
            image_id
        ] = image_id

        try:

            annotation_lookup[
                str(
                    int(
                        image_id
                    )
                )
            ] = image_id

        except ValueError:

            pass


    def resolve_id(
        image_id: str,
    ) -> str | None:

        if image_id in selected_annotations:

            return image_id

        if image_id in annotation_lookup:

            return annotation_lookup[
                image_id
            ]

        try:

            normalized = str(
                int(
                    image_id
                )
            )

            return annotation_lookup.get(
                normalized
            )

        except ValueError:

            return None


    # =====================================================
    # OPEN IMAGE TAR
    # =====================================================

    print(
        "Loading image archive..."
    )

    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as archive:

        image_tar_bytes = archive.read(
            IMAGE_TAR_FILE
        )


    image_tar_stream = io.BytesIO(
        image_tar_bytes
    )

    with tarfile.open(
        fileobj=image_tar_stream,
        mode="r",
    ) as image_tar:

        print(
            "Indexing image archive..."
        )

        image_member_map = {}

        for member in image_tar:

            if not member.isfile():
                continue

            name = member.name

            image_member_map[
                name
            ] = member

            basename = Path(
                name
            ).name

            image_member_map[
                basename
            ] = member

            stem = Path(
                basename
            ).stem

            image_member_map[
                stem
            ] = member


        print(
            f"Indexed image files: "
            f"{len(image_member_map)}"
        )


        # =================================================
        # EXTRACT SPLIT
        # =================================================

        split_definition = [
            (
                "train",
                train_ids,
            ),

            (
                "val",
                val_ids,
            ),

            (
                "test",
                test_ids,
            ),
        ]


        split_stats = {}

        for split_name, split_ids in (
            split_definition
        ):

            print()
            print(
                "=" * 80
            )

            print(
                f"EXTRACTING {split_name.upper()}"
            )

            print(
                "=" * 80
            )


            output_images = (
                OUTPUT_DIR
                / "images"
                / split_name
            )

            output_labels = (
                OUTPUT_DIR
                / "labels"
                / split_name
            )


            extracted = 0

            missing_images = 0

            missing_annotations = 0


            for index, raw_id in enumerate(
                split_ids,
                start=1,
            ):

                image_id = resolve_id(
                    raw_id
                )

                if image_id is None:

                    missing_annotations += 1

                    continue


                (
                    width,
                    height,
                    objects,
                ) = selected_annotations[
                    image_id
                ]


                # -------------------------------------------------
                # Extract image
                # -------------------------------------------------

                image_output = (
                    output_images
                    / f"{safe_filename(image_id)}.jpg"
                )

                success = copy_member_image(
                    image_tar,
                    image_member_map,
                    image_id,
                    image_output,
                )

                if not success:

                    missing_images += 1

                    continue


                # -------------------------------------------------
                # Label
                # -------------------------------------------------

                label_output = (
                    output_labels
                    / f"{safe_filename(image_id)}.txt"
                )

                write_yolo_label(
                    label_output,
                    objects,
                    class_id_map,
                    width,
                    height,
                )

                extracted += 1


                if (
                    index == 1
                    or index % 500 == 0
                    or index == len(split_ids)
                ):

                    print(
                        f"\rProcessed "
                        f"{index}/{len(split_ids)} "
                        f"| extracted={extracted}",
                        end="",
                    )


            print()

            print(
                f"Extracted: "
                f"{extracted}"
            )

            print(
                f"Missing annotations: "
                f"{missing_annotations}"
            )

            print(
                f"Missing images: "
                f"{missing_images}"
            )


            split_stats[
                split_name
            ] = {
                "requested":
                    len(split_ids),

                "extracted":
                    extracted,

                "missing_annotations":
                    missing_annotations,

                "missing_images":
                    missing_images,
            }


    # =====================================================
    # DATASET METADATA
    # =====================================================

    metadata = {
        "source":
            "IP102 v1.1",

        "archive":
            str(
                ARCHIVE
            ),

        "selected_classes":
            selected_names,

        "selected_original_ids":
            selected_original_ids,

        "class_id_map":
            class_id_map,

        "random_seed":
            RANDOM_SEED,

        "validation_fraction":
            VAL_FRACTION,

        "split_statistics":
            split_stats,

        "selected_object_counts":
            selected_class_counts,
    }


    import json

    (
        OUTPUT_DIR
        / "dataset_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )


    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print()
    print(
        "=" * 80
    )

    print(
        "EXTRACTION COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Dataset:"
    )

    print(
        OUTPUT_DIR
    )

    print()

    for split_name, stats in (
        split_stats.items()
    ):

        print(
            f"{split_name.upper():5s}: "
            f"{stats['extracted']} images"
        )

    print()
    print(
        "Classes:"
    )

    for new_id, name in enumerate(
        selected_names
    ):

        original_id = (
            selected_original_ids[
                new_id
            ]
        )

        count = (
            selected_class_counts[
                name
            ]
        )

        print(
            f"{new_id:>3} "
            f"(IP102 {original_id:>3}) "
            f"{name:40s} "
            f"{count}"
        )

    print()
    print(
        "YOLO config:"
    )

    print(
        OUTPUT_DIR
        / "data.yaml"
    )


if __name__ == "__main__":

    main()