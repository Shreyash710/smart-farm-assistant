from __future__ import annotations

import csv
import random
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Strawberry_12%20dataset.zip"
)


# =========================================================
# OUTPUT DATASETS
# =========================================================

DISEASE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "strawberry_disease"
)

NUTRIENT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "strawberry_nutrient"
)


# =========================================================
# CONFIGURATION
# =========================================================

SEED = 42

TRAIN_RATIO = 0.70

VAL_RATIO = 0.15

TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


# =========================================================
# SOURCE LABEL MAPPINGS
# =========================================================

DISEASE_CLASSES = {
    "ill_anthracnose": "Anthracnose",
    "ill_blight": "Blight",
    "ill_gray_mold": "Gray Mold",
    "ill_insect": "Insect",
    "ill_leaf_spot": "Leaf Spot",
    "ill_powdery_mildew": "Powdery Mildew",
}


NUTRIENT_CLASSES = {
    "fertile_Ca": "Calcium Deficiency",
    "fertile_Fe": "Iron Deficiency",
    "fertile_K_P": "Potassium/Phosphorus Deficiency",
}


# =========================================================
# AUGMENTATION SUFFIXES
# =========================================================

AUGMENTATION_SUFFIXES = (
    "_blur",
    "_bright",
    "_dark",
    "_noise",
    "_occl",
    "_sat",
)


# =========================================================
# HELPERS
# =========================================================

def clean_filename(
    filename: str,
) -> str:
    """
    Remove the augmentation suffix and extension.

    Example:

        fertile_Ca18_blur.jpg
        ->
        fertile_Ca18
    """

    stem = Path(filename).stem

    for suffix in AUGMENTATION_SUFFIXES:

        if stem.lower().endswith(
            suffix.lower()
        ):

            stem = stem[
                : -len(suffix)
            ]

            break

    return stem


def get_source_label(
    stem: str,
) -> str | None:

    if stem.startswith(
        "fertile_Ca"
    ):

        return "fertile_Ca"

    if stem.startswith(
        "fertile_Fe"
    ):

        return "fertile_Fe"

    if stem.startswith(
        "fertile_K_P"
    ):

        return "fertile_K_P"

    if stem.startswith(
        "ill_anthracnose"
    ):

        return "ill_anthracnose"

    if stem.startswith(
        "ill_blight"
    ):

        return "ill_blight"

    if stem.startswith(
        "ill_gray_mold"
    ):

        return "ill_gray_mold"

    if stem.startswith(
        "ill_insect"
    ):

        return "ill_insect"

    if stem.startswith(
        "ill_leaf_spot"
    ):

        return "ill_leaf_spot"

    if stem.startswith(
        "ill_powdery_mildew"
    ):

        return "ill_powdery_mildew"

    return None


def get_source_id(
    stem: str,
    source_label: str,
) -> str:

    value = stem[
        len(source_label):
    ]

    return (
        f"{source_label}"
        f"_{value}"
    )


def collect_original_groups(
    archive_members: list[str],
):
    """
    Collect original images and all their augmentation
    variants into one immutable group.

    Each group contains:
        label
        source_id
        members
    """

    groups = {}

    for member in archive_members:

        path = Path(
            member
        )

        if (
            path.suffix
            not in IMAGE_EXTENSIONS
        ):
            continue

        if (
            ".ipynb_checkpoints"
            in member
        ):
            continue

        if (
            "/images/"
            not in member
        ):
            continue

        filename = path.name

        stem = clean_filename(
            filename
        )

        source_label = get_source_label(
            stem
        )

        if source_label is None:

            # flower/fruit and other non-diagnostic
            # images are intentionally ignored.
            continue

        source_id = get_source_id(
            stem,
            source_label,
        )

        key = (
            source_label,
            source_id,
        )

        if key not in groups:

            groups[key] = {
                "source_label":
                    source_label,

                "source_id":
                    source_id,

                "members":
                    [],
            }

        groups[key][
            "members"
        ].append(
            member
        )

    return groups


def stratified_group_split(
    groups_by_class: dict,
    seed: int,
):
    """
    Split at original-image-group level.

    No augmentation variant can cross a split boundary.
    """

    rng = random.Random(
        seed
    )

    output = {
        "train": [],
        "val": [],
        "test": [],
    }

    for class_label, groups in sorted(
        groups_by_class.items()
    ):

        groups = list(
            groups
        )

        rng.shuffle(
            groups
        )

        total = len(
            groups
        )

        train_count = int(
            total
            * TRAIN_RATIO
        )

        val_count = int(
            total
            * VAL_RATIO
        )

        # Ensure the remaining groups go to test.
        test_count = (
            total
            - train_count
            - val_count
        )

        # Small classes should still receive
        # at least one sample where possible.
        if total >= 3:

            if train_count < 1:
                train_count = 1

            if val_count < 1:
                val_count = 1

            if test_count < 1:

                if (
                    train_count
                    > 1
                ):

                    train_count -= 1

                elif (
                    val_count
                    > 1
                ):

                    val_count -= 1

                test_count = (
                    total
                    - train_count
                    - val_count
                )

        output[
            "train"
        ].extend(
            groups[
                :train_count
            ]
        )

        output[
            "val"
        ].extend(
            groups[
                train_count:
                train_count + val_count
            ]
        )

        output[
            "test"
        ].extend(
            groups[
                train_count + val_count:
            ]
        )

    return output


def prepare_output_directory(
    root: Path,
) -> None:

    if root.exists():

        print(
            f"Removing existing dataset:\n{root}"
        )

        shutil.rmtree(
            root
        )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )


def write_dataset(
    archive: zipfile.ZipFile,
    split_groups: dict,
    root: Path,
    label_map: dict,
    manifest_filename: str,
):
    """
    Extract a classification dataset from grouped
    original-image families.
    """

    manifest_rows = []

    counters = defaultdict(
        int
    )

    copied = 0

    for split in (
        "train",
        "val",
        "test",
    ):

        for group in split_groups[
            split
        ]:

            source_label = group[
                "source_label"
            ]

            class_name = label_map.get(
                source_label
            )

            if class_name is None:

                continue

            output_dir = (
                root
                / split
                / class_name
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            for member in sorted(
                group["members"]
            ):

                filename = Path(
                    member
                ).name

                output_name = (
                    filename
                )

                output_path = (
                    output_dir
                    / output_name
                )

                # Avoid unexpected collisions.
                if output_path.exists():

                    stem = output_path.stem

                    suffix = (
                        output_path.suffix
                    )

                    output_path = (
                        output_dir
                        / (
                            f"{stem}_"
                            f"{group['source_id']}"
                            f"{suffix}"
                        )
                    )

                with archive.open(
                    member
                ) as source:

                    with output_path.open(
                        "wb"
                    ) as target:

                        shutil.copyfileobj(
                            source,
                            target,
                            length=1024 * 1024,
                        )

                copied += 1

                counters[
                    (
                        split,
                        class_name,
                    )
                ] += 1

                manifest_rows.append(
                    {
                        "split":
                            split,

                        "class_name":
                            class_name,

                        "source_label":
                            source_label,

                        "source_id":
                            group[
                                "source_id"
                            ],

                        "filename":
                            output_name,

                        "source_member":
                            member,
                    }
                )

    manifest_path = (
        root
        / manifest_filename
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "split",
            "class_name",
            "source_label",
            "source_id",
            "filename",
            "source_member",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            manifest_rows
        )

    return (
        copied,
        counters,
        manifest_path,
    )


def print_dataset_summary(
    title: str,
    counters,
    label_map: dict,
):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    total = 0

    for split in (
        "train",
        "val",
        "test",
    ):

        print()
        print(
            f"{split.upper()}:"
        )

        split_total = 0

        for class_name in label_map.values():

            count = counters.get(
                (
                    split,
                    class_name,
                ),
                0,
            )

            print(
                f"  {class_name:32s} "
                f"{count:4d}"
            )

            split_total += count
            total += count

        print(
            f"  {'TOTAL':32s} "
            f"{split_total:4d}"
        )

    print()
    print(
        f"TOTAL IMAGES: {total}"
    )


# =========================================================
# MAIN
# =========================================================

def main() -> None:

    print("=" * 80)
    print("STRAWBERRY_12 LEAKAGE-SAFE EXTRACTION")
    print("=" * 80)

    print()
    print(
        f"ZIP:\n{ZIP_PATH}"
    )

    if not ZIP_PATH.exists():

        raise FileNotFoundError(
            f"Dataset ZIP not found:\n{ZIP_PATH}"
        )

    # -----------------------------------------------------
    # Prepare output directories
    # -----------------------------------------------------

    prepare_output_directory(
        DISEASE_ROOT
    )

    prepare_output_directory(
        NUTRIENT_ROOT
    )

    # -----------------------------------------------------
    # Open archive
    # -----------------------------------------------------

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as archive:

        members = archive.namelist()

        print()
        print(
            f"Archive members: "
            f"{len(members)}"
        )

        # -------------------------------------------------
        # Collect diagnostic groups
        # -------------------------------------------------

        groups = collect_original_groups(
            members
        )

        print()
        print(
            "=" * 80
        )
        print(
            "ORIGINAL IMAGE GROUPS"
        )
        print(
            "=" * 80
        )

        grouped_by_class = defaultdict(
            list
        )

        for group in groups.values():

            grouped_by_class[
                group[
                    "source_label"
                ]
            ].append(
                group
            )

        for source_label in sorted(
            grouped_by_class
        ):

            print(
                f"{source_label:24s} "
                f"{len(grouped_by_class[source_label]):4d}"
            )

        print()
        print(
            f"Total original groups: "
            f"{len(groups)}"
        )

        # -------------------------------------------------
        # Verify expected classes
        # -------------------------------------------------

        expected_labels = (
            set(
                DISEASE_CLASSES.keys()
            )
            | set(
                NUTRIENT_CLASSES.keys()
            )
        )

        discovered_labels = set(
            grouped_by_class.keys()
        )

        unexpected = (
            discovered_labels
            - expected_labels
        )

        if unexpected:

            print()
            print(
                "Warning: unexpected diagnostic "
                "labels found:"
            )

            for label in sorted(
                unexpected
            ):

                print(
                    f"  {label}"
                )

        missing = (
            expected_labels
            - discovered_labels
        )

        if missing:

            print()
            print(
                "Warning: expected diagnostic "
                "labels not found:"
            )

            for label in sorted(
                missing
            ):

                print(
                    f"  {label}"
                )

        # -------------------------------------------------
        # Separate disease / nutrient groups
        # -------------------------------------------------

        disease_groups_by_class = {
            source_label: groups_list
            for source_label, groups_list
            in grouped_by_class.items()
            if source_label
            in DISEASE_CLASSES
        }

        nutrient_groups_by_class = {
            source_label: groups_list
            for source_label, groups_list
            in grouped_by_class.items()
            if source_label
            in NUTRIENT_CLASSES
        }

        # -------------------------------------------------
        # Split disease groups
        # -------------------------------------------------

        disease_splits = (
            stratified_group_split(
                disease_groups_by_class,
                SEED,
            )
        )

        # -------------------------------------------------
        # Split nutrient groups
        # -------------------------------------------------

        nutrient_splits = (
            stratified_group_split(
                nutrient_groups_by_class,
                SEED,
            )
        )

        # -------------------------------------------------
        # Extract disease dataset
        # -------------------------------------------------

        (
            disease_copied,
            disease_counters,
            disease_manifest,
        ) = write_dataset(
            archive=archive,
            split_groups=disease_splits,
            root=DISEASE_ROOT,
            label_map=DISEASE_CLASSES,
            manifest_filename="manifest.csv",
        )

        # -------------------------------------------------
        # Extract nutrient dataset
        # -------------------------------------------------

        (
            nutrient_copied,
            nutrient_counters,
            nutrient_manifest,
        ) = write_dataset(
            archive=archive,
            split_groups=nutrient_splits,
            root=NUTRIENT_ROOT,
            label_map=NUTRIENT_CLASSES,
            manifest_filename="manifest.csv",
        )

    # =====================================================
    # SUMMARIES
    # =====================================================

    print_dataset_summary(
        "STRAWBERRY DISEASE DATASET",
        disease_counters,
        DISEASE_CLASSES,
    )

    print_dataset_summary(
        "STRAWBERRY NUTRIENT DATASET",
        nutrient_counters,
        NUTRIENT_CLASSES,
    )

    # =====================================================
    # FINAL VALIDATION
    # =====================================================

    print()
    print("=" * 80)
    print("FINAL DATASET LOCATIONS")
    print("=" * 80)

    print()
    print(
        f"Disease:\n{DISEASE_ROOT}"
    )

    print(
        f"Manifest:\n{disease_manifest}"
    )

    print()
    print(
        f"Nutrient:\n{NUTRIENT_ROOT}"
    )

    print(
        f"Manifest:\n{nutrient_manifest}"
    )

    print()
    print(
        f"Extracted disease images: "
        f"{disease_copied}"
    )

    print(
        f"Extracted nutrient images: "
        f"{nutrient_copied}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Every original image and all of its "
        "augmentation variants remain in the same split."
    )

    print(
        "Flower and fruit images were excluded."
    )

    print(
        "No model training has been started."
    )


if __name__ == "__main__":
    main()