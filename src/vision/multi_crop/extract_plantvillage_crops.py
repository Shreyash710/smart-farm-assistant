from __future__ import annotations

import csv
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Plant_leaf_diseases_dataset_without_augmentation.zip"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "multi_crop_disease"
)

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# These are the crops we selected.
# Tomato and Rice are intentionally NOT included because
# they already have working models in the project.

SELECTED_CROPS = {
    "Apple": {
        "Apple___Apple_scab",
        "Apple___Black_rot",
        "Apple___Cedar_apple_rust",
        "Apple___healthy",
    },

    "Corn": {
        "Corn___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn___Common_rust",
        "Corn___Northern_Leaf_Blight",
        "Corn___healthy",
    },

    "Grape": {
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape___healthy",
    },

    "Potato": {
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Potato___healthy",
    },

    "Bell_Pepper": {
        "Pepper,_bell___Bacterial_spot",
        "Pepper,_bell___healthy",
    },

    "Strawberry": {
        "Strawberry___Leaf_scorch",
        "Strawberry___healthy",
    },

    "Peach": {
        "Peach___Bacterial_spot",
        "Peach___healthy",
    },

    "Cherry": {
        "Cherry___Powdery_mildew",
        "Cherry___healthy",
    },
}


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


# ============================================================
# HELPERS
# ============================================================

def clean_name(name: str) -> str:
    """
    Convert a dataset class name into a filesystem-safe name.
    """
    replacements = {
        " ": "_",
        ",": "",
        "(": "",
        ")": "",
        "/": "_",
        "\\": "_",
    }

    result = name

    for old, new in replacements.items():
        result = result.replace(old, new)

    return result


def get_crop_from_class(class_name: str) -> str | None:
    """
    Determine which selected crop a dataset class belongs to.
    """
    for crop, classes in SELECTED_CROPS.items():
        if class_name in classes:
            return crop

    return None


def split_items(
    items: list[str],
    rng: random.Random,
) -> tuple[list[str], list[str], list[str]]:
    """
    Split image names into train/validation/test.
    """

    items = list(items)
    rng.shuffle(items)

    total = len(items)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train = items[:train_end]
    val = items[train_end:val_end]
    test = items[val_end:]

    return train, val, test


def safe_extract_member(
    archive: zipfile.ZipFile,
    member: str,
    destination: Path,
) -> None:
    """
    Extract exactly one ZIP member without allowing
    path traversal.
    """

    target = destination / member

    target = target.resolve()
    destination_resolved = destination.resolve()

    if not str(target).startswith(str(destination_resolved)):
        raise RuntimeError(
            f"Unsafe archive path detected: {member}"
        )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with archive.open(member) as source:
        with target.open("wb") as output:
            shutil.copyfileobj(
                source,
                output,
                length=1024 * 1024,
            )


# ============================================================
# MAIN EXTRACTION
# ============================================================

def main() -> None:

    print("=" * 90)
    print("MULTI-CROP PLANT DISEASE DATASET EXTRACTION")
    print("=" * 90)

    print()
    print(f"Project root:")
    print(PROJECT_ROOT)

    print()
    print(f"ZIP:")
    print(ZIP_PATH)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset ZIP not found:\n{ZIP_PATH}"
        )

    print()
    print("Selected crops:")

    for crop, classes in SELECTED_CROPS.items():
        print(
            f"  {crop:15s} "
            f"{len(classes)} classes"
        )

    print()

    # --------------------------------------------------------
    # Remove previous extraction
    # --------------------------------------------------------

    if OUTPUT_ROOT.exists():

        print("Removing previous extraction:")
        print(OUTPUT_ROOT)

        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Open ZIP
    # --------------------------------------------------------

    print()
    print("Opening ZIP archive...")

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as archive:

        members = archive.namelist()

        print(
            f"Archive members: {len(members)}"
        )

        # ----------------------------------------------------
        # Find images belonging to selected classes
        # ----------------------------------------------------

        print()
        print("Scanning archive...")

        selected = defaultdict(list)

        for member in members:

            if not member:
                continue

            path = Path(member)

            if path.suffix not in IMAGE_EXTENSIONS:
                continue

            parts = member.split("/")

            # Expected:
            #
            # Root/
            #   Class/
            #       image.jpg
            #
            if len(parts) < 3:
                continue

            class_name = parts[1]

            crop = get_crop_from_class(
                class_name
            )

            if crop is None:
                continue

            selected[crop].append(
                member
            )

        # ----------------------------------------------------
        # Print source statistics
        # ----------------------------------------------------

        print()
        print("=" * 90)
        print("SOURCE DATASET")
        print("=" * 90)

        total_selected = 0

        for crop in SELECTED_CROPS:

            crop_members = selected.get(
                crop,
                [],
            )

            total_selected += len(
                crop_members
            )

            class_counter = Counter()

            for member in crop_members:

                class_name = member.split("/")[1]

                class_counter[class_name] += 1

            print()
            print(
                f"{crop}: {len(crop_members)} images"
            )

            for class_name, count in sorted(
                class_counter.items()
            ):

                print(
                    f"  {class_name}: {count}"
                )

        print()
        print(
            f"Total selected images: {total_selected}"
        )

        # ----------------------------------------------------
        # Create train/val/test assignments
        # ----------------------------------------------------

        rng = random.Random(
            SEED
        )

        assignments = []

        split_statistics = defaultdict(
            Counter
        )

        for crop in SELECTED_CROPS:

            # Group by disease class.
            by_class = defaultdict(list)

            for member in selected.get(
                crop,
                [],
            ):

                class_name = member.split("/")[1]

                by_class[class_name].append(
                    member
                )

            for class_name, items in by_class.items():

                train, val, test = split_items(
                    items,
                    rng,
                )

                for split_name, split_items_list in [
                    ("train", train),
                    ("val", val),
                    ("test", test),
                ]:

                    for member in split_items_list:

                        assignments.append(
                            (
                                crop,
                                class_name,
                                split_name,
                                member,
                            )
                        )

                        split_statistics[
                            crop
                        ][split_name] += 1

        # ----------------------------------------------------
        # Extract selected images
        # ----------------------------------------------------

        print()
        print("=" * 90)
        print("EXTRACTING SELECTED IMAGES")
        print("=" * 90)

        extracted = 0

        for index, (
            crop,
            class_name,
            split_name,
            member,
        ) in enumerate(
            assignments,
            start=1,
        ):

            clean_class = clean_name(
                class_name
            )

            output_dir = (
                OUTPUT_ROOT
                / crop
                / split_name
                / clean_class
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            source_name = Path(
                member
            ).name

            # Add a unique prefix so files from
            # different source paths cannot collide.
            output_name = (
                f"{extracted:06d}_"
                f"{source_name}"
            )

            output_path = (
                output_dir
                / output_name
            )

            with archive.open(
                member
            ) as source:

                with output_path.open(
                    "wb"
                ) as output:

                    shutil.copyfileobj(
                        source,
                        output,
                        length=1024 * 1024,
                    )

            extracted += 1

            if extracted % 500 == 0:

                print(
                    f"Extracted: "
                    f"{extracted}/{len(assignments)}"
                )

        # ----------------------------------------------------
        # Create manifest
        # ----------------------------------------------------

        manifest_path = (
            OUTPUT_ROOT
            / "manifest.csv"
        )

        print()
        print("Creating manifest...")

        with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(
                file
            )

            writer.writerow(
                [
                    "crop",
                    "class_name",
                    "split",
                    "image_path",
                    "source_member",
                ]
            )

            for (
                crop,
                class_name,
                split_name,
                member,
            ) in assignments:

                clean_class = clean_name(
                    class_name
                )

                relative_path = (
                    Path(crop)
                    / split_name
                    / clean_class
                    / (
                        f"{assignments.index((crop, class_name, split_name, member)):06d}_"
                        f"{Path(member).name}"
                    )
                )

                writer.writerow(
                    [
                        crop,
                        class_name,
                        split_name,
                        str(
                            relative_path
                        ),
                        member,
                    ]
                )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print("MULTI-CROP DATASET READY")
    print("=" * 90)

    print()
    print(
        f"Location: {OUTPUT_ROOT}"
    )

    print(
        f"Manifest: {manifest_path}"
    )

    print()
    print("Split statistics:")

    for crop in SELECTED_CROPS:

        stats = split_statistics[
            crop
        ]

        print(
            f"  {crop:15s} "
            f"train={stats['train']:5d} "
            f"val={stats['val']:5d} "
            f"test={stats['test']:5d} "
            f"total={sum(stats.values()):5d}"
        )

    print()
    print(
        f"Extracted images: {extracted}"
    )

    print()
    print("Dataset structure:")

    print(
        f"""
{OUTPUT_ROOT}
├── Apple
│   ├── train
│   ├── val
│   └── test
├── Corn
├── Grape
├── Potato
├── Bell_Pepper
├── Strawberry
├── Peach
├── Cherry
└── manifest.csv
"""
    )

    print(
        "Training has NOT been started."
    )

    print(
        "Next step: verify this dataset before training."
    )


if __name__ == "__main__":
    main()