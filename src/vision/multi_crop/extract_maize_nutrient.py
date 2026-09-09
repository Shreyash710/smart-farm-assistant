from __future__ import annotations

import csv
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Maize Nutrient Deficiency Dataset.zip"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "maize_nutrient"
)

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# Source folder name -> clean model class name
CLASS_MAP = {
    "Helathy": "Healthy",
    "Magnessium": "Magnesium Deficiency",
    "Nitrogen": "Nitrogen Deficiency",
    "Phosphorous": "Phosphorus Deficiency",
    "Pottasium": "Potassium Deficiency",
}


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


def split_items(
    items: list[str],
    rng: random.Random,
):
    items = list(items)
    rng.shuffle(items)

    total = len(items)

    train_end = int(
        total * TRAIN_RATIO
    )

    val_end = (
        train_end
        + int(total * VAL_RATIO)
    )

    train = items[:train_end]
    val = items[train_end:val_end]
    test = items[val_end:]

    return train, val, test


def clean_class_name(
    source_class: str,
) -> str:
    if source_class not in CLASS_MAP:
        raise ValueError(
            f"Unknown source class: {source_class}"
        )

    return CLASS_MAP[source_class]


def main():

    print("=" * 80)
    print("MAIZE NUTRIENT DATASET EXTRACTION")
    print("=" * 80)

    print()
    print(
        f"Project root:\n{PROJECT_ROOT}"
    )

    print()
    print(
        f"ZIP:\n{ZIP_PATH}"
    )

    if not ZIP_PATH.exists():

        raise FileNotFoundError(
            f"Dataset ZIP not found:\n{ZIP_PATH}"
        )

    if OUTPUT_ROOT.exists():

        print()
        print(
            "Removing previous extraction:"
        )

        print(
            OUTPUT_ROOT
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "Opening ZIP..."
    )

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as archive:

        members = archive.namelist()

        print(
            f"Archive members: {len(members)}"
        )

        # --------------------------------------------------
        # Find images
        # --------------------------------------------------

        by_class = defaultdict(list)

        for member in members:

            path = Path(
                member
            )

            if path.suffix not in IMAGE_EXTENSIONS:
                continue

            parts = member.split("/")

            # Expected:
            #
            # root/root/class/image.jpg
            #
            if len(parts) < 4:
                continue

            source_class = parts[-2]

            if source_class not in CLASS_MAP:
                continue

            by_class[
                source_class
            ].append(member)

        # --------------------------------------------------
        # Show source counts
        # --------------------------------------------------

        print()
        print("=" * 80)
        print("SOURCE COUNTS")
        print("=" * 80)

        total = 0

        for source_class in CLASS_MAP:

            count = len(
                by_class.get(
                    source_class,
                    [],
                )
            )

            total += count

            print(
                f"{source_class:15s}"
                f" -> "
                f"{CLASS_MAP[source_class]:25s}"
                f" {count:4d}"
            )

        print()
        print(
            f"Total images: {total}"
        )

        # --------------------------------------------------
        # Split
        # --------------------------------------------------

        rng = random.Random(
            SEED
        )

        assignments = []

        split_counts = defaultdict(
            Counter
        )

        for source_class in CLASS_MAP:

            items = by_class.get(
                source_class,
                [],
            )

            train, val, test = split_items(
                items,
                rng,
            )

            clean_class = clean_class_name(
                source_class
            )

            for split_name, split_items_list in [
                ("train", train),
                ("val", val),
                ("test", test),
            ]:

                for member in split_items_list:

                    assignments.append(
                        {
                            "source_class":
                                source_class,

                            "class_name":
                                clean_class,

                            "split":
                                split_name,

                            "member":
                                member,
                        }
                    )

                    split_counts[
                        clean_class
                    ][
                        split_name
                    ] += 1

        # --------------------------------------------------
        # Extract
        # --------------------------------------------------

        print()
        print("=" * 80)
        print("EXTRACTING")
        print("=" * 80)

        for index, item in enumerate(
            assignments,
            start=1,
        ):

            clean_class = item[
                "class_name"
            ]

            split_name = item[
                "split"
            ]

            member = item[
                "member"
            ]

            output_dir = (
                OUTPUT_ROOT
                / split_name
                / clean_class
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            original_name = Path(
                member
            ).name

            output_name = (
                f"{index:04d}_"
                f"{original_name}"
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
                ) as target:

                    shutil.copyfileobj(
                        source,
                        target,
                        length=1024 * 1024,
                    )

            if index % 50 == 0:

                print(
                    f"Extracted "
                    f"{index}/{len(assignments)}"
                )

        # --------------------------------------------------
        # Manifest
        # --------------------------------------------------

        manifest_path = (
            OUTPUT_ROOT
            / "manifest.csv"
        )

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
                    "class_name",
                    "source_class",
                    "split",
                    "image_path",
                    "source_member",
                ]
            )

            for item in assignments:

                clean_class = item[
                    "class_name"
                ]

                split_name = item[
                    "split"
                ]

                member = item[
                    "member"
                ]

                original_name = Path(
                    member
                ).name

                # Locate extracted file deterministically
                matches = list(
                    (
                        OUTPUT_ROOT
                        / split_name
                        / clean_class
                    ).glob(
                        f"*_{original_name}"
                    )
                )

                if not matches:

                    raise RuntimeError(
                        "Extracted file not found "
                        f"for {member}"
                    )

                relative_path = matches[0].relative_to(
                    OUTPUT_ROOT
                )

                writer.writerow(
                    [
                        clean_class,
                        item[
                            "source_class"
                        ],
                        split_name,
                        str(
                            relative_path
                        ),
                        member,
                    ]
                )

    # ------------------------------------------------------
    # Final report
    # ------------------------------------------------------

    print()
    print("=" * 80)
    print("MAIZE NUTRIENT DATASET READY")
    print("=" * 80)

    print()
    print(
        f"Location:\n{OUTPUT_ROOT}"
    )

    print()
    print(
        f"Manifest:\n{manifest_path}"
    )

    print()
    print("Final split counts:")

    for class_name in CLASS_MAP.values():

        counts = split_counts[
            class_name
        ]

        print(
            f"{class_name:25s}"
            f" train={counts['train']:3d}"
            f" val={counts['val']:3d}"
            f" test={counts['test']:3d}"
            f" total={sum(counts.values()):3d}"
        )

    print()
    print(
        "Training has NOT been started."
    )


if __name__ == "__main__":
    main()