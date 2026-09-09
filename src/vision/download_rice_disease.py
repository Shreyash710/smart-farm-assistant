from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "disease"
)

DATASET_NAME = (
    "Project-AgML/"
    "rice_disease_classification_bangladesh"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Downloading Rice disease raw dataset..."
    )

    dataset = load_dataset(
        DATASET_NAME,
        "raw",
    )

    split = dataset["train"]

    print()
    print(
        f"Images downloaded: {len(split)}"
    )

    print(
        f"Features: {split.features}"
    )

    # Print class labels.
    label_feature = split.features[
        "label"
    ]

    print()
    print(
        "Classes:"
    )

    for index, name in enumerate(
        label_feature.names
    ):
        print(
            f"{index}: {name}"
        )

    # Save images using class folders.
    counts = {}

    for index, row in enumerate(
        split
    ):

        image = row["image"]
        label_id = row["label"]

        class_name = (
            label_feature
            .int2str(label_id)
        )

        class_dir = (
            OUTPUT_DIR
            / class_name
        )

        class_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            class_dir
            / f"rice_{index:05d}.jpg"
        )

        image.convert(
            "RGB"
        ).save(
            output_path,
            quality=95,
        )

        counts[class_name] = (
            counts.get(
                class_name,
                0,
            )
            + 1
        )

    print()
    print(
        "Class counts:"
    )

    for class_name, count in sorted(
        counts.items()
    ):
        print(
            f"  {class_name}: {count}"
        )

    print()
    print(
        f"Dataset saved to:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()