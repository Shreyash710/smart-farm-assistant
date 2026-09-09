from __future__ import annotations

import shutil
import tarfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARCHIVE = (
    Path(r"C:\Users\shrey\Downloads\ip102_v1.1-002.tar")
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "ip102"
    / "selected"
)

# IP102 class IDs that we can reasonably align
# with broad pest categories in Tomato Pest 8.
TARGET_CLASSES = {
    25: "green_peach_aphid",
    55: "melon_thrips",
    72: "whitefly",
}

SPLITS = [
    "train",
    "val",
    "test",
]


def read_split(
    tar: tarfile.TarFile,
    split_name: str,
):
    member_name = (
        f"ip102_v1.1/{split_name}.txt"
    )

    member = tar.getmember(member_name)

    file_obj = tar.extractfile(member)

    if file_obj is None:
        raise RuntimeError(
            f"Could not read {member_name}"
        )

    entries = []

    for line in file_obj.read().decode(
        "utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        filename, class_id = line.split()

        entries.append(
            (
                filename,
                int(class_id),
            )
        )

    return entries


def main():

    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"IP102 archive not found: {ARCHIVE}"
        )

    if OUTPUT_DIR.exists():
        print(
            f"Removing old selected dataset: "
            f"{OUTPUT_DIR}"
        )
        shutil.rmtree(OUTPUT_DIR)

    for class_name in TARGET_CLASSES.values():

        for split in SPLITS:

            (
                OUTPUT_DIR
                / split
                / class_name
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    counts = {
        split: {
            class_name: 0
            for class_name in TARGET_CLASSES.values()
        }
        for split in SPLITS
    }

    print(
        "Opening IP102 archive..."
    )

    with tarfile.open(
        ARCHIVE,
        mode="r",
    ) as tar:

        for split in SPLITS:

            print(
                f"\nProcessing {split}..."
            )

            entries = read_split(
                tar,
                split,
            )

            for filename, class_id in entries:

                if class_id not in TARGET_CLASSES:
                    continue

                class_name = TARGET_CLASSES[
                    class_id
                ]

                source_member = (
                    f"ip102_v1.1/images/"
                    f"{filename}"
                )

                try:
                    member = tar.getmember(
                        source_member
                    )

                    extracted = tar.extractfile(
                        member
                    )

                    if extracted is None:
                        continue

                    destination = (
                        OUTPUT_DIR
                        / split
                        / class_name
                        / filename
                    )

                    with destination.open(
                        "wb"
                    ) as output_file:
                        shutil.copyfileobj(
                            extracted,
                            output_file,
                        )

                    counts[split][class_name] += 1

                except KeyError:
                    print(
                        f"Missing image: "
                        f"{source_member}"
                    )

            print(
                f"{split} complete."
            )

    print("\n===== IP102 SELECTED DATA =====")

    total = 0

    for split in SPLITS:

        print(f"\n{split}:")

        for class_name in TARGET_CLASSES.values():

            count = counts[split][class_name]

            print(
                f"  {class_name}: {count}"
            )

            total += count

    print(
        f"\nTotal extracted: {total}"
    )

    print(
        f"Dataset saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()