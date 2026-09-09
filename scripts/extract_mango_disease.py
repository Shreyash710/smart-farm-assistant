from pathlib import Path
import zipfile
import hashlib
import random
from collections import defaultdict

ARCHIVE = (
    Path.home()
    / "Downloads"
    / "6  indian Fruit crops Fruit and Leaf Disease Dataset.zip"
)

OUT = Path("data/multi_crop_disease/mango")

CLASSES = [
    "Mango Bacterial Canker",
    "Disease Mango Fruit",
    "Healthy Mango Fruit",
]

SOURCE_NAMES = {
    "Mango Bacterial Canker": "Mango Bacterial Canker",
    "Disease Mango Fruit": "Disease Mango Fruit",
    "Healthy Mango Fruit": "Healthy Mango Fruit",
}

for split in ["train", "val", "test"]:
    for cls in CLASSES:
        (OUT / split / cls).mkdir(
            parents=True,
            exist_ok=True,
        )

with zipfile.ZipFile(ARCHIVE) as z:

    grouped = defaultdict(list)

    for member in z.namelist():

        path = Path(member)

        if path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:
            continue

        cls = None

        for candidate in CLASSES:
            if candidate.lower() in member.lower():
                cls = candidate
                break

        if cls is None:
            continue

        digest = hashlib.md5(
            z.read(member)
        ).hexdigest()

        grouped[(cls, digest)].append(member)

    class_groups = defaultdict(list)

    for (cls, digest), members in grouped.items():
        class_groups[cls].append(members)

    rng = random.Random(42)

    split_map = {}

    for cls in CLASSES:

        groups = class_groups[cls][:]
        rng.shuffle(groups)

        n = len(groups)

        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        split_map[cls] = {
            "train": groups[:n_train],
            "val": groups[n_train:n_train + n_val],
            "test": groups[n_train + n_val:],
        }

        print(
            f"{cls}: "
            f"{n} unique groups"
        )

    print()
    print("Extracting...")

    for cls in CLASSES:

        counters = {
            "train": 0,
            "val": 0,
            "test": 0,
        }

        for split, groups in split_map[cls].items():

            target = OUT / split / cls

            for group in groups:

                # Keep only one physical copy
                # from each duplicate group.
                member = group[0]

                suffix = (
                    Path(member)
                    .suffix
                    .lower()
                )

                output = (
                    target
                    / f"{counters[split]:05d}{suffix}"
                )

                with z.open(member) as src:
                    output.write_bytes(
                        src.read()
                    )

                counters[split] += 1

    print()
    print("MANGO DATASET COMPLETE")

    for split in ["train", "val", "test"]:

        print()
        print(split.upper())

        for cls in CLASSES:

            count = len(
                list(
                    (
                        OUT
                        / split
                        / cls
                    ).glob("*")
                )
            )

            print(
                f"  {cls:28s}: {count}"
            )
