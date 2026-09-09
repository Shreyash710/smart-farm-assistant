from __future__ import annotations

import csv
import hashlib
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Images of Nutrient Deficient Banana Plant Leaves.zip"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "banana_nutrient"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

RAW_FOLDER = "Version-2-RAW Images of Banana leaves deficient in Nutrients"

# Manganese has only 24 raw images, so it is intentionally deferred from the
# first reliable single-label model. The source includes same-leaf images under
# multiple nutrient folders; every cross-label exact duplicate is excluded.
CLASS_MAP = {
    "Boron": "Boron Deficiency",
    "Calcium": "Calcium Deficiency",
    "Healthy": "Healthy",
    "Iron": "Iron Deficiency",
    "Magnesium": "Magnesium Deficiency",
    "Potassium": "Potassium Deficiency",
    "Sulphur": "Sulphur Deficiency",
    "Zinc": "Zinc Deficiency",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def split_items(items: list[dict], rng: random.Random):
    shuffled = list(items)
    rng.shuffle(shuffled)

    train_end = int(len(shuffled) * TRAIN_RATIO)
    val_end = train_end + int(len(shuffled) * VAL_RATIO)

    return (
        shuffled[:train_end],
        shuffled[train_end:val_end],
        shuffled[val_end:],
    )


def sha256_for_member(archive: zipfile.ZipFile, member: str) -> str:
    digest = hashlib.sha256()

    with archive.open(member) as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    print("=" * 80)
    print("BANANA NUTRIENT DATASET EXTRACTION")
    print("=" * 80)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset ZIP not found:\n{ZIP_PATH}")

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing extraction:\n"
            f"{OUTPUT_ROOT}\n"
            "Inspect or remove it deliberately before rerunning this script."
        )

    print(f"ZIP:\n{ZIP_PATH}")
    print(f"Output:\n{OUTPUT_ROOT}")

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        raw_members: list[dict] = []

        for member in archive.namelist():
            path = Path(member)
            parts = path.parts

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            if len(parts) < 4 or parts[-3] != RAW_FOLDER:
                continue

            raw_members.append(
                {
                    "member": member,
                    "source_class": parts[-2],
                }
            )

        if not raw_members:
            raise RuntimeError("No raw Banana images were found in the archive.")

        print(f"Raw source images found: {len(raw_members)}")

        print("Hashing raw images to detect duplicate and multi-label samples...")
        hash_to_items: dict[str, list[dict]] = defaultdict(list)

        for index, item in enumerate(raw_members, start=1):
            item["sha256"] = sha256_for_member(archive, item["member"])
            hash_to_items[item["sha256"]].append(item)

            if index % 500 == 0:
                print(f"Hashed {index}/{len(raw_members)}")

        ambiguous_hashes = {
            digest
            for digest, items in hash_to_items.items()
            if len({item["source_class"] for item in items}) > 1
        }

        selected_by_class: dict[str, list[dict]] = defaultdict(list)
        skipped = Counter()
        seen_class_hashes: set[tuple[str, str]] = set()

        for item in raw_members:
            source_class = item["source_class"]
            digest = item["sha256"]

            if source_class not in CLASS_MAP:
                skipped[f"excluded_source_class:{source_class}"] += 1
                continue

            if digest in ambiguous_hashes:
                skipped["cross_label_exact_duplicate"] += 1
                continue

            class_name = CLASS_MAP[source_class]
            class_hash_key = (class_name, digest)

            if class_hash_key in seen_class_hashes:
                skipped["same_label_exact_duplicate"] += 1
                continue

            seen_class_hashes.add(class_hash_key)
            item["class_name"] = class_name
            selected_by_class[class_name].append(item)

        print()
        print("SOURCE COUNTS AFTER QUALITY FILTERING")
        print("=" * 80)

        for source_class, class_name in CLASS_MAP.items():
            print(
                f"{source_class:12s} -> {class_name:24s} "
                f"{len(selected_by_class[class_name]):4d}"
            )

        print()
        print("Skipped:")
        for reason, count in sorted(skipped.items()):
            print(f"  {reason}: {count}")

        rng = random.Random(SEED)
        assignments: list[dict] = []
        split_counts: dict[str, Counter] = defaultdict(Counter)

        for class_name in CLASS_MAP.values():
            train, val, test = split_items(selected_by_class[class_name], rng)

            for split_name, split_items_list in (
                ("train", train),
                ("val", val),
                ("test", test),
            ):
                for item in split_items_list:
                    assignment = {**item, "split": split_name}
                    assignments.append(assignment)
                    split_counts[class_name][split_name] += 1

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)

        print()
        print("EXTRACTING FILTERED RAW IMAGES")
        print("=" * 80)

        for index, item in enumerate(assignments, start=1):
            output_dir = OUTPUT_ROOT / item["split"] / item["class_name"]
            output_dir.mkdir(parents=True, exist_ok=True)

            output_name = f"{index:05d}_{item['sha256'][:12]}.jpg"
            output_path = output_dir / output_name

            with archive.open(item["member"]) as source:
                with output_path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)

            item["image_path"] = str(output_path.relative_to(OUTPUT_ROOT))

            if index % 500 == 0:
                print(f"Extracted {index}/{len(assignments)}")

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_name",
                "source_class",
                "split",
                "image_path",
                "source_member",
                "sha256",
            ],
        )
        writer.writeheader()

        for item in assignments:
            writer.writerow(
                {
                    "class_name": item["class_name"],
                    "source_class": item["source_class"],
                    "split": item["split"],
                    "image_path": item["image_path"],
                    "source_member": item["member"],
                    "sha256": item["sha256"],
                }
            )

    report_path = OUTPUT_ROOT / "extraction_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["category", "name", "count"])
        writer.writerow(["raw_source", "all_raw_images", len(raw_members)])
        writer.writerow(["quality", "cross_label_duplicate_hashes", len(ambiguous_hashes)])

        for reason, count in sorted(skipped.items()):
            writer.writerow(["skipped", reason, count])

        for class_name in CLASS_MAP.values():
            for split_name in ("train", "val", "test"):
                writer.writerow(
                    ["split", f"{class_name}:{split_name}", split_counts[class_name][split_name]]
                )

    print()
    print("=" * 80)
    print("BANANA NUTRIENT DATASET READY")
    print("=" * 80)
    print(f"Location: {OUTPUT_ROOT}")
    print(f"Manifest: {manifest_path}")
    print(f"Report: {report_path}")
    print()

    for class_name in CLASS_MAP.values():
        counts = split_counts[class_name]
        print(
            f"{class_name:24s} train={counts['train']:4d} "
            f"val={counts['val']:3d} test={counts['test']:3d} "
            f"total={sum(counts.values()):4d}"
        )

    print("\nTraining has NOT been started.")


if __name__ == "__main__":
    main()
