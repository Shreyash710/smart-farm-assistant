from __future__ import annotations

import shutil
from pathlib import Path

import py7zr


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARCHIVE = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "raw"
    / "Original image of tomato pest.7z"
)

BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
)

PROCESSED_DIR = BASE_DIR / "processed"
TEMP_DIR = BASE_DIR / "_extracted"


CODE_TO_CLASS = {
    "BA": "whitefly",
    "HA": "fruit_borer",
    "MP": "green_peach_aphid",
    "SE": "beet_armyworm",
    "SL": "tobacco_cutworm",
    "TP": "melon_thrips",
    "TU": "spider_mite",
    "ZC": "melon_fruit_fly",
}


def main() -> None:
    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"Archive not found: {ARCHIVE}"
        )

    # Start clean.
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting archive once...")
    
    with py7zr.SevenZipFile(
        ARCHIVE,
        mode="r",
    ) as archive:
        archive.extractall(path=TEMP_DIR)

    source_root = TEMP_DIR / "Original image of tomato pest"

    if not source_root.exists():
        raise RuntimeError(
            f"Expected extracted directory not found: "
            f"{source_root}"
        )

    image_count = 0

    for code, class_name in CODE_TO_CLASS.items():
        source_dir = source_root / code
        destination_dir = PROCESSED_DIR / class_name

        if not source_dir.exists():
            raise RuntimeError(
                f"Missing class directory: {source_dir}"
            )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for image_path in source_dir.iterdir():
            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in {".jpg", ".jpeg", ".png"}
            ):
                shutil.copy2(
                    image_path,
                    destination_dir / image_path.name,
                )
                image_count += 1

        print(
            f"{class_name}: "
            f"{len(list(destination_dir.iterdir()))} images"
        )

    # Delete temporary extraction.
    shutil.rmtree(
        TEMP_DIR,
        ignore_errors=True,
    )

    print()
    print(
        f"Extraction complete: {image_count} images"
    )
    print(
        f"Processed dataset: {PROCESSED_DIR}"
    )


if __name__ == "__main__":
    main()