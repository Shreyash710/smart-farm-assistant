from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = PROJECT_ROOT / "data" / "tomato" / "raw" / "data.zip"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tomato" / "processed"


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ZIP_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        members = [
            member
            for member in zf.namelist()
            if member.startswith("raw/color/Tomato___")
            and member.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"Found {len(members):,} tomato images.")

        for index, member in enumerate(members, start=1):
            parts = member.split("/")
            class_name = parts[2]
            filename = parts[-1]

            class_dir = OUTPUT_DIR / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            destination = class_dir / filename

            with zf.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)

            if index % 500 == 0 or index == len(members):
                print(f"Extracted {index:,}/{len(members):,}")

    print(f"\nDone.")
    print(f"Dataset location: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()