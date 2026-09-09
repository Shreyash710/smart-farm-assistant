from __future__ import annotations

from pathlib import Path

from vision.crop_registry import (
    CropModels,
    get_crop,
    list_crops,
)


def route_crop(
    crop: str,
) -> CropModels:
    """
    Route a requested crop to its registered
    model bundle.
    """

    return get_crop(crop)


def print_available_crops():
    print(
        "Available crops:"
    )

    for crop in list_crops():
        print(
            f"  - {crop}"
        )


if __name__ == "__main__":

    print_available_crops()

    crop = route_crop(
        "tomato"
    )

    print()
    print(
        "Selected crop:",
        crop.name,
    )