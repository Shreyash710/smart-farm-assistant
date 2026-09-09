from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "tomato" / "splits"
ARTIFACT_DIR = PROJECT_ROOT / "models" / "tomato_v0_1"

IMAGE_SIZE = 224


def get_transforms():
    """
    Training gets augmentation.
    Validation/test use deterministic preprocessing only.
    """

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


def build_datasets():
    train_transform, eval_transform = get_transforms()

    train_dir = SPLIT_DIR / "train"
    val_dir = SPLIT_DIR / "val"
    test_dir = SPLIT_DIR / "test"

    for directory in (train_dir, val_dir, test_dir):
        if not directory.exists():
            raise FileNotFoundError(
                f"Missing dataset directory: {directory}"
            )

    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        val_dir,
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        test_dir,
        transform=eval_transform,
    )

    if train_dataset.classes != val_dataset.classes:
        raise RuntimeError("Train and validation classes do not match.")

    if train_dataset.classes != test_dataset.classes:
        raise RuntimeError("Train and test classes do not match.")

    return train_dataset, val_dataset, test_dataset


def calculate_class_weights(
    train_dataset: datasets.ImageFolder,
) -> torch.Tensor:
    """
    Inverse-frequency class weights.

    The weights are normalized so their mean is approximately 1.
    This makes minority classes contribute more to the loss.
    """

    counts = Counter(train_dataset.targets)

    class_counts = [
        counts[index]
        for index in range(len(train_dataset.classes))
    ]

    counts_tensor = torch.tensor(
        class_counts,
        dtype=torch.float32,
    )

    weights = counts_tensor.sum() / (
        len(class_counts) * counts_tensor
    )

    weights = weights / weights.mean()

    return weights


def save_dataset_metadata(
    train_dataset: datasets.ImageFolder,
    class_weights: torch.Tensor,
) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "classes": train_dataset.classes,
        "num_classes": len(train_dataset.classes),
        "num_training_images": len(train_dataset),
        "class_counts": {
            class_name: int(
                sum(
                    1
                    for target in train_dataset.targets
                    if target == index
                )
            )
            for index, class_name in enumerate(train_dataset.classes)
        },
        "class_weights": {
            class_name: float(class_weights[index])
            for index, class_name
            in enumerate(train_dataset.classes)
        },
    }

    metadata_path = ARTIFACT_DIR / "dataset_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Dataset metadata saved to: {metadata_path}")


def build_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
):
    train_dataset, val_dataset, test_dataset = build_datasets()

    class_weights = calculate_class_weights(train_dataset)

    save_dataset_metadata(
        train_dataset,
        class_weights,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights,
        train_dataset.classes,
    )


if __name__ == "__main__":
    train_loader, val_loader, test_loader, weights, classes = (
        build_dataloaders()
    )

    print("Classes:")
    for index, class_name in enumerate(classes):
        print(f"  {index}: {class_name}")

    print()
    print(f"Train images: {len(train_loader.dataset):,}")
    print(f"Validation images: {len(val_loader.dataset):,}")
    print(f"Test images: {len(test_loader.dataset):,}")

    print()
    print("Class weights:")
    for class_name, weight in zip(classes, weights):
        print(f"  {class_name}: {weight:.4f}")