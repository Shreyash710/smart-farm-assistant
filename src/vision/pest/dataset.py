from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8"
    / "splits"
)

CLASSES = [
    "beet_armyworm",
    "fruit_borer",
    "green_peach_aphid",
    "melon_fruit_fly",
    "melon_thrips",
    "spider_mite",
    "tobacco_cutworm",
    "whitefly",
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASSES)
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

IMAGE_SIZE = 224


class PestDataset(Dataset):

    def __init__(
        self,
        split: str,
        transform=None,
    ):
        self.split = split
        self.transform = transform
        self.samples = []

        split_dir = ROOT / split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing split directory: {split_dir}"
            )

        for class_name in CLASSES:

            class_dir = split_dir / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Missing class directory: {class_dir}"
                )

            for image_path in sorted(
                class_dir.rglob("*")
            ):
                if (
                    image_path.is_file()
                    and image_path.suffix.lower()
                    in IMAGE_EXTENSIONS
                ):
                    self.samples.append(
                        (
                            image_path,
                            CLASS_TO_INDEX[class_name],
                        )
                    )

        if not self.samples:
            raise RuntimeError(
                f"No images found in {split_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms():

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.70, 1.0),
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.25,
            hue=0.03,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


def build_datasets():

    train_transform, eval_transform = (
        get_transforms()
    )

    train_dataset = PestDataset(
        "train",
        transform=train_transform,
    )

    val_dataset = PestDataset(
        "val",
        transform=eval_transform,
    )

    test_dataset = PestDataset(
        "test",
        transform=eval_transform,
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
    )


def build_balanced_sampler(
    dataset: PestDataset,
):

    labels = [
        label
        for _, label in dataset.samples
    ]

    counts = Counter(labels)

    weights = [
        1.0 / counts[label]
        for label in labels
    ]

    return WeightedRandomSampler(
        weights=torch.tensor(
            weights,
            dtype=torch.double,
        ),
        num_samples=len(labels),
        replacement=True,
    )


def build_dataloaders(
    batch_size: int = 16,
    num_workers: int = 0,
):

    (
        train_dataset,
        val_dataset,
        test_dataset,
    ) = build_datasets()

    sampler = build_balanced_sampler(
        train_dataset
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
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
    )


if __name__ == "__main__":

    (
        train_loader,
        val_loader,
        test_loader,
    ) = build_dataloaders()

    print("===== TOMATO PEST DATASET =====")

    print(
        f"Train: {len(train_loader.dataset)}"
    )

    print(
        f"Validation: {len(val_loader.dataset)}"
    )

    print(
        f"Test: {len(test_loader.dataset)}"
    )

    print("\nClasses:")

    for index, name in enumerate(CLASSES):
        print(
            f"{index}: {name}"
        )

    print("\nTraining counts:")

    counts = Counter(
        label
        for _, label in train_loader.dataset.samples
    )

    for index, name in enumerate(CLASSES):
        print(
            f"{name}: {counts[index]}"
        )