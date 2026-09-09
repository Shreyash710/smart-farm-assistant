from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import (
    DataLoader,
    Dataset,
    WeightedRandomSampler,
)
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ROOT = (
    PROJECT_ROOT
    / "data"
    / "pests"
    / "tomatopest8_v2"
)

CLASSES = [
    "beet_armyworm",
    "fruit_borer",
    "aphid",
    "melon_fruit_fly",
    "thrips",
    "spider_mite",
    "tobacco_cutworm",
    "whitefly",
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASSES)
}

IMAGE_SIZE = 224


class PestV2Dataset(Dataset):

    def __init__(
        self,
        csv_path: Path,
        transform=None,
    ):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        required_columns = {
            "image_path",
            "class",
            "domain",
            "source_split",
        }

        missing = (
            required_columns
            - set(self.df.columns)
        )

        if missing:
            raise ValueError(
                f"Missing columns in {csv_path}: "
                f"{sorted(missing)}"
            )

        unknown_classes = sorted(
            set(self.df["class"])
            - set(CLASSES)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown classes: {unknown_classes}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(
            row["image_path"]
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = CLASS_TO_INDEX[
            row["class"]
        ]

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

    train_dataset = PestV2Dataset(
        ROOT / "train.csv",
        transform=train_transform,
    )

    val_dataset = PestV2Dataset(
        ROOT / "val.csv",
        transform=eval_transform,
    )

    test_dataset = PestV2Dataset(
        ROOT / "test.csv",
        transform=eval_transform,
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
    )


def build_balanced_sampler(
    dataset: PestV2Dataset,
):

    labels = [
        CLASS_TO_INDEX[class_name]
        for class_name in dataset.df["class"]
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
        num_samples=len(weights),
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

    print("===== TOMATO PEST V2 DATASET =====")

    print(
        f"Train:       "
        f"{len(train_loader.dataset)}"
    )

    print(
        f"Validation:  "
        f"{len(val_loader.dataset)}"
    )

    print(
        f"Test:        "
        f"{len(test_loader.dataset)}"
    )

    print("\nTraining domain distribution:")

    print(
        train_loader.dataset.df[
            "domain"
        ].value_counts()
    )

    print("\nTraining class distribution:")

    print(
        train_loader.dataset.df[
            "class"
        ].value_counts()
    )