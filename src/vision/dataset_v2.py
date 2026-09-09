from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "data" / "tomato" / "v2"

IMAGE_SIZE = 224

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


class ManifestDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        transform=None,
    ):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        unknown_classes = sorted(
            set(self.df["class"]) - set(CLASS_NAMES)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown classes in {csv_path}: "
                f"{unknown_classes}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image_path = Path(row["image_path"])
        label_name = row["class"]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = CLASS_TO_INDEX[label_name]

        return (
            image,
            label,
        )


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.03,
        ),
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.80, 1.0),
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

    train_dataset = ManifestDataset(
        V2_DIR / "train.csv",
        transform=train_transform,
    )

    pv_val_dataset = ManifestDataset(
        V2_DIR / "pv_val.csv",
        transform=eval_transform,
    )

    field_val_dataset = ManifestDataset(
        V2_DIR / "field_val.csv",
        transform=eval_transform,
    )

    field_test_dataset = ManifestDataset(
        V2_DIR / "field_test.csv",
        transform=eval_transform,
    )

    return (
        train_dataset,
        pv_val_dataset,
        field_val_dataset,
        field_test_dataset,
    )


def build_balanced_sampler(
    dataset: ManifestDataset,
    field_boost: float = 3.0,
):
    """
    Give minority classes greater sampling probability.

    Additionally boost Tomato-Village training examples so
    field-domain images aren't drowned out by PlantVillage.
    """

    df = dataset.df.copy()

    class_counts = (
        df["class"]
        .value_counts()
        .to_dict()
    )

    weights = []

    for _, row in df.iterrows():
        class_name = row["class"]

        class_weight = (
            len(df)
            / (
                len(class_counts)
                * class_counts[class_name]
            )
        )

        domain_weight = (
            field_boost
            if row["domain"] == "tomatovillage"
            else 1.0
        )

        weights.append(
            class_weight * domain_weight
        )

    weights_tensor = torch.tensor(
        weights,
        dtype=torch.double,
    )

    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(weights_tensor),
        replacement=True,
    )

    return sampler


def build_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
    field_boost: float = 3.0,
):
    (
        train_dataset,
        pv_val_dataset,
        field_val_dataset,
        field_test_dataset,
    ) = build_datasets()

    sampler = build_balanced_sampler(
        train_dataset,
        field_boost=field_boost,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    pv_val_loader = DataLoader(
        pv_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    field_val_loader = DataLoader(
        field_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    field_test_loader = DataLoader(
        field_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        pv_val_loader,
        field_val_loader,
        field_test_loader,
    )


if __name__ == "__main__":
    loaders = build_dataloaders()

    (
        train_loader,
        pv_val_loader,
        field_val_loader,
        field_test_loader,
    ) = loaders

    print("===== V2 DATASET =====")
    print(
        f"Training:        {len(train_loader.dataset):,}"
    )
    print(
        f"PV validation:   {len(pv_val_loader.dataset):,}"
    )
    print(
        f"Field validation:{len(field_val_loader.dataset):,}"
    )
    print(
        f"Field test:      {len(field_test_loader.dataset):,}"
    )

    print("\nTraining domain distribution:")

    print(
        train_loader.dataset.df[
            "domain"
        ].value_counts()
    )

    print("\nClass distribution:")

    print(
        train_loader.dataset.df[
            "class"
        ].value_counts()
    )