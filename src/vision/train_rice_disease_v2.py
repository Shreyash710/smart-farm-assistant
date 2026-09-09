from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V3_Small_Weights
from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "rice"
    / "disease_split"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "rice_disease_v0_2"
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "best_model.pth"
)

HISTORY_PATH = (
    MODEL_DIR
    / "training_history.json"
)

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5

CLASSES = [
    "Healthy",
    "Insect",
    "Leaf Scald",
    "Rice Blast",
    "Rice Leaffolder",
    "Rice Stripes",
    "Rice Tungro",
]

# Exact weights calculated from your training set.
CLASS_WEIGHTS = [
    0.6513,  # Healthy
    1.4023,  # Insect
    0.9349,  # Leaf Scald
    0.5644,  # Rice Blast
    1.5980,  # Rice Leaffolder
    1.4777,  # Rice Stripes
    1.6459,  # Rice Tungro
]


def get_device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def build_model(
    num_classes: int,
):
    model = models.mobilenet_v3_small(
        weights=MobileNet_V3_Small_Weights.DEFAULT
    )

    in_features = (
        model.classifier[-1].in_features
    )

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


def make_transforms():

    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomVerticalFlip(
            p=0.2
        ),

        transforms.RandomRotation(
            degrees=15
        ),

        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
        ),

        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.03,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ])

    return (
        train_transform,
        eval_transform,
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    training: bool,
):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    targets_all = []
    predictions_all = []

    for images, targets in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                targets,
            )

            if training:
                loss.backward()

                optimizer.step()

        predictions = outputs.argmax(
            dim=1
        )

        batch_size = (
            targets.size(0)
        )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_correct += (
            predictions == targets
        ).sum().item()

        total += batch_size

        targets_all.extend(
            targets.detach()
            .cpu()
            .tolist()
        )

        predictions_all.extend(
            predictions.detach()
            .cpu()
            .tolist()
        )

    loss = (
        total_loss / total
    )

    accuracy = (
        total_correct / total
    )

    macro_f1 = f1_score(
        targets_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )

    return (
        loss,
        accuracy,
        macro_f1,
    )


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    train_transform, eval_transform = (
        make_transforms()
    )

    train_dataset = datasets.ImageFolder(
        DATASET_ROOT / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        DATASET_ROOT / "val",
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        DATASET_ROOT / "test",
        transform=eval_transform,
    )

    print()
    print(
        "Dataset sizes:"
    )

    print(
        f"Train:      {len(train_dataset)}"
    )

    print(
        f"Validation: {len(val_dataset)}"
    )

    print(
        f"Test:       {len(test_dataset)}"
    )

    print()
    print(
        "Classes:"
    )

    print(
        train_dataset.class_to_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    model = build_model(
        num_classes=len(CLASSES)
    ).to(device)

    weights = torch.tensor(
        CLASS_WEIGHTS,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_val_f1 = -1.0
    no_improvement = 0

    history = []

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print()
        print("=" * 70)

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            "=" * 70
        )

        train_loss, train_acc, train_f1 = (
            run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                True,
            )
        )

        val_loss, val_acc, val_f1 = (
            run_epoch(
                model,
                val_loader,
                criterion,
                None,
                device,
                False,
            )
        )

        scheduler.step(
            val_f1
        )

        lr = optimizer.param_groups[
            0
        ]["lr"]

        print(
            f"Train: "
            f"loss={train_loss:.4f} "
            f"acc={train_acc:.4f} "
            f"F1={train_f1:.4f}"
        )

        print(
            f"Validation: "
            f"loss={val_loss:.4f} "
            f"acc={val_acc:.4f} "
            f"F1={val_f1:.4f}"
        )

        print(
            f"Learning rate: {lr}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": lr,
        })

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            no_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "image_size": IMAGE_SIZE,
                    "class_weights": CLASS_WEIGHTS,
                    "best_val_f1": best_val_f1,
                },
                BEST_MODEL_PATH,
            )

            print(
                f"Saved best Rice v0.2 → "
                f"{BEST_MODEL_PATH}"
            )

        else:

            no_improvement += 1

            print(
                f"No improvement "
                f"({no_improvement}/{PATIENCE})"
            )

            if no_improvement >= PATIENCE:

                print(
                    "\nEarly stopping triggered."
                )

                break

    HISTORY_PATH.write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Final untouched test
    # --------------------------------------------------

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    test_loss, test_acc, test_f1 = (
        run_epoch(
            model,
            test_loader,
            criterion,
            None,
            device,
            False,
        )
    )

    print()
    print("=" * 70)

    print(
        "FINAL RICE DISEASE v0.2 TEST"
    )

    print(
        "=" * 70
    )

    print(
        f"Test loss:     {test_loss:.4f}"
    )

    print(
        f"Test accuracy: {test_acc:.4f}"
    )

    print(
        f"Test macro-F1: {test_f1:.4f}"
    )

    print()
    print(
        "Baseline v0.1:"
    )

    print(
        "Accuracy: 0.7637"
    )

    print(
        "Macro-F1: 0.7465"
    )

    print()
    print(
        f"History saved → {HISTORY_PATH}"
    )


if __name__ == "__main__":
    main()