from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import (
    MobileNet_V3_Small_Weights,
)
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
    / "rice_disease_v0_1"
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
EPOCHS = 15
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 4

CLASSES = [
    "Healthy",
    "Insect",
    "Leaf Scald",
    "Rice Blast",
    "Rice Leaffolder",
    "Rice Stripes",
    "Rice Tungro",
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
    weights = (
        MobileNet_V3_Small_Weights.DEFAULT
    )

    model = models.mobilenet_v3_small(
        weights=weights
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
        transforms.RandomRotation(
            degrees=10
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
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

    all_targets = []
    all_predictions = []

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
            predictions
            == targets
        ).sum().item()

        total += batch_size

        all_targets.extend(
            targets.detach()
            .cpu()
            .tolist()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .tolist()
        )

    avg_loss = (
        total_loss / total
    )

    accuracy = (
        total_correct / total
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return (
        avg_loss,
        accuracy,
        macro_f1,
    )


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_dir = (
        DATASET_ROOT
        / "train"
    )

    val_dir = (
        DATASET_ROOT
        / "val"
    )

    test_dir = (
        DATASET_ROOT
        / "test"
    )

    for directory in [
        train_dir,
        val_dir,
        test_dir,
    ]:
        if not directory.exists():
            raise FileNotFoundError(
                f"Missing dataset directory:\n"
                f"{directory}"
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

    train_dataset = (
        datasets.ImageFolder(
            train_dir,
            transform=train_transform,
        )
    )

    val_dataset = (
        datasets.ImageFolder(
            val_dir,
            transform=eval_transform,
        )
    )

    test_dataset = (
        datasets.ImageFolder(
            test_dir,
            transform=eval_transform,
        )
    )

    print()
    print(
        "Dataset sizes:"
    )

    print(
        f"Train: {len(train_dataset)}"
    )

    print(
        f"Validation: {len(val_dataset)}"
    )

    print(
        f"Test: {len(test_dataset)}"
    )

    print()
    print(
        "Detected classes:"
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
        num_classes=len(
            CLASSES
        )
    )

    model = model.to(
        device
    )

    criterion = nn.CrossEntropyLoss()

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
    epochs_without_improvement = 0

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
        print("=" * 70)

        train_loss, train_acc, train_f1 = (
            run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                training=True,
            )
        )

        val_loss, val_acc, val_f1 = (
            run_epoch(
                model,
                val_loader,
                criterion,
                optimizer=None,
                device=device,
                training=False,
            )
        )

        scheduler.step(
            val_f1
        )

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        print(
            f"Train: loss={train_loss:.4f} "
            f"acc={train_acc:.4f} "
            f"F1={train_f1:.4f}"
        )

        print(
            f"Validation: loss={val_loss:.4f} "
            f"acc={val_acc:.4f} "
            f"F1={val_f1:.4f}"
        )

        print(
            f"Learning rate: {current_lr}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr,
        })

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "best_val_f1": best_val_f1,
            }

            torch.save(
                checkpoint,
                BEST_MODEL_PATH,
            )

            print(
                f"Saved best Rice disease model → "
                f"{BEST_MODEL_PATH}"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"No validation improvement "
                f"({epochs_without_improvement}/{PATIENCE})"
            )

            if (
                epochs_without_improvement
                >= PATIENCE
            ):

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

    # ------------------------------------------------------
    # Load best checkpoint before test evaluation.
    # ------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL RICE DISEASE TEST")
    print("=" * 70)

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
            optimizer=None,
            device=device,
            training=False,
        )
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
        f"Training history saved → "
        f"{HISTORY_PATH}"
    )


if __name__ == "__main__":
    main()