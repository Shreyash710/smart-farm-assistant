from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn, optim

from vision.pest.dataset_v2 import (
    build_dataloaders,
)
from vision.pest.model import (
    build_model,
    get_device,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "tomato_pest_v0_2"
)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 2e-4
PATIENCE = 6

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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model,
    loader,
    device,
    loss_fn,
):
    model.eval()

    running_loss = 0.0
    targets_all = []
    predictions_all = []

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            outputs = model(images)

            loss = loss_fn(
                outputs,
                targets,
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            targets_all.extend(
                targets.cpu()
                .numpy()
                .tolist()
            )

            predictions_all.extend(
                predictions.cpu()
                .numpy()
                .tolist()
            )

    loss = (
        running_loss
        / len(loader.dataset)
    )

    accuracy = accuracy_score(
        targets_all,
        predictions_all,
    )

    macro_f1 = f1_score(
        targets_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )

    return loss, accuracy, macro_f1


def main():

    set_seed(SEED)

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
            torch.cuda.get_device_name(0),
        )

    (
        train_loader,
        val_loader,
        test_loader,
    ) = build_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
    )

    model = build_model(
        num_classes=len(CLASSES),
        pretrained=True,
    )

    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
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

        model.train()

        running_loss = 0.0
        train_targets = []
        train_predictions = []

        for images, targets in train_loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(images)

            loss = loss_fn(
                outputs,
                targets,
            )

            loss.backward()
            optimizer.step()

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            train_targets.extend(
                targets.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            train_predictions.extend(
                predictions.detach()
                .cpu()
                .numpy()
                .tolist()
            )

        train_loss = (
            running_loss
            / len(train_loader.dataset)
        )

        train_accuracy = accuracy_score(
            train_targets,
            train_predictions,
        )

        val_loss, val_accuracy, val_f1 = evaluate(
            model,
            val_loader,
            device,
            loss_fn,
        )

        scheduler.step(val_f1)

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_f1,
                "learning_rate": current_lr,
            }
        )

        print()
        print("=" * 70)
        print(
            f"Epoch {epoch}/{EPOCHS}"
        )
        print("=" * 70)

        print(
            f"Train: "
            f"loss={train_loss:.4f} "
            f"acc={train_accuracy:.4f}"
        )

        print(
            f"Validation: "
            f"loss={val_loss:.4f} "
            f"acc={val_accuracy:.4f} "
            f"F1={val_f1:.4f}"
        )

        print(
            f"Learning rate: {current_lr:.6g}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            epochs_without_improvement = 0

            checkpoint_path = (
                MODEL_DIR
                / "best_model.pth"
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),
                    "classes": CLASSES,
                    "image_size": 224,
                    "best_val_f1": best_val_f1,
                },
                checkpoint_path,
            )

            print(
                "Saved best Pest v0.2 →",
                checkpoint_path,
            )

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement "
                f"({epochs_without_improvement}/"
                f"{PATIENCE})"
            )

            if (
                epochs_without_improvement
                >= PATIENCE
            ):
                print(
                    "\nEarly stopping triggered."
                )
                break

    history_path = (
        MODEL_DIR
        / "training_history.json"
    )

    with history_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            history,
            f,
            indent=2,
        )

    checkpoint = torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_loss, test_accuracy, test_f1 = evaluate(
        model,
        test_loader,
        device,
        loss_fn,
    )

    print()
    print("=" * 70)
    print("FINAL PEST v0.2 TEST")
    print("=" * 70)

    print(
        f"Test loss:     {test_loss:.4f}"
    )

    print(
        f"Test accuracy: {test_accuracy:.4f}"
    )

    print(
        f"Test macro-F1: {test_f1:.4f}"
    )

    print()
    print(
        "Comparison baseline:"
    )
    print(
        "Pest v0.1 accuracy: 74.23%"
    )
    print(
        "Pest v0.1 Macro-F1: 76.14%"
    )


if __name__ == "__main__":
    main()