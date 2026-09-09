from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn, optim

from vision.dataset_v2 import build_dataloaders
from vision.model import build_model, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "tomato_v0_2"

SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 3e-4
PATIENCE = 4
FIELD_BOOST = 3.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    loss_fn: nn.Module,
):
    model.eval()

    running_loss = 0.0
    all_targets = []
    all_predictions = []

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
            loss = loss_fn(outputs, targets)

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    total = len(loader.dataset)

    loss = running_loss / total

    accuracy = accuracy_score(
        all_targets,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return loss, accuracy, macro_f1


def main() -> None:
    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    print(f"Using device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    (
        train_loader,
        pv_val_loader,
        field_val_loader,
        field_test_loader,
    ) = build_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
        field_boost=FIELD_BOOST,
    )

    model = build_model(
        num_classes=10,
        pretrained=True,
    )

    model = model.to(device)

    # Standard cross entropy.
    #
    # The sampler already handles class/domain imbalance,
    # so we avoid multiplying class weighting and sampling
    # too aggressively at the same time.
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
        patience=1,
    )

    best_field_f1 = -1.0
    epochs_without_improvement = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        train_targets = []
        train_predictions = []

        for batch_index, (
            images,
            targets,
        ) in enumerate(train_loader, start=1):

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
                loss.item() * images.size(0)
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

        pv_val_loss, pv_val_accuracy, pv_val_f1 = (
            evaluate(
                model,
                pv_val_loader,
                device,
                loss_fn,
            )
        )

        field_val_loss, field_val_accuracy, field_val_f1 = (
            evaluate(
                model,
                field_val_loader,
                device,
                loss_fn,
            )
        )

        scheduler.step(field_val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "plantvillage_val_loss": pv_val_loss,
            "plantvillage_val_accuracy": pv_val_accuracy,
            "plantvillage_val_macro_f1": pv_val_f1,
            "field_val_loss": field_val_loss,
            "field_val_accuracy": field_val_accuracy,
            "field_val_macro_f1": field_val_f1,
            "learning_rate": current_lr,
        }

        history.append(epoch_result)

        print()
        print("=" * 70)
        print(f"Epoch {epoch}/{EPOCHS}")
        print("=" * 70)

        print(
            f"Train: "
            f"loss={train_loss:.4f} "
            f"acc={train_accuracy:.4f}"
        )

        print(
            f"PlantVillage val: "
            f"loss={pv_val_loss:.4f} "
            f"acc={pv_val_accuracy:.4f} "
            f"F1={pv_val_f1:.4f}"
        )

        print(
            f"Field val: "
            f"loss={field_val_loss:.4f} "
            f"acc={field_val_accuracy:.4f} "
            f"F1={field_val_f1:.4f}"
        )

        print(
            f"Learning rate: {current_lr:.6g}"
        )

        # -----------------------------------------------------
        # Save based on FIELD validation performance.
        # -----------------------------------------------------

        if field_val_f1 > best_field_f1:

            best_field_f1 = field_val_f1
            epochs_without_improvement = 0

            checkpoint_path = (
                MODEL_DIR / "best_model.pth"
            )

            torch.save(
                {
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "classes": [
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
                    ],
                    "image_size": 224,
                    "field_boost": FIELD_BOOST,
                    "best_field_val_f1": best_field_f1,
                },
                checkpoint_path,
            )

            print(
                f"Saved best field model → "
                f"{checkpoint_path}"
            )

        else:
            epochs_without_improvement += 1

            print(
                f"No field improvement "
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

    # ---------------------------------------------------------
    # Save training history
    # ---------------------------------------------------------

    history_path = (
        MODEL_DIR / "training_history.json"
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

    print(
        f"\nTraining history saved → "
        f"{history_path}"
    )

    # ---------------------------------------------------------
    # Final field-test evaluation
    # ---------------------------------------------------------

    checkpoint = torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    field_test_loss, field_test_accuracy, field_test_f1 = (
        evaluate(
            model,
            field_test_loader,
            device,
            loss_fn,
        )
    )

    print()
    print("=" * 70)
    print("FINAL UNTOUCHED FIELD TEST")
    print("=" * 70)

    print(
        f"Field test loss:     "
        f"{field_test_loss:.4f}"
    )

    print(
        f"Field test accuracy: "
        f"{field_test_accuracy:.4f}"
    )

    print(
        f"Field test macro-F1:  "
        f"{field_test_f1:.4f}"
    )

    print(
        "\nIMPORTANT: this field-test set "
        "was not used for training or "
        "checkpoint selection."
    )


if __name__ == "__main__":
    main()