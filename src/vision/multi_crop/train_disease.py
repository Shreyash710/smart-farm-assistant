from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V3_Small_Weights


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "multi_crop_disease"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "multi_crop_disease"
)


CROP_NAMES = [
    "Apple",
    "Corn",
    "Grape",
    "Potato",
    "Bell_Pepper",
    "Strawberry",
    "Peach",
    "Cherry",
    "mango",
    "citrus",
]


IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 5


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
            (
                IMAGE_SIZE,
                IMAGE_SIZE,
            )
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
            (
                IMAGE_SIZE,
                IMAGE_SIZE,
            )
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


def calculate_class_weights(
    dataset,
    device,
):
    targets = [
        target
        for _, target
        in dataset.samples
    ]

    counts = np.bincount(
        targets,
        minlength=len(
            dataset.classes
        ),
    )

    counts = np.maximum(
        counts,
        1,
    )

    total = counts.sum()

    weights = (
        total
        / (
            len(counts)
            * counts
        )
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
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
    total_samples = 0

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

        total_samples += (
            batch_size
        )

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

    avg_loss = (
        total_loss
        / max(total_samples, 1)
    )

    accuracy = (
        total_correct
        / max(total_samples, 1)
    )

    macro_f1 = f1_score(
        targets_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )

    return (
        avg_loss,
        accuracy,
        macro_f1,
    )


def evaluate_test(
    model,
    dataset,
    loader,
    device,
):

    model.eval()

    targets_all = []
    predictions_all = []
    confidences_all = []

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            outputs = model(
                images
            )

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            confidence, prediction = (
                probabilities.max(
                    dim=1
                )
            )

            targets_all.extend(
                targets.tolist()
            )

            predictions_all.extend(
                prediction.cpu().tolist()
            )

            confidences_all.extend(
                confidence.cpu().tolist()
            )

    targets_array = np.array(
        targets_all
    )

    predictions_array = np.array(
        predictions_all
    )

    confidences_array = np.array(
        confidences_all
    )

    accuracy = (
        targets_array
        == predictions_array
    ).mean()

    macro_f1 = f1_score(
        targets_array,
        predictions_array,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        targets_array,
        predictions_array,
        target_names=dataset.classes,
        digits=4,
        zero_division=0,
    )

    matrix = confusion_matrix(
        targets_array,
        predictions_array,
    )

    correct = (
        targets_array
        == predictions_array
    )

    mean_correct_confidence = (
        float(
            confidences_array[
                correct
            ].mean()
        )
        if correct.any()
        else None
    )

    mean_incorrect_confidence = (
        float(
            confidences_array[
                ~correct
            ].mean()
        )
        if (~correct).any()
        else None
    )

    return {
        "accuracy": float(
            accuracy
        ),
        "macro_f1": float(
            macro_f1
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "correct": int(
            correct.sum()
        ),
        "incorrect": int(
            (~correct).sum()
        ),
        "mean_correct_confidence":
            mean_correct_confidence,
        "mean_incorrect_confidence":
            mean_incorrect_confidence,
    }


def train_crop(
    crop_name: str,
):

    crop_root = (
        DATASET_ROOT
        / crop_name
    )

    if not crop_root.exists():

        raise FileNotFoundError(
            f"Crop dataset not found:\n"
            f"{crop_root}"
        )

    model_dir = (
        MODEL_ROOT
        / crop_name.lower()
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = (
        model_dir
        / "best_model.pth"
    )

    history_path = (
        model_dir
        / "training_history.json"
    )

    device = get_device()

    print()
    print("=" * 70)
    print(
        f"TRAINING {crop_name.upper()} DISEASE MODEL"
    )
    print("=" * 70)

    print(
        f"Using device: {device}"
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    train_transform, eval_transform = (
        make_transforms()
    )

    train_dataset = datasets.ImageFolder(
        crop_root / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        crop_root / "val",
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        crop_root / "test",
        transform=eval_transform,
    )

    print()
    print("Classes:")
    print(
        train_dataset.class_to_idx
    )

    print()
    print(
        f"Train: {len(train_dataset)}"
    )

    print(
        f"Val:   {len(val_dataset)}"
    )

    print(
        f"Test:  {len(test_dataset)}"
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
            train_dataset.classes
        )
    ).to(device)

    class_weights = (
        calculate_class_weights(
            train_dataset,
            device,
        )
    )

    print()
    print(
        "Class weights:"
    )

    print(
        class_weights.detach()
        .cpu()
        .numpy()
        .round(4)
        .tolist()
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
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
        print("=" * 70)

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

        learning_rate = (
            optimizer.param_groups[
                0
            ]["lr"]
        )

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
            f"Learning rate: "
            f"{learning_rate:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": learning_rate,
        })

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            no_improvement = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "classes":
                        train_dataset.classes,

                    "class_to_idx":
                        train_dataset.class_to_idx,

                    "image_size":
                        IMAGE_SIZE,

                    "best_val_f1":
                        best_val_f1,

                    "crop":
                        crop_name,
                },
                best_model_path,
            )

            print(
                f"Saved best model → "
                f"{best_model_path}"
            )

        else:

            no_improvement += 1

            print(
                f"No validation improvement "
                f"({no_improvement}/{PATIENCE})"
            )

            if no_improvement >= PATIENCE:

                print(
                    "Early stopping."
                )

                break

    history_path.write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------
    # Load best checkpoint
    # ------------------------------------------------------

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    # ------------------------------------------------------
    # Final untouched test evaluation
    # ------------------------------------------------------

    results = evaluate_test(
        model,
        test_dataset,
        test_loader,
        device,
    )

    print()
    print("=" * 70)
    print(
        f"FINAL {crop_name.upper()} DISEASE TEST"
    )
    print("=" * 70)

    print(
        f"Accuracy: {results['accuracy']:.4f}"
    )

    print(
        f"Macro-F1: {results['macro_f1']:.4f}"
    )

    print()
    print(
        "Per-class report:"
    )

    print(
        results["classification_report"]
    )

    print(
        "Confusion matrix:"
    )

    print(
        np.array(
            results[
                "confusion_matrix"
            ]
        )
    )

    print()
    print(
        f"Correct: "
        f"{results['correct']}"
    )

    print(
        f"Incorrect: "
        f"{results['incorrect']}"
    )

    if (
        results[
            "mean_correct_confidence"
        ]
        is not None
    ):

        print(
            f"Mean correct confidence: "
            f"{results['mean_correct_confidence']:.4f}"
        )

    if (
        results[
            "mean_incorrect_confidence"
        ]
        is not None
    ):

        print(
            f"Mean incorrect confidence: "
            f"{results['mean_incorrect_confidence']:.4f}"
        )

    results_path = (
        model_dir
        / "evaluation.json"
    )

    results_path.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        f"Evaluation saved → "
        f"{results_path}"
    )

    print(
        f"History saved → "
        f"{history_path}"
    )

    # ------------------------------------------------------
    # Free GPU memory before next crop.
    # ------------------------------------------------------

    del model
    del train_loader
    del val_loader
    del test_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return results


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train a disease classifier "
            "for one selected crop."
        )
    )

    parser.add_argument(
        "--crop",
        required=True,
        choices=CROP_NAMES,
        help=(
            "Crop to train."
        ),
    )

    args = parser.parse_args()

    train_crop(
        args.crop
    )


if __name__ == "__main__":
    main()