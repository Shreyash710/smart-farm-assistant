from __future__ import annotations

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


PROJECT_ROOT = (
    Path(__file__).resolve().parents[3]
)

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "grape_nutrient"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "multi_crop_nutrient"
    / "grape"
)

BEST_MODEL_PATH = (
    MODEL_ROOT
    / "best_model.pth"
)

HISTORY_PATH = (
    MODEL_ROOT
    / "training_history.json"
)

EVALUATION_PATH = (
    MODEL_ROOT
    / "evaluation.json"
)


IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 6


# =========================================================
# DEVICE
# =========================================================

def get_device() -> torch.device:

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# =========================================================
# MODEL
# =========================================================

def build_model(
    num_classes: int,
) -> nn.Module:

    model = models.mobilenet_v3_small(
        weights=(
            MobileNet_V3_Small_Weights.DEFAULT
        )
    )

    in_features = (
        model.classifier[-1].in_features
    )

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


# =========================================================
# TRANSFORMS
# =========================================================

def make_transforms():

    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomVerticalFlip(
            p=0.15
        ),

        transforms.RandomRotation(
            degrees=15
        ),

        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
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


# =========================================================
# CLASS WEIGHTS
# =========================================================

def calculate_class_weights(
    dataset,
    device: torch.device,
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


# =========================================================
# TRAIN / VALIDATION EPOCH
# =========================================================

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


        predictions = (
            outputs.argmax(
                dim=1
            )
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
        / max(
            total_samples,
            1,
        )
    )

    accuracy = (
        total_correct
        / max(
            total_samples,
            1,
        )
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


# =========================================================
# TEST EVALUATION
# =========================================================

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

            probabilities = (
                torch.softmax(
                    outputs,
                    dim=1,
                )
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


    correct = (
        targets_array
        == predictions_array
    )


    accuracy = float(
        correct.mean()
    )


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


    correct_confidence = (
        float(
            confidences_array[
                correct
            ].mean()
        )
        if correct.any()
        else None
    )


    incorrect_confidence = (
        float(
            confidences_array[
                ~correct
            ].mean()
        )
        if (~correct).any()
        else None
    )


    return {
        "accuracy":
            accuracy,

        "macro_f1":
            float(
                macro_f1
            ),

        "correct":
            int(
                correct.sum()
            ),

        "incorrect":
            int(
                (~correct).sum()
            ),

        "mean_correct_confidence":
            correct_confidence,

        "mean_incorrect_confidence":
            incorrect_confidence,

        "classification_report":
            report,

        "confusion_matrix":
            matrix.tolist(),

        "classes":
            dataset.classes,
    }


# =========================================================
# MAIN
# =========================================================

def main():

    MODEL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )


    device = get_device()


    print(
        "=" * 70
    )

    print(
        "GRAPE NUTRIENT CLASSIFIER"
    )

    print(
        "=" * 70
    )

    print(
        "Using device:",
        device,
    )


    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )


    train_transform, eval_transform = (
        make_transforms()
    )


    train_dataset = (
        datasets.ImageFolder(
            DATASET_ROOT / "train",
            transform=train_transform,
        )
    )

    val_dataset = (
        datasets.ImageFolder(
            DATASET_ROOT / "val",
            transform=eval_transform,
        )
    )

    test_dataset = (
        datasets.ImageFolder(
            DATASET_ROOT / "test",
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
        class_weights.cpu()
        .numpy()
        .round(4)
        .tolist()
    )


    model = build_model(
        num_classes=len(
            train_dataset.classes
        )
    ).to(device)


    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
        )
    )


    best_val_f1 = -1.0

    patience_counter = 0

    history = []


    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print()
        print(
            "=" * 70
        )

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            "=" * 70
        )


        (
            train_loss,
            train_acc,
            train_f1,
        ) = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            True,
        )


        (
            val_loss,
            val_acc,
            val_f1,
        ) = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            training=False,
        )


        scheduler.step(
            val_f1
        )


        lr = optimizer.param_groups[
            0
        ][
            "lr"
        ]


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
            f"Learning rate: {lr:.6f}"
        )


        history.append({
            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "train_accuracy":
                train_acc,

            "train_macro_f1":
                train_f1,

            "val_loss":
                val_loss,

            "val_accuracy":
                val_acc,

            "val_macro_f1":
                val_f1,

            "learning_rate":
                lr,
        })


        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            patience_counter = 0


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
                        "Grape",

                    "task":
                        "nutrient",
                },
                BEST_MODEL_PATH,
            )


            print(
                "Saved best Grape nutrient model →"
            )

            print(
                BEST_MODEL_PATH
            )


        else:

            patience_counter += 1

            print(
                f"No validation improvement "
                f"({patience_counter}/{PATIENCE})"
            )


            if (
                patience_counter
                >= PATIENCE
            ):

                print(
                    "Early stopping."
                )

                break


    HISTORY_PATH.write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )


    # -----------------------------------------------------
    # Load best model
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # Final test
    # -----------------------------------------------------

    results = evaluate_test(
        model,
        test_dataset,
        test_loader,
        device,
    )


    EVALUATION_PATH.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )


    print()
    print(
        "=" * 70
    )

    print(
        "FINAL GRAPE NUTRIENT TEST"
    )

    print(
        "=" * 70
    )


    print(
        f"Accuracy: "
        f"{results['accuracy']:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{results['macro_f1']:.4f}"
    )


    print()

    print(
        results[
            "classification_report"
        ]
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


    print()

    print(
        f"Evaluation saved → "
        f"{EVALUATION_PATH}"
    )

    print(
        f"History saved → "
        f"{HISTORY_PATH}"
    )


    del model
    del train_loader
    del val_loader
    del test_loader

    gc.collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


if __name__ == "__main__":

    main()