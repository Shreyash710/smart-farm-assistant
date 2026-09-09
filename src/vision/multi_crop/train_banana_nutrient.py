from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V3_Small_Weights


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "banana_nutrient"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "multi_crop_nutrient"
    / "banana"
)

BEST_MODEL_PATH = (
    MODEL_ROOT
    / "best_model.pth"
)

HISTORY_PATH = (
    MODEL_ROOT
    / "training_history_v2.json"
)

EVALUATION_PATH = (
    MODEL_ROOT
    / "evaluation_v2.json"
)


# =========================================================
# CONFIG
# =========================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 35

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 8

SEED = 42

CONFIDENCE_THRESHOLD = 0.80


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(
    seed: int,
) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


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
        weights=MobileNet_V3_Small_Weights.DEFAULT
    )

    in_features = (
        model.classifier[-1].in_features
    )

    # Start with the pretrained backbone frozen.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


# =========================================================
# TRANSFORMS
# =========================================================

def make_transforms():

    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                )
            ),

            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            transforms.RandomVerticalFlip(
                p=0.20
            ),

            transforms.RandomRotation(
                20
            ),

            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=(0.80, 1.0),
            ),

            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.25,
                hue=0.05,
            ),

            transforms.RandomApply(
                [
                    transforms.GaussianBlur(
                        kernel_size=3
                    )
                ],
                p=0.10,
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
        ]
    )

    evaluation_transform = transforms.Compose(
        [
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
        ]
    )

    return (
        train_transform,
        evaluation_transform,
    )


# =========================================================
# CLASS WEIGHTS
# =========================================================

def calculate_class_weights(
    dataset,
    device: torch.device,
) -> torch.Tensor:

    targets = [
        target
        for _, target in dataset.samples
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
# BALANCED SAMPLER
# =========================================================

def build_weighted_sampler(
    dataset,
) -> WeightedRandomSampler:

    targets = np.array(
        [
            target
            for _, target
            in dataset.samples
        ]
    )

    class_counts = np.bincount(
        targets,
        minlength=len(
            dataset.classes
        ),
    )

    class_counts = np.maximum(
        class_counts,
        1,
    )

    class_weights = (
        1.0
        / class_counts
    )

    sample_weights = np.array(
        [
            class_weights[target]
            for target in targets
        ],
        dtype=np.float64,
    )

    sample_weights = torch.as_tensor(
        sample_weights,
        dtype=torch.double,
    )

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(
            sample_weights
        ),
        replacement=True,
    )


# =========================================================
# EPOCH
# =========================================================

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
):

    training = (
        optimizer is not None
    )

    model.train(
        training
    )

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

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        predictions = outputs.argmax(
            dim=1
        )

        batch_size = targets.size(
            0
        )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_correct += (
            predictions == targets
        ).sum().item()

        total_samples += batch_size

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

    return {
        "loss": (
            total_loss
            / max(
                total_samples,
                1,
            )
        ),
        "accuracy": accuracy,
        "macro_f1": float(
            macro_f1
        ),
    }


# =========================================================
# TEST EVALUATION
# =========================================================

def evaluate_test(
    model: nn.Module,
    dataset,
    loader: DataLoader,
    device: torch.device,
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

            confidence, predictions = (
                probabilities.max(
                    dim=1
                )
            )

            targets_all.extend(
                targets.tolist()
            )

            predictions_all.extend(
                predictions.cpu().tolist()
            )

            confidences_all.extend(
                confidence.cpu().tolist()
            )

    targets_array = np.asarray(
        targets_all
    )

    predictions_array = np.asarray(
        predictions_all
    )

    confidences_array = np.asarray(
        confidences_all
    )

    correct = (
        targets_array
        == predictions_array
    )

    accuracy = float(
        correct.mean()
    )

    macro_f1 = float(
        f1_score(
            targets_array,
            predictions_array,
            average="macro",
            zero_division=0,
        )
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
        "accuracy": accuracy,

        "macro_f1": macro_f1,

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

    set_seed(
        SEED
    )

    MODEL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    print(
        "Using device:",
        device,
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # -----------------------------------------------------
    # Dataset checks
    # -----------------------------------------------------

    for split in (
        "train",
        "val",
        "test",
    ):

        split_path = (
            DATASET_ROOT
            / split
        )

        if not split_path.exists():

            raise FileNotFoundError(
                f"Missing dataset split: "
                f"{split_path}"
            )

    train_transform, evaluation_transform = (
        make_transforms()
    )

    train_dataset = datasets.ImageFolder(
        DATASET_ROOT / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        DATASET_ROOT / "val",
        transform=evaluation_transform,
    )

    test_dataset = datasets.ImageFolder(
        DATASET_ROOT / "test",
        transform=evaluation_transform,
    )

    if not (
        train_dataset.classes
        == val_dataset.classes
        == test_dataset.classes
    ):

        raise RuntimeError(
            "Class folders differ between "
            "train, validation, and test."
        )

    print()

    print(
        "Classes:"
    )

    print(
        train_dataset.class_to_idx
    )

    print()

    print(
        f"Train: {len(train_dataset)}"
    )

    print(
        f"Validation: {len(val_dataset)}"
    )

    print(
        f"Test: {len(test_dataset)}"
    )

    # -----------------------------------------------------
    # Balanced sampler
    # -----------------------------------------------------

    sampler = build_weighted_sampler(
        train_dataset
    )

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": (
            device.type == "cuda"
        ),
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = build_model(
        len(
            train_dataset.classes
        )
    ).to(device)

    # -----------------------------------------------------
    # Loss
    # -----------------------------------------------------

    class_weights = calculate_class_weights(
        train_dataset,
        device,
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

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05,
    )

    # -----------------------------------------------------
    # Optimizer
    # -----------------------------------------------------

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
        )
    )

    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    best_val_f1 = -1.0
    patience_counter = 0
    history = []

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
        )

        scheduler.step(
            val_metrics[
                "macro_f1"
            ]
        )

        learning_rate = (
            optimizer.param_groups[
                0
            ]["lr"]
        )

        print()

        print("=" * 70)

        print(
            f"Epoch "
            f"{epoch}/{EPOCHS}"
        )

        print("=" * 70)

        print(
            f"Train: "
            f"loss={train_metrics['loss']:.4f} "
            f"acc={train_metrics['accuracy']:.4f} "
            f"F1={train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Validation: "
            f"loss={val_metrics['loss']:.4f} "
            f"acc={val_metrics['accuracy']:.4f} "
            f"F1={val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Learning rate: "
            f"{learning_rate:.6f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "validation": val_metrics,
                "learning_rate":
                    learning_rate,
            }
        )

        # -------------------------------------------------
        # Best model
        # -------------------------------------------------

        if (
            val_metrics["macro_f1"]
            > best_val_f1
        ):

            best_val_f1 = (
                val_metrics[
                    "macro_f1"
                ]
            )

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
                        "Banana",

                    "task":
                        "nutrient",

                    "confidence_threshold":
                        CONFIDENCE_THRESHOLD,

                    "training_version":
                        "banana_nutrient_v2",
                },
                BEST_MODEL_PATH,
            )

            print(
                "Saved best model →"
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

    # -----------------------------------------------------
    # Save history
    # -----------------------------------------------------

    HISTORY_PATH.write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Load best checkpoint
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
        model=model,
        dataset=test_dataset,
        loader=test_loader,
        device=device,
    )

    EVALUATION_PATH.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print()

    print("=" * 70)

    print(
        "FINAL BANANA NUTRIENT TEST V2"
    )

    print("=" * 70)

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
        np.asarray(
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

    # -----------------------------------------------------
    # Cleanup
    # -----------------------------------------------------

    del model
    del train_loader
    del val_loader
    del test_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()