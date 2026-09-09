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
from torch.utils.data import (
    DataLoader,
    WeightedRandomSampler,
)
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V3_Small_Weights


# =========================================================
# PATHS
# =========================================================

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
    / "grape_v2"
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


# =========================================================
# CONFIGURATION
# =========================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 30

LEARNING_RATE = 1.5e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 7

RANDOM_SEED = 42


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

        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.75, 1.0),
            ratio=(0.85, 1.15),
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomVerticalFlip(
            p=0.20
        ),

        transforms.RandomRotation(
            degrees=20
        ),

        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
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


# =========================================================
# WEIGHTED RANDOM SAMPLER
# =========================================================

def build_weighted_sampler(
    dataset,
) -> WeightedRandomSampler:

    targets = np.array(
        [
            target
            for _, target
            in dataset.samples
        ],
        dtype=np.int64,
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

    print()
    print(
        "Training class counts:"
    )

    for index, count in enumerate(
        class_counts
    ):

        class_name = (
            dataset.classes[index]
        )

        print(
            f"  {index}: "
            f"{class_name}: "
            f"{count}"
        )

    # Inverse-frequency weights.
    class_weights = (
        1.0
        / class_counts.astype(
            np.float64
        )
    )

    sample_weights = (
        class_weights[targets]
    )

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double,
        ),
        num_samples=len(
            dataset
        ),
        replacement=True,
    )

    print()
    print(
        "Sampler class weights:"
    )

    for index, weight in enumerate(
        class_weights
    ):

        print(
            f"  {dataset.classes[index]}: "
            f"{weight:.6f}"
        )

    return sampler


# =========================================================
# EPOCH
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

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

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

    torch.manual_seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )


    MODEL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )


    device = get_device()


    print(
        "=" * 70
    )

    print(
        "GRAPE NUTRIENT CLASSIFIER V2"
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


    # -----------------------------------------------------
    # DATASETS
    # -----------------------------------------------------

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
        f"Train: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation: "
        f"{len(val_dataset)}"
    )

    print(
        f"Test: "
        f"{len(test_dataset)}"
    )


    print()
    print(
        "Classes:"
    )

    print(
        train_dataset.class_to_idx
    )


    # -----------------------------------------------------
    # BALANCED SAMPLER
    # -----------------------------------------------------

    sampler = (
        build_weighted_sampler(
            train_dataset
        )
    )


    # -----------------------------------------------------
    # DATA LOADERS
    # -----------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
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


    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = build_model(
        num_classes=len(
            train_dataset.classes
        )
    ).to(device)


    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------

    # V2 uses oversampling instead of aggressive
    # class-weighted loss to avoid double compensation.
    criterion = nn.CrossEntropyLoss()


    # -----------------------------------------------------
    # OPTIMIZER
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # TRAINING STATE
    # -----------------------------------------------------

    best_val_f1 = -1.0

    patience_counter = 0

    history = []


    # =====================================================
    # TRAIN
    # =====================================================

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
            f"Learning rate: "
            f"{lr:.6f}"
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


        # -------------------------------------------------
        # BEST MODEL
        # -------------------------------------------------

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

                    "version":
                        "v2",
                },
                BEST_MODEL_PATH,
            )


            print(
                "Saved best Grape nutrient V2 model →"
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


    # =====================================================
    # SAVE HISTORY
    # =====================================================

    HISTORY_PATH.write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )


    # =====================================================
    # LOAD BEST MODEL
    # =====================================================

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


    # =====================================================
    # FINAL TEST
    # =====================================================

    results = evaluate_test(
        model,
        test_dataset,
        test_loader,
        device,
    )


    results[
        "training_version"
    ] = "v2"

    results[
        "training_strategy"
    ] = (
        "WeightedRandomSampler"
    )


    EVALUATION_PATH.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )


    # =====================================================
    # PRINT RESULTS
    # =====================================================

    print()
    print(
        "=" * 70
    )

    print(
        "FINAL GRAPE NUTRIENT V2 TEST"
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


    # =====================================================
    # CLEANUP
    # =====================================================

    del model

    del train_loader

    del val_loader

    del test_loader

    gc.collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


if __name__ == "__main__":

    main()