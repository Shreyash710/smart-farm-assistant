from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Build a MobileNetV3-Small image classifier.

    The model is intentionally lightweight because the eventual
    SIH26180 target is on-device/edge inference.
    """

    weights = (
        MobileNet_V3_Small_Weights.DEFAULT
        if pretrained
        else None
    )

    model = mobilenet_v3_small(weights=weights)

    # Replace the final classifier for our tomato classes.
    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


def get_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )