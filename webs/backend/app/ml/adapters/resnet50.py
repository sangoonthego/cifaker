"""Verified ResNet50 B00 model adapter.

Matches the executed training and evaluation contract in:
- notebooks/resnet-50/01_resnet50_baseline.ipynb
- notebooks/resnet-50/03_resnet50_multiseed.ipynb
- notebooks/resnet-50/04_resnet50_shortcut_analysis.ipynb
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.ml.adapters.base import BaseModelAdapter, PreprocessSpec


class ResNet50Adapter(BaseModelAdapter):
    """Torchvision ResNet50 with Linear(2048, 1) binary logit classifier head."""

    architecture = "resnet50"
    display_name = "ResNet50"
    short_description = "Strong baseline, well-studied"
    expected_head_description = "fc: Linear(2048, 1)"
    expected_head_weight_key = "fc.weight"
    expected_head_in_features = 2048
    contract_verified = True
    integration_notes = (
        "Architecture, classifier head Linear(2048, 1), and 224x224 bilinear antialiased "
        "preprocessing verified directly against ResNet50 B00 notebooks."
    )

    def build_model(self) -> nn.Module:
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 1)
        net.eval()
        return net

    def default_preprocessing(self) -> PreprocessSpec:
        return PreprocessSpec(
            input_size=(224, 224),
            mode="RGB",
            resize_strategy="direct_resize",
            interpolation="bilinear",
            antialias=True,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            verified=True,
        )
