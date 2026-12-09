"""MobileNetV3-Large adapter adhering to src/prooflens/models/factory.py binary logit contract.

Note: Trained checkpoint and preprocessing parity are NOT yet verified until the
MobileNetV3-Large research track produces trained artifacts and configuration.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.ml.adapters.base import BaseModelAdapter, PreprocessSpec


class MobileNetV3LargeAdapter(BaseModelAdapter):
    architecture = "mobilenetv3_large"
    display_name = "MobileNetV3-Large"
    short_description = "Lightweight & efficient"
    expected_head_description = "classifier.3: Linear(1280, 1)"
    expected_head_weight_key = "classifier.3.weight"
    expected_head_in_features = 1280
    contract_verified = False
    integration_notes = (
        "Adapter matches src/prooflens/models/factory.py Linear(1280, 1) binary head. "
        "Awaiting trained checkpoint and verified research preprocessing config."
    )

    def build_model(self) -> nn.Module:
        net = models.mobilenet_v3_large(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 1)
        net.eval()
        return net

    def default_preprocessing(self) -> PreprocessSpec:
        return PreprocessSpec(verified=False)
