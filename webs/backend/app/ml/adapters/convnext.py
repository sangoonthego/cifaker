"""ConvNeXt-Tiny adapter adhering to src/prooflens/models/factory.py binary logit contract.

Note: Trained checkpoint and preprocessing parity are NOT yet verified until the
ConvNeXt-Tiny research track produces trained artifacts and configuration.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.ml.adapters.base import BaseModelAdapter, PreprocessSpec


class ConvNeXtTinyAdapter(BaseModelAdapter):
    architecture = "convnext_tiny"
    display_name = "ConvNeXt-Tiny"
    short_description = "Modern CNN with strong accuracy"
    expected_head_description = "classifier.2: Linear(768, 1)"
    expected_head_weight_key = "classifier.2.weight"
    expected_head_in_features = 768
    contract_verified = False
    integration_notes = (
        "Adapter matches src/prooflens/models/factory.py Linear(768, 1) binary head. "
        "Awaiting trained checkpoint and verified research preprocessing config."
    )

    def build_model(self) -> nn.Module:
        net = models.convnext_tiny(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 1)
        net.eval()
        return net

    def default_preprocessing(self) -> PreprocessSpec:
        return PreprocessSpec(verified=False)
