"""DenseNet121 adapter adhering to src/prooflens/models/factory.py binary logit contract.

Note: Trained checkpoint and preprocessing parity are NOT yet verified until the
DenseNet121 research track produces trained artifacts and configuration.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.ml.adapters.base import BaseModelAdapter, PreprocessSpec


class DenseNet121Adapter(BaseModelAdapter):
    architecture = "densenet121"
    display_name = "DenseNet121"
    short_description = "Feature reuse & robust"
    expected_head_description = "classifier: Linear(1024, 1)"
    expected_head_weight_key = "classifier.weight"
    expected_head_in_features = 1024
    contract_verified = False
    integration_notes = (
        "Adapter matches src/prooflens/models/factory.py Linear(1024, 1) binary head. "
        "Awaiting trained checkpoint and verified research preprocessing config."
    )

    def build_model(self) -> nn.Module:
        net = models.densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, 1)
        net.eval()
        return net

    def default_preprocessing(self) -> PreprocessSpec:
        return PreprocessSpec(verified=False)
