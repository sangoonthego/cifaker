"""Base model adapter contract for binary AI-generated image detection.

Enforces the ProofLens single-logit output contract:
- Forward output shape: `(batch_size, 1)` raw logit (no sigmoid inside `forward`).
- Score conversion: `ai_score = sigmoid(logit)`, `real_score = 1.0 - ai_score`.
- Decision rule: `FAKE` if `ai_score >= threshold` else `REAL`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PreprocessSpec:
    """Verified or default preprocessing specification for an architecture."""

    input_size: tuple[int, int] = (224, 224)
    mode: str = "RGB"
    resize_strategy: str = "direct_resize"
    interpolation: str = "bilinear"
    antialias: bool = True
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_size": list(self.input_size),
            "mode": self.mode,
            "resize_strategy": self.resize_strategy,
            "interpolation": self.interpolation,
            "antialias": self.antialias,
            "mean": list(self.mean),
            "std": list(self.std),
            "verified": self.verified,
        }


@dataclass(frozen=True)
class BinaryLogitOutput:
    """Normalized prediction output converted from a single binary logit."""

    raw_logit: float
    ai_score: float
    real_score: float
    predicted_class_score: float
    label: str
    threshold: float
    temperature: float = 1.0
    raw_ai_score: float | None = None
    raw_real_score: float | None = None


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_val = math.exp(z)
    return exp_val / (1.0 + exp_val)


class BaseModelAdapter(ABC):
    """Consistent interface for building, loading, and running detection architectures."""

    architecture: str
    display_name: str
    short_description: str
    expected_head_description: str
    expected_head_weight_key: str
    expected_head_in_features: int
    expected_parameter_count: int | None = None
    contract_verified: bool
    integration_notes: str

    @abstractmethod
    def build_model(self) -> nn.Module:
        """Construct the exact architecture with `weights=None` and binary 1-logit head."""

    @abstractmethod
    def default_preprocessing(self) -> PreprocessSpec:
        """Return architecture preprocessing specification."""

    def load_weights(self, model: nn.Module, state_dict: dict[str, torch.Tensor]) -> nn.Module:
        """Load verified state dictionary with strict key and shape matching."""
        cleaned = self._strip_module_prefix(state_dict)
        head_weight = cleaned.get(self.expected_head_weight_key)
        if head_weight is None:
            raise ValueError(
                f"Checkpoint missing expected classifier weight key '{self.expected_head_weight_key}' "
                f"for architecture '{self.architecture}'."
            )
        expected_shape = (1, self.expected_head_in_features)
        if tuple(head_weight.shape) != expected_shape:
            raise ValueError(
                f"Classifier head shape mismatch for '{self.architecture}': "
                f"expected {expected_shape}, got {tuple(head_weight.shape)}."
            )
        model.load_state_dict(cleaned, strict=True)
        if self.expected_parameter_count is not None:
            actual_params = sum(p.numel() for p in model.parameters())
            if actual_params != self.expected_parameter_count:
                raise ValueError(
                    f"Parameter count mismatch for '{self.architecture}': "
                    f"expected {self.expected_parameter_count}, got {actual_params}."
                )
        model.eval()
        return model

    def convert_logits(
        self,
        logits: torch.Tensor,
        threshold: float,
        temperature: float = 1.0,
    ) -> BinaryLogitOutput:
        """Convert single-logit forward output `(1, 1)` to normalized binary scores.

        Applies numerically stable sigmoid exactly once:
        - Raw mode (`temperature == 1.0`): `ai_score = sigmoid(z)`
        - Calibrated mode (`temperature > 0.0`): `ai_score = sigmoid(z / T)`
        """
        if logits.ndim == 2 and logits.shape == (1, 1):
            raw_val = float(logits[0, 0].item())
        elif logits.ndim == 1 and logits.shape == (1,):
            raw_val = float(logits[0].item())
        else:
            raise ValueError(
                f"Expected single binary logit shape (1, 1) or (1,), got {tuple(logits.shape)}."
            )

        if not math.isfinite(raw_val):
            raise ValueError(f"Model produced non-finite logit: {raw_val!r}")

        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"Temperature must be finite and strictly positive, got {temperature!r}")

        raw_ai = min(max(_stable_sigmoid(raw_val), 0.0), 1.0)
        raw_real = min(max(1.0 - raw_ai, 0.0), 1.0)

        scaled_logit = raw_val / temperature
        ai_score = min(max(_stable_sigmoid(scaled_logit), 0.0), 1.0)
        real_score = min(max(1.0 - ai_score, 0.0), 1.0)
        label = "FAKE" if ai_score >= threshold else "REAL"
        predicted_class_score = ai_score if label == "FAKE" else real_score
        return BinaryLogitOutput(
            raw_logit=raw_val,
            ai_score=ai_score,
            real_score=real_score,
            predicted_class_score=predicted_class_score,
            label=label,
            threshold=float(threshold),
            temperature=float(temperature),
            raw_ai_score=raw_ai,
            raw_real_score=raw_real,
        )

    def convert_batch_logits(
        self,
        logits: torch.Tensor,
        threshold: float,
        temperature: float = 1.0,
    ) -> list[BinaryLogitOutput]:
        """Convert batched `(N, 1)` or `(N,)` binary logits into normalized outputs."""
        if logits.ndim == 2 and logits.shape[1] == 1:
            flat = logits.squeeze(1)
        elif logits.ndim == 1:
            flat = logits
        else:
            raise ValueError(
                f"Expected binary logit batch shape (N, 1) or (N,), got {tuple(logits.shape)}."
            )
        return [
            self.convert_logits(flat[i : i + 1], threshold=threshold, temperature=temperature)
            for i in range(flat.shape[0])
        ]

    @staticmethod
    def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if state_dict and all(k.startswith("module.") for k in state_dict):
            return {k[len("module.") :]: v for k, v in state_dict.items()}
        return state_dict
