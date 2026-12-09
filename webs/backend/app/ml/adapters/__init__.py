"""Architecture adapters for ProofLens / Cifaker binary detection models."""

from __future__ import annotations

from app.ml.adapters.base import BaseModelAdapter, BinaryLogitOutput, PreprocessSpec
from app.ml.adapters.convnext import ConvNeXtTinyAdapter
from app.ml.adapters.densenet import DenseNet121Adapter
from app.ml.adapters.mobilenet import MobileNetV3LargeAdapter
from app.ml.adapters.resnet50 import ResNet50Adapter

ADAPTER_MAP: dict[str, type[BaseModelAdapter]] = {
    "resnet50": ResNet50Adapter,
    "mobilenetv3_large": MobileNetV3LargeAdapter,
    "densenet121": DenseNet121Adapter,
    "convnext_tiny": ConvNeXtTinyAdapter,
}


def get_adapter(architecture: str) -> BaseModelAdapter:
    """Instantiate the model adapter for a supported architecture key."""
    norm = architecture.strip().lower()
    adapter_cls = ADAPTER_MAP.get(norm)
    if adapter_cls is None:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. Supported: {sorted(ADAPTER_MAP)}"
        )
    return adapter_cls()


__all__ = [
    "ADAPTER_MAP",
    "BaseModelAdapter",
    "BinaryLogitOutput",
    "ConvNeXtTinyAdapter",
    "DenseNet121Adapter",
    "MobileNetV3LargeAdapter",
    "PreprocessSpec",
    "ResNet50Adapter",
    "get_adapter",
]
