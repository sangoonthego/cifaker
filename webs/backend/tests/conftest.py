"""Shared deterministic test fixtures for Cifaker backend tests.

Clearly separated from real trained-checkpoint validation: these fixtures create tiny
deterministic state_dicts / ResNet50 weights inside pytest tmp_path so every ML and API
path executes real PyTorch inference without downloading weights or mutating repo files.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from app.core.config import Settings
from app.main import create_app
from app.ml.adapters import get_adapter
from app.ml.registry import compute_sha256
from fastapi.testclient import TestClient
from PIL import Image


def make_test_image_bytes(
    *,
    width: int = 128,
    height: int = 96,
    fmt: str = "JPEG",
    seed: int = 42,
) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        Image.fromarray(arr).save(buf, format="JPEG", quality=92, subsampling=0)
    else:
        Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="session")
def resnet50_fixture_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build deterministic ResNet50 & MobileNetV3-Large checkpoints once per test session."""
    artifacts_dir = tmp_path_factory.mktemp("artifacts_session")

    # 1. ResNet50 in verified `best_model.pt` dictionary format
    torch.manual_seed(42)
    r_adapter = get_adapter("resnet50")
    r_net = r_adapter.build_model()
    with torch.no_grad():
        r_net.fc.weight.zero_()
        r_net.fc.bias.fill_(1.2)  # Deterministic positive logit -> sigmoid(1.2) ≈ 0.7685 (FAKE)
    r_path = artifacts_dir / "resnet50" / "best_model.pt"
    r_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "identity": {"architecture": "resnet50", "seed": 42, "experiment_id": "B00"},
            "epoch": 22,
            "dev_macro_f1": 0.9951,
            "model_state_dict": r_net.state_dict(),
            "decision_threshold": 0.5,
        },
        r_path,
    )

    # 2. MobileNetV3-Large in plain weights-only state_dict format
    torch.manual_seed(123)
    m_adapter = get_adapter("mobilenetv3_large")
    m_net = m_adapter.build_model()
    with torch.no_grad():
        m_net.classifier[-1].weight.zero_()
        m_net.classifier[-1].bias.fill_(-1.1)  # Deterministic negative logit -> ~0.2497 (REAL)
    m_path = artifacts_dir / "mobilenet" / "weights_only.pt"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m_net.state_dict(), m_path)

    return {
        "artifacts_root": artifacts_dir,
        "resnet50_rel": "resnet50/best_model.pt",
        "resnet50_path": r_path,
        "resnet50_sha": compute_sha256(r_path),
        "mobilenet_rel": "mobilenet/weights_only.pt",
        "mobilenet_path": m_path,
        "mobilenet_sha": compute_sha256(m_path),
    }


@pytest.fixture()
def configured_app_client(
    tmp_path: Path,
    resnet50_fixture_checkpoint: dict[str, Any],
) -> tuple[TestClient, Settings]:
    """FastAPI TestClient backed by isolated SQLite DB and fixture manifest."""
    artifacts_root: Path = resnet50_fixture_checkpoint["artifacts_root"]
    manifest_path = tmp_path / "manifest.json"
    manifest_data = {
        "schema_version": "1.0",
        "models": [
            {
                "model_id": "resnet50-b00-seed42",
                "display_name": "ResNet50",
                "architecture": "resnet50",
                "short_description": "Strong baseline, well-studied",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": 22,
                "checkpoint_path": resnet50_fixture_checkpoint["resnet50_rel"],
                "checkpoint_sha256": resnet50_fixture_checkpoint["resnet50_sha"],
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
            },
            {
                "model_id": "mobilenetv3-large-b00-seed42",
                "display_name": "MobileNetV3-Large",
                "architecture": "mobilenetv3_large",
                "short_description": "Lightweight & efficient",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": 10,
                "checkpoint_path": resnet50_fixture_checkpoint["mobilenet_rel"],
                "checkpoint_sha256": resnet50_fixture_checkpoint["mobilenet_sha"],
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
            },
            {
                "model_id": "densenet121-b00-seed42",
                "display_name": "DenseNet121",
                "architecture": "densenet121",
                "short_description": "Feature reuse & robust",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": None,
                "checkpoint_path": "densenet/missing.pt",
                "checkpoint_sha256": None,
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
            },
            {
                "model_id": "convnext-tiny-b00-seed42",
                "display_name": "ConvNeXt-Tiny",
                "architecture": "convnext_tiny",
                "short_description": "Modern CNN with strong accuracy",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": None,
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    db_path = tmp_path / "test_cifaker.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        model_manifest=str(manifest_path),
        artifacts_root=str(artifacts_root),
        device="cpu",
        model_cache_capacity=1,
        max_image_bytes=2 * 1024 * 1024,
        max_image_pixels=2_000_000,
        max_image_dimension=4096,
        demo_mode=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
