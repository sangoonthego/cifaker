"""Prepare deterministic fixture checkpoints inside gitignored `webs/runtime/cache/e2e_fixture/`
strictly for automated Playwright E2E and visual validation runs.

These fixture weights are NOT trained research checkpoints and must never be used for
scientific evaluation or committed to source control.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WEBS_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.adapters import get_adapter  # noqa: E402
from app.ml.registry import compute_sha256  # noqa: E402


def main() -> int:
    out_root = WEBS_ROOT / "runtime" / "cache" / "e2e_fixture"
    artifacts_dir = out_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic ResNet50 fixture checkpoint in verified `best_model.pt` format
    torch.manual_seed(42)
    r_net = get_adapter("resnet50").build_model()
    with torch.no_grad():
        r_net.fc.weight.zero_()
        r_net.fc.bias.fill_(1.35)  # sigmoid(1.35) ≈ 0.7941
    r_path = artifacts_dir / "resnet50" / "b00" / "seed_42" / "best_model.pt"
    r_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "identity": {"architecture": "resnet50", "experiment_id": "B00", "seed": 42},
            "epoch": 22,
            "dev_macro_f1": 0.9951,
            "model_state_dict": r_net.state_dict(),
            "decision_threshold": 0.5,
        },
        r_path,
    )

    # 2. Deterministic MobileNetV3-Large fixture checkpoint in plain weights-only format
    torch.manual_seed(123)
    m_net = get_adapter("mobilenetv3_large").build_model()
    with torch.no_grad():
        m_net.classifier[-1].weight.zero_()
        m_net.classifier[-1].bias.fill_(-0.95)  # sigmoid(-0.95) ≈ 0.2789
    m_path = artifacts_dir / "mobilenetv3_large" / "b00" / "seed_42" / "best_model.pt"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m_net.state_dict(), m_path)

    manifest = {
        "schema_version": "1.0",
        "description": "E2E fixture-only manifest (non-research synthetic weights).",
        "models": [
            {
                "model_id": "resnet50-b00-seed42",
                "display_name": "ResNet50",
                "architecture": "resnet50",
                "short_description": "Strong baseline, well-studied",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": 22,
                "checkpoint_path": "resnet50/b00/seed_42/best_model.pt",
                "checkpoint_sha256": compute_sha256(r_path),
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
                "notes": "Synthetic fixture weights for automated E2E validation only.",
            },
            {
                "model_id": "mobilenetv3-large-b00-seed42",
                "display_name": "MobileNetV3-Large",
                "architecture": "mobilenetv3_large",
                "short_description": "Lightweight & efficient",
                "experiment_id": "B00",
                "seed": 42,
                "checkpoint_epoch": 10,
                "checkpoint_path": "mobilenetv3_large/b00/seed_42/best_model.pt",
                "checkpoint_sha256": compute_sha256(m_path),
                "dataset_release": "genimage-120k-v1",
                "input_size": [224, 224],
                "decision_threshold": 0.5,
                "calibrated": False,
                "default_for_architecture": True,
                "notes": "Synthetic fixture weights for automated E2E validation only.",
            },
            {
                "model_id": "densenet121-b00-seed42",
                "display_name": "DenseNet121",
                "architecture": "densenet121",
                "short_description": "Feature reuse & robust",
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
                "notes": "Intentionally unavailable to test honest missing-checkpoint UI.",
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
                "notes": "Intentionally unavailable to test honest missing-checkpoint UI.",
            },
        ],
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    db_path = out_root / "e2e.db"
    if db_path.exists():
        db_path.unlink()

    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "artifacts_root": str(artifacts_dir),
                "database_url": f"sqlite:///{db_path.as_posix()}",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
