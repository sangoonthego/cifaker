"""Validate available models by loading checkpoints and executing a synthetic forward pass.

Reports unavailable models honestly without substituting random weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.ml.inference_engine import InferenceEngine  # noqa: E402
from app.ml.registry import ModelRegistry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate available registered Cifaker models.")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--artifacts-root", type=Path, default=None)
    args = parser.parse_args()

    kwargs: dict[str, Any] = {"demo_mode": False}
    if args.manifest is not None:
        kwargs["model_manifest"] = str(args.manifest)
    if args.artifacts_root is not None:
        kwargs["artifacts_root"] = str(args.artifacts_root)

    settings = Settings(**kwargs)
    registry = ModelRegistry(settings)
    engine = InferenceEngine(settings, registry)

    rng = np.random.default_rng(42)
    synthetic = Image.fromarray(
        rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8), mode="RGB"
    )

    results: list[dict[str, Any]] = []
    for entry in registry.list_models():
        if not entry.is_available_for_real_inference:
            results.append(
                {
                    "model_id": entry.model_id,
                    "status": "SKIPPED_UNAVAILABLE",
                    "availability": entry.availability,
                    "reason": entry.availability_reason,
                }
            )
            continue

        exe = engine.predict_sync(
            rgb_image=synthetic,
            image_sha256="synthetic_validation_probe",
            model_id=entry.model_id,
        )
        results.append(
            {
                "model_id": entry.model_id,
                "status": "VERIFIED",
                "device": exe.device,
                "raw_logit": exe.raw_logit,
                "ai_score": exe.ai_score,
                "label": exe.label,
                "model_load_time_ms": exe.model_load_time_ms,
                "inference_time_ms": exe.inference_time_ms,
            }
        )

    print(
        json.dumps(
            {
                "device": str(engine.device),
                "validated_count": sum(1 for r in results if r["status"] == "VERIFIED"),
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
