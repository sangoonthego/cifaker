"""Audit registered model checkpoints and report existence, SHA-256, format, and head compatibility.

Usage:
    python scripts/audit_checkpoints.py --manifest ../model_artifacts/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.ml.adapters import get_adapter  # noqa: E402
from app.ml.loader import inspect_checkpoint_file  # noqa: E402
from app.ml.registry import ModelRegistry  # noqa: E402


def audit_manifest(manifest_path: Path | None, artifacts_root: Path | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if manifest_path is not None:
        kwargs["model_manifest"] = str(manifest_path)
    if artifacts_root is not None:
        kwargs["artifacts_root"] = str(artifacts_root)
    settings = Settings(**kwargs)
    registry = ModelRegistry(settings)

    report_items: list[dict[str, Any]] = []
    for entry in registry.list_models():
        adapter = get_adapter(entry.architecture)
        item: dict[str, Any] = {
            "model_id": entry.model_id,
            "architecture": entry.architecture,
            "experiment_id": entry.experiment_id,
            "seed": entry.seed,
            "availability": entry.availability,
            "availability_reason": entry.availability_reason,
            "file_exists": bool(
                entry.checkpoint_resolved_path and entry.checkpoint_resolved_path.is_file()
            ),
            "file_size_bytes": entry.file_size_bytes,
            "sha256": entry.actual_sha256,
            "expected_head": adapter.expected_head_description,
            "contract_verified": entry.contract_verified,
            "inspection": None,
            "load_compatible": False,
        }
        if entry.checkpoint_resolved_path and entry.checkpoint_resolved_path.is_file():
            try:
                insp = inspect_checkpoint_file(entry.checkpoint_resolved_path, entry.architecture)
                expected_shape = (1, adapter.expected_head_in_features)
                item["inspection"] = {
                    "format_kind": insp.format_kind,
                    "weights_key": insp.weights_key,
                    "num_tensors": insp.num_tensors,
                    "loaded_with_weights_only": insp.loaded_with_weights_only,
                    "checkpoint_epoch": insp.checkpoint_epoch,
                    "decision_threshold": insp.decision_threshold,
                    "head_shape": list(insp.head_shape) if insp.head_shape else None,
                }
                item["load_compatible"] = insp.head_shape == expected_shape
            except Exception as exc:
                item["inspection"] = {"error": f"{type(exc).__name__}: {exc}"}
        report_items.append(item)

    return {
        "manifest_source": registry.manifest_source,
        "artifacts_root": str(settings.resolved_artifacts_root),
        "total_models": len(report_items),
        "available_models": sum(1 for r in report_items if r["availability"] == "available"),
        "models": report_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Cifaker / ProofLens model checkpoints.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest JSON.")
    parser.add_argument(
        "--artifacts-root", type=Path, default=None, help="Trusted artifacts root directory."
    )
    args = parser.parse_args()
    result = audit_manifest(args.manifest, args.artifacts_root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
