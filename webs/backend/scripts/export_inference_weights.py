"""Export a clean weights-only inference artifact from a trusted research checkpoint.

Never modifies or overwrites the original research checkpoint file.

Usage:
    python scripts/export_inference_weights.py \\
      --input D:\\path\\to\\best_model.pt \\
      --output ..\\model_artifacts\\resnet50\\b00\\seed_42\\best_model.pt \\
      --architecture resnet50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.adapters import get_adapter  # noqa: E402
from app.ml.loader import extract_state_dict, load_trusted_checkpoint_payload  # noqa: E402
from app.ml.registry import compute_sha256  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a weights-only inference state_dict from a trusted research checkpoint."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Source trusted checkpoint (.pt)."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output inference weights path.")
    parser.add_argument(
        "--architecture",
        type=str,
        required=True,
        choices=["resnet50", "mobilenetv3_large", "densenet121", "convnext_tiny"],
    )
    args = parser.parse_args()

    src = args.input.resolve()
    dst = args.output.resolve()
    if src == dst:
        raise ValueError("Output path must differ from source research checkpoint path.")
    if not src.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {src}")

    payload, src_weights_only = load_trusted_checkpoint_payload(src, torch.device("cpu"))
    state_dict, fmt_kind, weights_key = extract_state_dict(payload, prefer_best=True)

    adapter = get_adapter(args.architecture)
    model = adapter.build_model()
    adapter.load_weights(model, state_dict)

    dst.parent.mkdir(parents=True, exist_ok=True)
    clean_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(clean_state, dst)

    # Verify round-trip with strict weights_only=True
    reloaded = torch.load(dst, map_location="cpu", weights_only=True)
    adapter.load_weights(adapter.build_model(), reloaded)

    summary = {
        "source_format": fmt_kind,
        "source_weights_key": weights_key,
        "source_weights_only": src_weights_only,
        "architecture": args.architecture,
        "output_path": str(dst),
        "output_size_bytes": dst.stat().st_size,
        "output_sha256": compute_sha256(dst),
        "weights_only_verified": True,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
