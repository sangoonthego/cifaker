"""Verify numerical prediction parity between the backend InferenceEngine and archived predictions.

Only operates on authorized development or external sample images (never locked test splits).

Usage:
    python scripts/verify_prediction_parity.py \\
      --model-id resnet50-b00-seed42 \\
      --reference-json path/to/dev_reference_predictions.json \\
      --tolerance 1e-4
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
from app.ml.inference_engine import InferenceEngine  # noqa: E402
from app.ml.preprocessing import validate_and_decode_image  # noqa: E402
from app.ml.registry import ModelRegistry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify backend prediction parity.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--reference-json",
        type=Path,
        required=True,
        help="JSON list of {image_path, expected_ai_score, expected_label} entries.",
    )
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    settings = Settings(demo_mode=False)
    registry = ModelRegistry(settings)
    engine = InferenceEngine(settings, registry)
    refs: list[dict[str, Any]] = json.loads(args.reference_json.read_text(encoding="utf-8"))

    max_abs_diff = 0.0
    mismatches = 0
    details: list[dict[str, Any]] = []

    for item in refs:
        img_path = Path(item["image_path"])
        validated = validate_and_decode_image(img_path.read_bytes(), img_path.name, settings)
        exe = engine.predict_sync(validated.rgb_image, validated.sha256, args.model_id)
        exp_score = float(item["expected_ai_score"])
        exp_label = str(item["expected_label"]).upper()
        diff = abs(exe.ai_score - exp_score)
        max_abs_diff = max(max_abs_diff, diff)
        label_match = exe.label == exp_label
        within_tol = diff <= args.tolerance
        if not (label_match and within_tol):
            mismatches += 1
        details.append(
            {
                "image": img_path.name,
                "expected_ai_score": exp_score,
                "actual_ai_score": exe.ai_score,
                "abs_diff": diff,
                "label_match": label_match,
                "within_tolerance": within_tol,
            }
        )

    print(
        json.dumps(
            {
                "model_id": args.model_id,
                "device": str(engine.device),
                "tolerance": args.tolerance,
                "samples_checked": len(refs),
                "max_abs_diff": max_abs_diff,
                "mismatches": mismatches,
                "passed": mismatches == 0,
                "details": details,
            },
            indent=2,
        )
    )
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
