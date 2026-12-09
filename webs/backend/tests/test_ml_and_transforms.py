"""Unit tests for ML adapters, checkpoint formats, preprocessing, caching, and M2 transformations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from app.core.config import Settings
from app.core.exceptions import (
    CorruptImageError,
    ImageTooLargeError,
    UnsupportedImageError,
)
from app.ml.adapters import get_adapter
from app.ml.loader import ModelCache, extract_state_dict, inspect_checkpoint_file
from app.ml.preprocessing import preprocess_image, validate_and_decode_image
from app.ml.registry import ModelRegistry
from app.ml.transformations import apply_transformation, build_transformation_spec
from tests.conftest import make_test_image_bytes, sha256_bytes


def test_all_four_adapters_single_logit_and_output_conversion() -> None:
    for arch in ("resnet50", "mobilenetv3_large", "densenet121", "convnext_tiny"):
        adapter = get_adapter(arch)
        model = adapter.build_model()
        assert not model.training
        x = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
        with torch.inference_mode():
            logits = model(x)
        assert logits.shape == (1, 1)

    adapter = get_adapter("resnet50")
    out_pos = adapter.convert_logits(torch.tensor([[2.0]]), threshold=0.5)
    expected = 1.0 / (1.0 + math.exp(-2.0))
    assert math.isclose(out_pos.ai_score, expected, rel_tol=1e-7)
    assert math.isclose(out_pos.real_score, 1.0 - expected, rel_tol=1e-7)
    assert out_pos.label == "FAKE"

    # Threshold override flips decision without altering raw logit or score
    out_high_thresh = adapter.convert_logits(torch.tensor([[2.0]]), threshold=0.95)
    assert math.isclose(out_high_thresh.ai_score, expected, rel_tol=1e-7)
    assert out_high_thresh.label == "REAL"


def test_preprocessing_preserves_original_bytes_and_validates_safety(tmp_path: Path) -> None:
    settings = Settings(
        max_image_bytes=512 * 1024,
        max_image_pixels=500_000,
        max_image_dimension=1000,
    )
    raw = make_test_image_bytes(width=160, height=120, fmt="PNG", seed=7)
    validated = validate_and_decode_image(raw, "../evil/path/sample.png", settings)
    assert validated.filename == "sample.png"
    assert validated.image_format == "PNG"
    assert validated.width == 160
    assert validated.height == 120
    assert validated.size_bytes == len(raw)
    assert validated.sha256 == sha256_bytes(raw)

    spec = get_adapter("resnet50").default_preprocessing()
    tensor = preprocess_image(validated.rgb_image, spec)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32

    # Corrupt bytes rejected
    with pytest.raises(CorruptImageError):
        validate_and_decode_image(b"not-an-image-at-all", "fake.jpg", settings)

    # Empty bytes rejected
    with pytest.raises(CorruptImageError):
        validate_and_decode_image(b"", "empty.jpg", settings)

    # Oversized file rejected
    with pytest.raises(ImageTooLargeError):
        validate_and_decode_image(b"\x00" * (settings.max_image_bytes + 1), "big.jpg", settings)

    # Unsupported format (GIF) rejected even if named .jpg
    import io

    from PIL import Image

    gif_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(gif_buf, format="GIF")
    with pytest.raises(UnsupportedImageError):
        validate_and_decode_image(gif_buf.getvalue(), "disguised.jpg", settings)

    # Excessive dimension rejected
    tall_bytes = make_test_image_bytes(width=1200, height=64, fmt="PNG")
    with pytest.raises(ImageTooLargeError):
        validate_and_decode_image(tall_bytes, "too_wide.png", settings)


def test_checkpoint_formats_inspection_and_lru_cache_eviction(
    tmp_path: Path,
    resnet50_fixture_checkpoint: dict[str, Any],
) -> None:
    # 1. Inspect `best_model.pt` dict format
    insp_best = inspect_checkpoint_file(resnet50_fixture_checkpoint["resnet50_path"], "resnet50")
    assert insp_best.format_kind == "best_model_checkpoint"
    assert insp_best.weights_key == "model_state_dict"
    assert insp_best.checkpoint_epoch == 22
    assert insp_best.head_shape == (1, 2048)

    # 2. Inspect plain weights-only state_dict
    insp_plain = inspect_checkpoint_file(
        resnet50_fixture_checkpoint["mobilenet_path"], "mobilenetv3_large"
    )
    assert insp_plain.format_kind == "plain_state_dict"
    assert insp_plain.loaded_with_weights_only is True
    assert insp_plain.head_shape == (1, 1280)

    # 3. Inspect full resumable training checkpoint (`best_model_state_dict` preferred)
    resumable_path = tmp_path / "last_checkpoint.pt"
    r_net = get_adapter("resnet50").build_model()
    torch.save(
        {
            "epoch": 27,
            "best_epoch": 22,
            "model_state_dict": r_net.state_dict(),
            "best_model_state_dict": r_net.state_dict(),
            "optimizer_state_dict": {"state": {}, "param_groups": []},
            "scaler_state_dict": {},
        },
        resumable_path,
    )
    payload = torch.load(resumable_path, map_location="cpu", weights_only=False)
    _, kind, key = extract_state_dict(payload, prefer_best=True)
    assert kind == "resumable_checkpoint"
    assert key == "best_model_state_dict"

    # 4. Registry path traversal protection & SHA-256 mismatch detection
    manifest_p = tmp_path / "bad_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "traversal-attempt",
                        "architecture": "resnet50",
                        "checkpoint_path": "../../outside.pt",
                    },
                    {
                        "model_id": "bad-sha",
                        "architecture": "resnet50",
                        "checkpoint_path": resnet50_fixture_checkpoint["resnet50_rel"],
                        "checkpoint_sha256": "0" * 64,
                    },
                    {
                        "model_id": "ok-r50",
                        "architecture": "resnet50",
                        "checkpoint_path": resnet50_fixture_checkpoint["resnet50_rel"],
                        "checkpoint_sha256": resnet50_fixture_checkpoint["resnet50_sha"],
                    },
                    {
                        "model_id": "ok-mob",
                        "architecture": "mobilenetv3_large",
                        "checkpoint_path": resnet50_fixture_checkpoint["mobilenet_rel"],
                        "checkpoint_sha256": resnet50_fixture_checkpoint["mobilenet_sha"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry(
        Settings(
            model_manifest=str(manifest_p),
            artifacts_root=str(resnet50_fixture_checkpoint["artifacts_root"]),
        )
    )
    assert reg.get_model("traversal-attempt").availability == "invalid_artifact"
    assert reg.get_model("bad-sha").availability == "invalid_artifact"
    assert reg.get_model("ok-r50").availability == "available"

    # 5. Bounded LRU cache capacity=1 evicts old model cleanly
    cache = ModelCache(capacity=1)
    _, hit1, _ = cache.get_or_load(reg.get_model("ok-r50"), torch.device("cpu"))
    assert hit1 is False
    _, hit2, _ = cache.get_or_load(reg.get_model("ok-r50"), torch.device("cpu"))
    assert hit2 is True
    assert cache.cached_model_ids() == ["ok-r50"]

    _, hit3, _ = cache.get_or_load(reg.get_model("ok-mob"), torch.device("cpu"))
    assert hit3 is False
    assert cache.cached_model_ids() == ["ok-mob"]


def test_m2_transformations_preserve_original_and_match_protocol() -> None:
    raw = make_test_image_bytes(width=200, height=100, fmt="PNG", seed=99)
    validated = validate_and_decode_image(raw, "orig.png", Settings())
    orig_pixels_before = validated.rgb_image.tobytes()

    # M2 JPEG Q75 keeps native dimensions and subsampling=0
    jpeg_spec = build_transformation_spec(preset="jpeg_q75")
    assert jpeg_spec.is_experimental is False
    assert jpeg_spec.params_dict()["subsampling"] == 0
    jpeg_out = apply_transformation(validated.rgb_image, jpeg_spec, include_preview=True)
    assert (jpeg_out.width, jpeg_out.height) == (200, 100)
    assert jpeg_out.preview_data_url.startswith("data:image/png;base64,")

    # M2 Resolution 0.50x scales with Python round + BILINEAR
    res_spec = build_transformation_spec(preset="res_050")
    assert res_spec.is_experimental is False
    res_out = apply_transformation(validated.rgb_image, res_spec, include_preview=False)
    assert (res_out.width, res_out.height) == (100, 50)

    # Combined transform is explicitly marked experimental
    comb_spec = build_transformation_spec(jpeg_quality=75, resolution_scale=0.5)
    assert comb_spec.is_experimental is True
    comb_out = apply_transformation(validated.rgb_image, comb_spec, include_preview=False)
    assert (comb_out.width, comb_out.height) == (100, 50)

    # Original image object untouched
    assert validated.rgb_image.tobytes() == orig_pixels_before
