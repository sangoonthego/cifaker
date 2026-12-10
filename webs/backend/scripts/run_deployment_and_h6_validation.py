"""Execute Phase J (12-fixture historical H6 parity audit) and 6-model deployment validation.

Runs completely on CPU FP32 with isolated temporary SQLite databases (never modifies
production `webs/runtime/database/cifaker.db` or historical research artifacts).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
import torchvision
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WEBS_ROOT = BACKEND_ROOT.parent
REPO_ROOT = WEBS_ROOT.parent

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.ml.adapters import get_adapter  # noqa: E402
from app.ml.inference_engine import InferenceEngine  # noqa: E402
from app.ml.loader import extract_state_dict, inspect_checkpoint_file, load_trusted_checkpoint_payload  # noqa: E402
from app.ml.preprocessing import validate_and_decode_image  # noqa: E402
from app.ml.registry import ModelRegistry, compute_sha256  # noqa: E402

EV_DIR = WEBS_ROOT / "runtime" / "research" / "recovered_drive_evidence" / "seed_42_e22b09d907d6701c"
BUNDLE_ZIP = EV_DIR / "web_parity_bundle.zip"
FREEZE_JSON = EV_DIR / "seed42_evaluation_freeze.json"
RECOVERY_JSON = EV_DIR / "_checkpoint_recovery_verified.json"

SIX_MODEL_IDS = [
    "resnet50-b11-ls-ft-seed42",
    "resnet50-b00-seed42",
    "resnet50-b10-seed42",
    "resnet50-b01-seed42",
    "resnet50-b11-seed42",
    "resnet50-b11-ft-seed42",
]


def canonical_fingerprint(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return compute_sha256(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return compute_sha256(path)


def stable_sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))


def state_dict_sha256_h6(state: dict[str, torch.Tensor]) -> str:
    """Exact original H6 state_dict_sha256 algorithm from web_parity_bundle/run_backend_audit.py."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        header = json.dumps([key, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update(header.encode("utf-8"))
        digest.update(b"\n")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def format_display_percent(score: float) -> str:
    c = min(1.0, max(0.0, score))
    if c > 0.999:
        return ">99.9%"
    if 0.0 < c < 0.001:
        return "<0.1%"
    return f"{c * 100.0:.1f}%"


def run_historical_h6_12_fixture_audit(session_dir: Path) -> dict[str, Any]:
    """Execute the complete 12-fixture historical H6 audit against resnet50-b00-seed42."""
    bundle_sha = compute_sha256(BUNDLE_ZIP)
    settings = Settings(demo_mode=False, device="cpu")
    registry = ModelRegistry(settings)
    engine = InferenceEngine(settings, registry)

    with tempfile.TemporaryDirectory(prefix="h6_bundle_extract_") as tmp_extract:
        extract_root = Path(tmp_extract)
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(extract_root)

        reference = json.loads((extract_root / "reference.json").read_text(encoding="utf-8"))
        model_id = reference["identity"]["model_id"]
        assert model_id == "resnet50-b00-seed42"
        entry = registry.ensure_runnable(model_id, allow_demo=False)
        handle, _, _ = engine.cache.get_or_load(entry, engine.device)

        actual_ckpt_sha = compute_sha256(entry.checkpoint_resolved_path)  # type: ignore[arg-type]
        expected_ckpt_sha = reference["identity"]["source_checkpoint_sha256"]
        actual_state_sha = state_dict_sha256_h6(handle.model.state_dict())
        expected_state_sha = reference["identity"]["model_state_sha256"]

        captured: dict[str, torch.Tensor] = {}

        def _pre_hook(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            captured["tensor"] = inputs[0].detach().cpu().contiguous().clone()

        hook = handle.model.register_forward_pre_hook(_pre_hook)

        tmp_db = extract_root / "h6_isolated.db"
        api_app = create_app(
            Settings(demo_mode=False, device="cpu", database_url=f"sqlite:///{tmp_db.as_posix()}")
        )

        prep_rows: list[dict[str, Any]] = []
        inf_rows: list[dict[str, Any]] = []
        api_rows: list[dict[str, Any]] = []

        max_tensor_diff_all = 0.0
        max_logit_diff_all = 0.0
        max_api_logit_diff_all = 0.0
        max_api_prob_diff_all = 0.0
        decision_mismatches = 0
        strict_1e4_passed = 0
        bundle_tol_passed = 0

        try:
            with TestClient(api_app) as client:
                for ref in reference["references"]:
                    sample_id = ref["sample_id"]
                    img_path = extract_root / ref["image_path"]
                    raw_bytes = img_path.read_bytes()
                    actual_img_sha = hashlib.sha256(raw_bytes).hexdigest()
                    img_sha_match = actual_img_sha == ref["image_sha256"]

                    validated = validate_and_decode_image(raw_bytes, img_path.name, settings)
                    captured.clear()
                    exe = engine.predict_sync(
                        validated.rgb_image,
                        validated.sha256,
                        model_id,
                        threshold_override=0.5,
                        inference_mode="raw",
                    )

                    actual_tensor = captured["tensor"]
                    expected_tensor = torch.from_numpy(
                        np.load(extract_root / ref["tensor_path"], allow_pickle=False)
                    )
                    t_diff_tensor = (actual_tensor - expected_tensor).abs()
                    t_max_diff = float(t_diff_tensor.max().item())
                    t_mean_diff = float(t_diff_tensor.mean().item())
                    t_sha = tensor_sha256(actual_tensor)

                    ref_cpu_logit = float(ref["cpu_fp32_logit"])
                    actual_logit = float(exe.raw_logit)  # type: ignore[arg-type]
                    logit_diff = abs(actual_logit - ref_cpu_logit)
                    ref_label = str(ref["cpu_fp32_prediction"])
                    label_match = exe.label == ref_label
                    if not label_match:
                        decision_mismatches += 1

                    # API TestClient call
                    resp = client.post(
                        "/api/v1/predict",
                        files={"image": (img_path.name, raw_bytes, "application/octet-stream")},
                        data={"model_id": model_id, "threshold": "0.5", "inference_mode": "raw"},
                    )
                    assert resp.status_code == 200
                    body = resp.json()
                    pred = body["prediction"]

                    exact_p_fake = stable_sigmoid(actual_logit)
                    api_logit_diff = abs(float(pred["raw_logit"]) - actual_logit)
                    api_prob_diff = abs(float(pred["ai_score"]) - exact_p_fake)

                    max_tensor_diff_all = max(max_tensor_diff_all, t_max_diff)
                    max_logit_diff_all = max(max_logit_diff_all, logit_diff)
                    max_api_logit_diff_all = max(max_api_logit_diff_all, api_logit_diff)
                    max_api_prob_diff_all = max(max_api_prob_diff_all, api_prob_diff)

                    pass_strict = (
                        img_sha_match
                        and list(actual_tensor.shape) == [1, 3, 224, 224]
                        and t_max_diff <= 1e-6
                        and logit_diff <= 1e-4
                        and label_match
                        and body["is_demo"] is False
                        and api_logit_diff <= 1e-6
                        and api_prob_diff <= 1e-6
                    )
                    pass_bundle_tol = (
                        img_sha_match
                        and list(actual_tensor.shape) == [1, 3, 224, 224]
                        and t_max_diff <= float(reference["tolerances"]["tensor_absolute"])
                        and logit_diff <= float(reference["tolerances"]["logit_absolute"])
                        and label_match
                        and body["is_demo"] is False
                        and api_logit_diff <= 1e-6
                        and api_prob_diff <= 1e-6
                    )
                    if pass_strict:
                        strict_1e4_passed += 1
                    if pass_bundle_tol:
                        bundle_tol_passed += 1

                    prep_rows.append(
                        {
                            "fixture_id": sample_id,
                            "image_id": ref["image_id"],
                            "image_sha256_expected": ref["image_sha256"],
                            "image_sha256_actual": actual_img_sha,
                            "tensor_shape": str(list(actual_tensor.shape)),
                            "tensor_dtype": str(actual_tensor.dtype),
                            "tensor_max_abs_diff": t_max_diff,
                            "tensor_mean_abs_diff": t_mean_diff,
                            "tensor_sha256_expected": ref["tensor_sha256"],
                            "tensor_sha256_actual": t_sha,
                            "status": "PASS" if (img_sha_match and t_max_diff <= 1e-6) else "FAIL_DIFF_EXCEEDS_1E6",
                        }
                    )
                    inf_rows.append(
                        {
                            "fixture_id": sample_id,
                            "image_id": ref["image_id"],
                            "ground_truth": ref["ground_truth"],
                            "ref_cpu_logit": ref_cpu_logit,
                            "actual_backend_logit": actual_logit,
                            "abs_logit_diff": logit_diff,
                            "ref_label": ref_label,
                            "actual_label": exe.label,
                            "ai_score": exe.ai_score,
                            "real_score": exe.real_score,
                            "selected_class_score": exe.predicted_class_score,
                            "frontend_display_percent": format_display_percent(exe.predicted_class_score),
                            "status_strict_1e4": "PASS" if pass_strict else "EXCEEDS_1E4",
                            "status_bundle_0_05": "PASS" if pass_bundle_tol else "FAIL",
                        }
                    )
                    api_rows.append(
                        {
                            "fixture_id": sample_id,
                            "http_status": resp.status_code,
                            "is_demo": body["is_demo"],
                            "checkpoint_sha256_match": body["model"]["checkpoint_sha256"] == expected_ckpt_sha,
                            "image_sha256_match": body["image"]["sha256"] == ref["image_sha256"],
                            "api_raw_logit": pred["raw_logit"],
                            "api_ai_score": pred["ai_score"],
                            "api_real_score": pred["real_score"],
                            "api_predicted_class_score": pred["predicted_class_score"],
                            "api_label": pred["label"],
                            "logit_serialization_abs_diff": api_logit_diff,
                            "prob_conversion_abs_diff": api_prob_diff,
                            "status": "PASS" if (api_logit_diff <= 1e-6 and api_prob_diff <= 1e-6 and pred["label"] == ref_label) else "FAIL",
                        }
                    )
        finally:
            hook.remove()

    write_csv(session_dir / "preprocessing_parity.csv", list(prep_rows[0].keys()), prep_rows)
    write_csv(session_dir / "inference_parity.csv", list(inf_rows[0].keys()), inf_rows)
    write_csv(session_dir / "api_parity.csv", list(api_rows[0].keys()), api_rows)

    summary = {
        "session_dir": str(session_dir),
        "bundle_sha256": bundle_sha,
        "fixture_fingerprint": reference["fixture_fingerprint"],
        "reference_environment": reference["environment"],
        "actual_environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "checkpoint_sha256_expected": expected_ckpt_sha,
        "checkpoint_sha256_actual": actual_ckpt_sha,
        "checkpoint_sha256_match": actual_ckpt_sha == expected_ckpt_sha,
        "model_state_sha256_expected": expected_state_sha,
        "model_state_sha256_actual": actual_state_sha,
        "model_state_sha256_match": actual_state_sha == expected_state_sha,
        "fixtures_total": len(inf_rows),
        "fixtures_strict_1e4_passed": strict_1e4_passed,
        "fixtures_bundle_0_05_passed": bundle_tol_passed,
        "decision_mismatches": decision_mismatches,
        "max_tensor_abs_diff": max_tensor_diff_all,
        "max_cpu_fp32_logit_abs_diff": max_logit_diff_all,
        "max_api_logit_serialization_abs_diff": max_api_logit_diff_all,
        "max_api_prob_conversion_abs_diff": max_api_prob_diff_all,
        "status": (
            "ACTUAL_BACKEND_PARITY_SUPPORTED"
            if strict_1e4_passed == len(inf_rows)
            else "BACKEND_PARITY_MISMATCH_REQUIRES_REVIEW"
        ),
        "rows": inf_rows,
    }
    write_json(session_dir / "h6_12fixture_audit_report.json", summary)
    return summary


def run_six_model_deployment_checks(deploy_dir: Path) -> dict[str, Any]:
    """Verify all 6 checkpoints, registry, and Raw vs Calibrated CPU inference through FastAPI."""
    freeze = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    recovery = json.loads(RECOVERY_JSON.read_text(encoding="utf-8"))

    write_json(
        deploy_dir / "checkpoint_download_manifest.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_drive_root": "MyDrive/cifaker/models/Resnet50/genimage-120k-v1/",
            "freeze_fingerprint": freeze["freeze_fingerprint"],
            "checkpoints": recovery,
        },
    )

    settings = Settings(demo_mode=False, device="cpu", model_cache_capacity=2)
    registry = ModelRegistry(settings)
    engine = InferenceEngine(settings, registry)
    adapter = get_adapter("resnet50")

    integrity_rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []

    for mid in SIX_MODEL_IDS:
        entry = registry.ensure_runnable(mid, allow_demo=False)
        ckpt = entry.checkpoint_resolved_path
        assert ckpt is not None
        actual_sha = compute_sha256(ckpt)
        insp = inspect_checkpoint_file(ckpt, "resnet50")
        payload, wo = load_trusted_checkpoint_payload(ckpt, torch.device("cpu"))
        disk_sd, fmt, wkey = extract_state_dict(payload, prefer_best=True)
        disk_clean = adapter._strip_module_prefix(disk_sd)

        handle, _, load_ms = engine.cache.get_or_load(entry, engine.device)
        loaded_sd = handle.model.state_dict()
        disk_state_sha = state_dict_sha256_h6(disk_clean)
        loaded_state_sha = state_dict_sha256_h6(loaded_sd)

        integrity_rows.append(
            {
                "model_id": mid,
                "experiment_id": entry.experiment_id,
                "seed": entry.seed,
                "checkpoint_epoch": entry.checkpoint_epoch,
                "checkpoint_path": entry.checkpoint_rel_path,
                "file_size_bytes": ckpt.stat().st_size,
                "expected_sha256": entry.expected_sha256,
                "actual_sha256": actual_sha,
                "sha256_exact_match": actual_sha == entry.expected_sha256,
                "format_kind": fmt,
                "weights_key": wkey,
                "weights_only_loaded": wo,
                "num_tensors": insp.num_tensors,
                "head_shape": list(insp.head_shape) if insp.head_shape else None,
                "disk_state_sha256": disk_state_sha,
                "loaded_state_sha256": loaded_state_sha,
                "loaded_state_exact_match": disk_state_sha == loaded_state_sha,
                "eval_mode": not handle.model.training,
                "load_time_ms": round(load_ms, 2),
            }
        )
        registry_rows.append(
            {
                "model_id": entry.model_id,
                "display_name": entry.display_name,
                "experiment_id": entry.experiment_id,
                "seed": entry.seed,
                "checkpoint_epoch": entry.checkpoint_epoch,
                "availability": entry.availability,
                "is_default": entry.is_default,
                "default_for_architecture": entry.default_for_architecture,
                "calibration_available": entry.calibration_available,
                "frozen_temperature": entry.frozen_temperature,
                "decision_threshold": entry.decision_threshold,
                "training_strategy": entry.training_strategy,
            }
        )

    write_json(
        deploy_dir / "checkpoint_integrity_report.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "all_six_sha256_exact": all(r["sha256_exact_match"] for r in integrity_rows),
            "all_six_state_exact": all(r["loaded_state_exact_match"] for r in integrity_rows),
            "all_six_weights_only": all(r["weights_only_loaded"] for r in integrity_rows),
            "all_six_eval_mode": all(r["eval_mode"] for r in integrity_rows),
            "models": integrity_rows,
        },
    )
    write_json(
        deploy_dir / "model_registry_validation.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_source": registry.manifest_source,
            "default_model_id": registry.default_model_id,
            "total_registered": len(registry.list_models()),
            "total_available": sum(1 for e in registry.list_models() if e.is_available_for_real_inference),
            "six_resnet50_models": registry_rows,
        },
    )

    # Research evidence registry with SHA-256 of all recovered Drive reports
    ev_files = [
        "integrated_research_report.json",
        "integrated_completion_receipt.json",
        "evidence_registry.json",
        "seed42_evaluation_freeze.json",
        "frozen_calibration_parameters.csv",
        "h5_domain_shift_report.json",
        "external_evaluation_report.json",
        "pilot_evaluation_report.json",
        "representation_analysis_report.json",
        "d4_sensitivity_report.json",
        "h6_inference_parity_report.json",
        "web_parity_bundle.zip",
        "pilot_protocol.json",
    ]
    ev_inventory = {}
    for fname in ev_files:
        p = EV_DIR / fname
        ev_inventory[fname] = {
            "exists": p.is_file(),
            "size_bytes": p.stat().st_size if p.is_file() else None,
            "sha256": compute_sha256(p) if p.is_file() else None,
        }
    write_json(
        deploy_dir / "research_evidence_registry.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verified_fingerprints": {
                "integrated_research_report": "37bb121f2b7fe6ff09dae30bec13caa1c7f1833496922cb6c0fd9205e70315e4",
                "d4_sensitivity_report": "c5594856dc8fd3c1eecd7658a0f1ab76580a3c92f5e8e58cec528f5d7e927624",
                "h6_inference_parity_report": "eb5babeb2ba6a5c3cecaee1ef47b4ce9f019b95eb1d9d92c8b83709829cb470e",
                "seed42_evaluation_freeze": freeze["freeze_fingerprint"],
            },
            "recovered_files": ev_inventory,
        },
    )

    # Smoke tests & Raw vs Calibrated comparison across ALL 6 models on authorized diagnostic sample
    diag_img_path = WEBS_ROOT / "frontend" / "public" / "samples" / "landscape.jpg"
    diag_bytes = diag_img_path.read_bytes()
    diag_sha = hashlib.sha256(diag_bytes).hexdigest()

    smoke_rows: list[dict[str, Any]] = []
    comparison_csv_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="deploy_smoke_db_") as tmpdir:
        tmp_db = Path(tmpdir) / "smoke.db"
        app = create_app(
            Settings(
                demo_mode=False,
                device="cpu",
                model_cache_capacity=2,
                database_url=f"sqlite:///{tmp_db.as_posix()}",
            )
        )
        with TestClient(app) as client:
            for mid in SIX_MODEL_IDS:
                r_raw = client.post(
                    "/api/v1/predict",
                    files={"image": ("landscape.jpg", diag_bytes, "image/jpeg")},
                    data={"model_id": mid, "inference_mode": "raw"},
                )
                r_cal = client.post(
                    "/api/v1/predict",
                    files={"image": ("landscape.jpg", diag_bytes, "image/jpeg")},
                    data={"model_id": mid, "inference_mode": "calibrated"},
                )
                assert r_raw.status_code == 200 and r_cal.status_code == 200
                b_raw = r_raw.json()
                b_cal = r_cal.json()
                p_raw = b_raw["prediction"]
                p_cal = b_cal["prediction"]

                z = float(p_raw["raw_logit"])
                t_val = float(p_cal["temperature"])
                decision_match = p_raw["label"] == p_cal["label"]
                math_ok = (
                    abs(float(p_raw["ai_score"]) - stable_sigmoid(z)) <= 1e-5
                    and abs(float(p_cal["ai_score"]) - stable_sigmoid(z / t_val)) <= 1e-5
                    and abs(float(p_cal["raw_logit"]) - z) <= 1e-6
                    and decision_match
                )

                smoke_rows.append(
                    {
                        "model_id": mid,
                        "experiment_id": b_raw["model"]["experiment_id"],
                        "checkpoint_sha256": b_raw["model"]["checkpoint_sha256"],
                        "device": b_raw["execution"]["device"],
                        "diagnostic_input": "webs/frontend/public/samples/landscape.jpg",
                        "diagnostic_input_sha256": diag_sha,
                        "raw": {
                            "raw_logit": p_raw["raw_logit"],
                            "label": p_raw["label"],
                            "ai_score": p_raw["ai_score"],
                            "real_score": p_raw["real_score"],
                            "predicted_class_score": p_raw["predicted_class_score"],
                            "display_percent": format_display_percent(p_raw["predicted_class_score"]),
                            "temperature": p_raw["temperature"],
                            "inference_time_ms": b_raw["execution"]["inference_time_ms"],
                        },
                        "calibrated": {
                            "raw_logit": p_cal["raw_logit"],
                            "label": p_cal["label"],
                            "ai_score": p_cal["ai_score"],
                            "real_score": p_cal["real_score"],
                            "predicted_class_score": p_cal["predicted_class_score"],
                            "display_percent": format_display_percent(p_cal["predicted_class_score"]),
                            "temperature": p_cal["temperature"],
                            "inference_time_ms": b_cal["execution"]["inference_time_ms"],
                        },
                        "decision_parity_at_0_5": decision_match,
                        "status": "PASS" if math_ok else "FAIL",
                    }
                )
                comparison_csv_rows.append(
                    {
                        "model_id": mid,
                        "experiment_id": b_raw["model"]["experiment_id"],
                        "checkpoint_sha256": b_raw["model"]["checkpoint_sha256"],
                        "diagnostic_input": "landscape.jpg",
                        "device": b_raw["execution"]["device"],
                        "raw_logit": p_raw["raw_logit"],
                        "raw_label": p_raw["label"],
                        "raw_ai_score": p_raw["ai_score"],
                        "raw_real_score": p_raw["real_score"],
                        "raw_predicted_class_score": p_raw["predicted_class_score"],
                        "raw_latency_ms": b_raw["execution"]["inference_time_ms"],
                        "frozen_temperature": p_cal["temperature"],
                        "cal_label": p_cal["label"],
                        "cal_ai_score": p_cal["ai_score"],
                        "cal_real_score": p_cal["real_score"],
                        "cal_predicted_class_score": p_cal["predicted_class_score"],
                        "cal_latency_ms": b_cal["execution"]["inference_time_ms"],
                        "decision_parity_at_0_5": decision_match,
                        "status": "PASS" if math_ok else "FAIL",
                    }
                )

    write_json(
        deploy_dir / "inference_smoke_test_results.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": (
                "Authorized diagnostic image smoke test (webs/frontend/public/samples/landscape.jpg). "
                "Verifies genuine CPU FP32 inference, distinct checkpoint outputs, and exact single-sigmoid "
                "raw vs frozen-temperature scaling; NOT classification-accuracy evaluation."
            ),
            "all_passed": all(r["status"] == "PASS" for r in smoke_rows),
            "results": smoke_rows,
        },
    )
    write_csv(
        deploy_dir / "raw_calibrated_comparison.csv",
        list(comparison_csv_rows[0].keys()),
        comparison_csv_rows,
    )
    return {
        "deploy_dir": str(deploy_dir),
        "all_integrity_passed": all(r["sha256_exact_match"] and r["loaded_state_exact_match"] for r in integrity_rows),
        "all_smoke_passed": all(r["status"] == "PASS" for r in smoke_rows),
        "smoke_rows": smoke_rows,
    }


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    nonce = hashlib.sha256(f"{ts}|multimodel_deploy".encode()).hexdigest()[:8]
    session_id = f"{ts}_{nonce}"

    h6_dir = WEBS_ROOT / "runtime" / "research" / "h6_actual_web_backend_parity" / f"{session_id}_12fixtures"
    deploy_dir = WEBS_ROOT / "runtime" / "research" / "multi_model_deployment" / session_id
    h6_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    h6_summary = run_historical_h6_12_fixture_audit(h6_dir)
    deploy_summary = run_six_model_deployment_checks(deploy_dir)

    print(
        json.dumps(
            {
                "session_id": session_id,
                "h6_session_dir": str(h6_dir),
                "deploy_session_dir": str(deploy_dir),
                "h6": {
                    "status": h6_summary["status"],
                    "checkpoint_sha256_match": h6_summary["checkpoint_sha256_match"],
                    "model_state_sha256_match": h6_summary["model_state_sha256_match"],
                    "model_state_sha256_actual": h6_summary["model_state_sha256_actual"],
                    "fixtures_total": h6_summary["fixtures_total"],
                    "strict_1e4_passed": h6_summary["fixtures_strict_1e4_passed"],
                    "bundle_0_05_passed": h6_summary["fixtures_bundle_0_05_passed"],
                    "decision_mismatches": h6_summary["decision_mismatches"],
                    "max_tensor_abs_diff": h6_summary["max_tensor_abs_diff"],
                    "max_cpu_fp32_logit_abs_diff": h6_summary["max_cpu_fp32_logit_abs_diff"],
                    "max_api_logit_diff": h6_summary["max_api_logit_serialization_abs_diff"],
                    "max_api_prob_diff": h6_summary["max_api_prob_conversion_abs_diff"],
                },
                "deploy": {
                    "all_integrity_passed": deploy_summary["all_integrity_passed"],
                    "all_smoke_passed": deploy_summary["all_smoke_passed"],
                    "smoke_summary": [
                        {
                            "model_id": r["model_id"],
                            "raw_logit": r["raw"]["raw_logit"],
                            "raw_label": r["raw"]["label"],
                            "raw_ai": r["raw"]["ai_score"],
                            "raw_real": r["raw"]["real_score"],
                            "raw_ms": r["raw"]["inference_time_ms"],
                            "temp": r["calibrated"]["temperature"],
                            "cal_ai": r["calibrated"]["ai_score"],
                            "cal_real": r["calibrated"]["real_score"],
                            "cal_ms": r["calibrated"]["inference_time_ms"],
                            "status": r["status"],
                        }
                        for r in deploy_summary["smoke_rows"]
                    ],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
