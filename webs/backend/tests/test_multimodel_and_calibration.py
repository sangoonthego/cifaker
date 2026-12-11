"""Regression tests for six-model registry, frozen-temperature calibration, cache isolation, and DB compatibility."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import pytest
import torch
from app.core.config import Settings
from app.db.session import create_db_engine, create_session_factory, init_db_schema
from app.main import create_app
from app.ml.adapters import get_adapter
from app.ml.registry import compute_sha256
from app.services.analysis_service import AnalysisService
from fastapi.testclient import TestClient
from tests.conftest import make_test_image_bytes

CALIBRATED_SIX_MODELS = [
    ("resnet50-b00-seed42", "B00", 22, 1.2944142333033248),
    ("resnet50-b10-seed42", "B10", 4, 1.1431979639763603),
    ("resnet50-b01-seed42", "B01", 12, 1.1178743296234115),
    ("resnet50-b11-seed42", "B11", 12, 1.2156508254579077),
    ("resnet50-b11-ft-seed42", "B11-FT", 3, 1.4504210690150512),
    ("resnet50-b11-ls-ft-seed42", "B11-LS-FT", 3, 0.5936058917469382),
]

SCRATCH_MODEL_ID = "resnet50-scratch-b00-seed42"
SCRATCH_EXPECTED_SHA256 = "50359944ec03c84313627cfe0e114f5b7ac7e502826c8b7354c85ea9463d2e90"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def test_real_six_model_manifest_registration_cache_switching_and_calibration(tmp_path: Path) -> None:
    """Validate all six installed Seed 42 ResNet50 checkpoints, default model, cache isolation, and raw/calibrated modes."""
    db_path = tmp_path / "six_model_test.db"
    settings = Settings(
        demo_mode=False,
        device="cpu",
        model_cache_capacity=2,
        database_url=f"sqlite:///{db_path.as_posix()}",
    )
    app = create_app(settings)
    img_bytes = make_test_image_bytes(width=192, height=144, fmt="PNG", seed=2026)

    with TestClient(app) as client:
        # 1. Verify SCRATCH_B00 default model & all 7 installed Seed 42 ResNet50 models available
        r_models = client.get("/api/v1/models")
        assert r_models.status_code == 200
        m_body = r_models.json()
        assert m_body["default_model_id"] == SCRATCH_MODEL_ID
        assert m_body["available_count"] >= 7
        by_id = {m["model_id"]: m for m in m_body["models"]}

        # Verify SCRATCH_B00 metadata and absence of foreign temperature scaling
        assert SCRATCH_MODEL_ID in by_id
        scratch_m = by_id[SCRATCH_MODEL_ID]
        assert scratch_m["availability"] == "available"
        assert scratch_m["experiment_id"] == "SCRATCH_B00"
        assert scratch_m["checkpoint_epoch"] == 11
        assert scratch_m["checkpoint_sha256"] == SCRATCH_EXPECTED_SHA256
        assert scratch_m["decision_threshold"] == 0.5
        assert scratch_m["calibration_available"] is False
        assert scratch_m["frozen_temperature"] is None
        assert scratch_m["is_default"] is True
        assert scratch_m["default_for_architecture"] is True

        for mid, exp_id, epoch, temp in CALIBRATED_SIX_MODELS:
            assert mid in by_id
            m = by_id[mid]
            assert m["availability"] == "available"
            assert m["experiment_id"] == exp_id
            assert m["checkpoint_epoch"] == epoch
            assert m["calibration_available"] is True
            assert math.isclose(m["frozen_temperature"], temp, rel_tol=1e-9)

        # 2. Default predict without model_id executes SCRATCH_B00 in raw mode
        r_default = client.post(
            "/api/v1/predict",
            files={"image": ("probe.png", img_bytes, "image/png")},
        )
        assert r_default.status_code == 200
        d_body = r_default.json()
        assert d_body["model"]["id"] == SCRATCH_MODEL_ID
        assert d_body["model"]["experiment_id"] == "SCRATCH_B00"
        assert d_body["model"]["checkpoint_epoch"] == 11
        assert d_body["model"]["checkpoint_sha256"] == SCRATCH_EXPECTED_SHA256
        assert d_body["prediction"]["inference_mode"] == "raw"
        assert d_body["prediction"]["temperature"] == 1.0
        assert d_body["prediction"]["calibrated"] is False

        # SCRATCH_B00 rejects calibrated mode explicitly (no foreign temperature scaling!)
        r_scratch_cal = client.post(
            "/api/v1/predict",
            files={"image": ("probe.png", img_bytes, "image/png")},
            data={"model_id": SCRATCH_MODEL_ID, "inference_mode": "calibrated"},
        )
        assert r_scratch_cal.status_code == 422
        assert r_scratch_cal.json()["error_code"] == "INVALID_PARAMETER"

        # 3. Execute genuine CPU inference on SCRATCH_B00 + all 6 calibrated models
        seen_logits: dict[str, float] = {SCRATCH_MODEL_ID: float(d_body["prediction"]["raw_logit"])}
        for mid, _exp_id, _epoch, temp in CALIBRATED_SIX_MODELS:
            r_raw = client.post(
                "/api/v1/predict",
                files={"image": ("probe.png", img_bytes, "image/png")},
                data={"model_id": mid, "inference_mode": "raw"},
            )
            assert r_raw.status_code == 200
            raw_p = r_raw.json()["prediction"]
            z = float(raw_p["raw_logit"])
            seen_logits[mid] = z

            assert raw_p["inference_mode"] == "raw"
            assert raw_p["temperature"] == 1.0
            assert raw_p["calibrated"] is False
            assert 0.0 <= raw_p["ai_score"] <= 1.0
            assert 0.0 <= raw_p["real_score"] <= 1.0
            assert abs((raw_p["ai_score"] + raw_p["real_score"]) - 1.0) <= 1e-5
            assert abs(raw_p["ai_score"] - _sigmoid(z)) <= 1e-5

            r_cal = client.post(
                "/api/v1/predict",
                files={"image": ("probe.png", img_bytes, "image/png")},
                data={"model_id": mid, "inference_mode": "calibrated"},
            )
            assert r_cal.status_code == 200
            cal_p = r_cal.json()["prediction"]
            assert cal_p["inference_mode"] == "calibrated"
            assert cal_p["calibrated"] is True
            assert abs(cal_p["temperature"] - temp) <= 1e-5
            # Original raw logit preserved & single sigmoid(z / T) applied
            assert abs(cal_p["raw_logit"] - z) <= 1e-6
            assert abs(cal_p["ai_score"] - _sigmoid(z / temp)) <= 1e-5
            assert abs((cal_p["ai_score"] + cal_p["real_score"]) - 1.0) <= 1e-5
            # At threshold 0.5, positive T must never change predicted class
            assert cal_p["label"] == raw_p["label"]
            expected_pcs = cal_p["ai_score"] if cal_p["label"] == "FAKE" else cal_p["real_score"]
            assert abs(cal_p["predicted_class_score"] - expected_pcs) <= 1e-6

        # All 7 checkpoints are distinct weights (must not silently reuse a single checkpoint)
        assert len(set(round(v, 5) for v in seen_logits.values())) == 7

        # Bounded cache respected (capacity=2)
        h = client.get("/health").json()
        assert len(h["cached_models"]) <= 2

        # 4. Raw vs Calibrated comparison on identical bytes
        r_cmp = client.post(
            "/api/v1/compare",
            files={"image": ("probe.png", img_bytes, "image/png")},
            data={
                "model_ids": "resnet50-b11-ls-ft-seed42,resnet50-b00-seed42",
                "compare_raw_vs_calibrated": "true",
            },
        )
        assert r_cmp.status_code == 200
        cmp_items = r_cmp.json()["results"]
        assert len(cmp_items) == 4
        assert [(i["model_id"], i["inference_mode"]) for i in cmp_items] == [
            ("resnet50-b11-ls-ft-seed42", "raw"),
            ("resnet50-b11-ls-ft-seed42", "calibrated"),
            ("resnet50-b00-seed42", "raw"),
            ("resnet50-b00-seed42", "calibrated"),
        ]

        # 5. Invalid inference_mode and unknown model_id fail explicitly
        r_bad_mode = client.post(
            "/api/v1/predict",
            files={"image": ("probe.png", img_bytes, "image/png")},
            data={"model_id": "resnet50-b11-ls-ft-seed42", "inference_mode": "platt"},
        )
        assert r_bad_mode.status_code == 422
        assert r_bad_mode.json()["error_code"] == "INVALID_PARAMETER"

        r_unknown = client.post(
            "/api/v1/predict",
            files={"image": ("probe.png", img_bytes, "image/png")},
            data={"model_id": "resnet50-does-not-exist"},
        )
        assert r_unknown.status_code == 404
        assert r_unknown.json()["error_code"] == "UNKNOWN_MODEL"


def test_unavailable_default_never_silently_falls_back_to_b00_and_invalid_checksum_rejected(
    tmp_path: Path,
) -> None:
    """Verify unavailable default fails explicitly (never falls back to B00), bad SHA256 rejected,
    and calibrated mode fails explicitly when frozen_temperature is missing."""
    artifacts_root = tmp_path / "artifacts"
    artifacts_root.mkdir()

    # Build a tiny valid resnet50 checkpoint for B00 (no calibration temp) and corrupt one for B10
    net = get_adapter("resnet50").build_model()
    b00_path = artifacts_root / "b00.pt"
    torch.save(net.state_dict(), b00_path)
    b00_sha = compute_sha256(b00_path)

    bad_path = artifacts_root / "b10_bad.pt"
    bad_path.write_bytes(b"corrupted-weights")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "default_model_id": "resnet50-b11-ls-ft-seed42",
                "models": [
                    {
                        "model_id": "resnet50-b11-ls-ft-seed42",
                        "display_name": "ResNet50 · B11-LS-FT",
                        "architecture": "resnet50",
                        "experiment_id": "B11-LS-FT",
                        "seed": 42,
                        "checkpoint_path": "missing_ls_ft.pt",
                        "is_default": True,
                        "default_for_architecture": True,
                    },
                    {
                        "model_id": "resnet50-b00-seed42",
                        "display_name": "ResNet50 · B00",
                        "architecture": "resnet50",
                        "experiment_id": "B00",
                        "seed": 42,
                        "checkpoint_path": "b00.pt",
                        "checkpoint_sha256": b00_sha,
                        "calibration_available": False,
                        "frozen_temperature": None,
                    },
                    {
                        "model_id": "resnet50-b10-seed42",
                        "display_name": "ResNet50 · B10",
                        "architecture": "resnet50",
                        "experiment_id": "B10",
                        "seed": 42,
                        "checkpoint_path": "b10_bad.pt",
                        "checkpoint_sha256": "0" * 64,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(
        demo_mode=False,
        device="cpu",
        artifacts_root=str(artifacts_root),
        model_manifest=str(manifest_path),
        database_url=f"sqlite:///{(tmp_path / 'guard.db').as_posix()}",
    )
    app = create_app(settings)
    img_bytes = make_test_image_bytes(width=128, height=128, fmt="JPEG", seed=5)

    with TestClient(app) as client:
        # Omitting model_id MUST attempt default B11-LS-FT and fail 503 (never substitute B00!)
        r_def = client.post(
            "/api/v1/predict",
            files={"image": ("t.jpg", img_bytes, "image/jpeg")},
        )
        assert r_def.status_code == 503
        assert r_def.json()["error_code"] == "MISSING_CHECKPOINT"

        # Invalid checksum rejected explicitly
        r_bad = client.post(
            "/api/v1/predict",
            files={"image": ("t.jpg", img_bytes, "image/jpeg")},
            data={"model_id": "resnet50-b10-seed42"},
        )
        assert r_bad.status_code == 503
        assert r_bad.json()["error_code"] == "INVALID_CHECKPOINT"

        # Explicit B00 succeeds in raw mode, fails explicitly in calibrated mode (no T)
        r_b00_raw = client.post(
            "/api/v1/predict",
            files={"image": ("t.jpg", img_bytes, "image/jpeg")},
            data={"model_id": "resnet50-b00-seed42", "inference_mode": "raw"},
        )
        assert r_b00_raw.status_code == 200
        assert r_b00_raw.json()["model"]["id"] == "resnet50-b00-seed42"

        r_b00_cal = client.post(
            "/api/v1/predict",
            files={"image": ("t.jpg", img_bytes, "image/jpeg")},
            data={"model_id": "resnet50-b00-seed42", "inference_mode": "calibrated"},
        )
        assert r_b00_cal.status_code == 422
        assert r_b00_cal.json()["error_code"] == "INVALID_PARAMETER"


def test_sqlite_legacy_schema_preserves_historical_b00_records(tmp_path: Path) -> None:
    """Verify upgrading an existing SQLite DB lacking inference_mode/temperature preserves B00 history."""
    db_file = tmp_path / "legacy_b00.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE analysis_sessions (
            id VARCHAR(36) PRIMARY KEY,
            created_at DATETIME NOT NULL,
            workflow_type VARCHAR(32) NOT NULL,
            image_sha256 VARCHAR(64) NOT NULL,
            filename VARCHAR(255) NOT NULL,
            image_format VARCHAR(32) NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            status VARCHAR(32) NOT NULL,
            is_demo BOOLEAN NOT NULL,
            error_code VARCHAR(64),
            error_message VARCHAR(512)
        );
        CREATE TABLE prediction_results (
            id VARCHAR(36) PRIMARY KEY,
            analysis_session_id VARCHAR(36) NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
            model_id VARCHAR(128) NOT NULL,
            architecture VARCHAR(64) NOT NULL,
            experiment_id VARCHAR(32) NOT NULL,
            seed INTEGER,
            checkpoint_epoch INTEGER,
            checkpoint_sha256 VARCHAR(64),
            dataset_release VARCHAR(64) NOT NULL,
            raw_logit FLOAT,
            ai_score FLOAT NOT NULL,
            real_score FLOAT NOT NULL,
            predicted_label VARCHAR(16) NOT NULL,
            decision_threshold FLOAT NOT NULL,
            threshold_is_custom BOOLEAN NOT NULL,
            calibrated BOOLEAN NOT NULL,
            device VARCHAR(32) NOT NULL,
            input_width INTEGER NOT NULL,
            input_height INTEGER NOT NULL,
            model_load_time_ms FLOAT NOT NULL,
            preprocess_time_ms FLOAT NOT NULL,
            inference_time_ms FLOAT NOT NULL,
            total_time_ms FLOAT NOT NULL,
            cache_hit BOOLEAN NOT NULL,
            is_demo BOOLEAN NOT NULL,
            created_at DATETIME NOT NULL
        );
        INSERT INTO analysis_sessions VALUES (
            'legacy-session-1', '2026-12-09 10:00:00', 'predict', 'abc123', 'legacy.jpg',
            'JPEG', 640, 480, 12345, 'completed', 0, NULL, NULL
        );
        INSERT INTO prediction_results VALUES (
            'legacy-pred-1', 'legacy-session-1', 'resnet50-b00-seed42', 'ResNet50', 'B00',
            42, 22, '41253b356829447ff7b0d5eb74d6c2f4b0cd863bcd3ef7257333d7c0343368cc',
            'genimage-120k-v1', -8.939857, 0.000131, 0.999869, 'REAL', 0.5, 0, 0,
            'cpu', 224, 224, 100.0, 5.0, 80.0, 185.0, 0, 0, '2026-12-09 10:00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db_schema(engine)
    sf = create_session_factory(engine)
    with sf() as db:
        listing = AnalysisService().list_analyses(db)
        assert listing.total == 1
        row = listing.items[0]
        assert row.primary_model_id == "resnet50-b00-seed42"
        assert row.primary_experiment_id == "B00"
        assert row.primary_label == "REAL"
        assert row.primary_predicted_class_score == pytest.approx(0.999869, abs=1e-6)
        assert row.primary_ai_score == pytest.approx(0.000131, abs=1e-6)
        assert row.primary_inference_mode == "raw"
        assert row.primary_temperature == 1.0
    engine.dispose()


def test_scratch_b00_batch_logits_research_benchmarks_and_compare_uncalibrated(tmp_path: Path) -> None:
    """Verify ResNet50 batched logits helper, SCRATCH_B00 research benchmarks, and compare handling."""
    adapter = get_adapter("resnet50")
    batch_out = adapter.convert_batch_logits(torch.tensor([[-2.0], [0.0], [2.0]]), threshold=0.5)
    assert [o.label for o in batch_out] == ["REAL", "FAKE", "FAKE"]
    assert all(abs((o.ai_score + o.real_score) - 1.0) <= 1e-6 for o in batch_out)
    assert batch_out[0].predicted_class_score == batch_out[0].real_score
    assert batch_out[2].predicted_class_score == batch_out[2].ai_score

    settings = Settings(
        demo_mode=False,
        device="cpu",
        model_cache_capacity=2,
        database_url=f"sqlite:///{(tmp_path / 'scratch_research.db').as_posix()}",
    )
    app = create_app(settings)
    img_bytes = make_test_image_bytes(width=128, height=128, fmt="JPEG", seed=99)
    with TestClient(app) as client:
        r_bench = client.get("/api/v1/research/benchmarks")
        assert r_bench.status_code == 200
        bench = r_bench.json()
        sb = bench["scratch_b00_benchmark"]
        assert sb is not None
        assert sb["experiment_id"] == "SCRATCH_B00"
        assert sb["selected_epoch"] == 11
        assert sb["parameters"] == 23510081
        assert sb["checkpoint_sha256"] == SCRATCH_EXPECTED_SHA256
        by_split = {row["split_key"]: row for row in sb["splits"]}
        assert by_split["dev"]["accuracy"] == pytest.approx(0.8919, abs=1e-6)
        assert by_split["seen_test"]["accuracy"] == pytest.approx(0.8912, abs=1e-6)
        assert by_split["unseen_test"]["accuracy"] == pytest.approx(0.69815, abs=1e-6)

        # Comparing SCRATCH_B00 + B00 with compare_raw_vs_calibrated completes SCRATCH raw and marks SCRATCH cal unavailable
        r_cmp = client.post(
            "/api/v1/compare",
            files={"image": ("probe.jpg", img_bytes, "image/jpeg")},
            data={
                "model_ids": f"{SCRATCH_MODEL_ID},resnet50-b00-seed42",
                "compare_raw_vs_calibrated": "true",
            },
        )
        assert r_cmp.status_code == 200
        results = r_cmp.json()["results"]
        assert len(results) == 4
        assert results[0]["model_id"] == SCRATCH_MODEL_ID and results[0]["status"] == "completed"
        assert results[1]["model_id"] == SCRATCH_MODEL_ID and results[1]["status"] == "unavailable"
        assert results[1]["error_code"] == "CALIBRATION_UNAVAILABLE"
        assert results[2]["model_id"] == "resnet50-b00-seed42" and results[2]["status"] == "completed"
        assert results[3]["model_id"] == "resnet50-b00-seed42" and results[3]["status"] == "completed"
