"""API integration and SQLite persistence tests for Cifaker FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.main import create_app
from app.repositories.analysis_repository import AnalysisRepository
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from tests.conftest import make_test_image_bytes, sha256_bytes


def test_health_models_and_research_endpoints(
    configured_app_client: tuple[TestClient, Settings],
) -> None:
    client, _ = configured_app_client

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["demo_mode"] is False
    assert h["registered_models"] == 4
    assert h["available_models"] == 2

    r_models = client.get("/api/v1/models")
    assert r_models.status_code == 200
    m = r_models.json()
    assert m["available_count"] == 2
    by_id = {item["model_id"]: item for item in m["models"]}
    assert by_id["resnet50-b00-seed42"]["availability"] == "available"
    assert by_id["densenet121-b00-seed42"]["availability"] == "not_installed"

    r_one = client.get("/api/v1/models/resnet50-b00-seed42")
    assert r_one.status_code == 200
    assert r_one.json()["checkpoint_epoch"] == 22

    r_missing = client.get("/api/v1/models/nonexistent-model")
    assert r_missing.status_code == 404
    assert r_missing.json()["error_code"] == "UNKNOWN_MODEL"

    r_ov = client.get("/api/v1/research/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["dataset"]["release_id"] == "genimage-120k-v1"

    r_bm = client.get("/api/v1/research/benchmarks")
    assert r_bm.status_code == 200
    bm = r_bm.json()
    assert len(bm["resnet50_b00_multiseed_dev"]) == 3
    assert "LOCKED" in bm["test_sets_status"]["seen_test"]
    assert "LOCKED" in bm["test_sets_status"]["unseen_test"]


def test_predict_compare_robustness_and_persistence_lifecycle(
    configured_app_client: tuple[TestClient, Settings],
) -> None:
    client, _ = configured_app_client
    img_bytes = make_test_image_bytes(width=180, height=120, fmt="JPEG", seed=11)

    # 1. Successful real fixture prediction with provenance + persistence
    r_pred = client.post(
        "/api/v1/predict",
        files={"image": ("sample_photo.jpg", img_bytes, "image/jpeg")},
        data={"model_id": "resnet50-b00-seed42"},
    )
    assert r_pred.status_code == 200
    pred = r_pred.json()
    assert pred["status"] == "completed"
    assert pred["is_demo"] is False
    assert pred["persisted"] is True
    assert pred["analysis_id"] is not None
    assert pred["model"]["id"] == "resnet50-b00-seed42"
    assert pred["model"]["checkpoint_epoch"] == 22
    assert pred["prediction"]["label"] == "FAKE"
    assert pred["prediction"]["display_label"] == "Likely AI-generated"
    assert abs(pred["prediction"]["ai_score"] - 0.768525) < 1e-4
    assert pred["image"]["sha256"] == sha256_bytes(img_bytes)
    assert pred["image"]["size_bytes"] == len(img_bytes)
    assert pred["execution"]["cache_hit"] is False

    # Second call hits cache!
    r_pred2 = client.post(
        "/api/v1/predict",
        files={"image": ("sample_photo.jpg", img_bytes, "image/jpeg")},
        data={"model_id": "resnet50-b00-seed42", "threshold": "0.9"},
    )
    assert r_pred2.status_code == 200
    pred2 = r_pred2.json()
    assert pred2["execution"]["cache_hit"] is True
    assert pred2["prediction"]["label"] == "REAL"
    assert pred2["prediction"]["threshold_is_custom"] is True

    # Missing checkpoint returns 503 MISSING_CHECKPOINT (never fabricated!)
    r_unavail = client.post(
        "/api/v1/predict",
        files={"image": ("sample_photo.jpg", img_bytes, "image/jpeg")},
        data={"model_id": "densenet121-b00-seed42"},
    )
    assert r_unavail.status_code == 503
    assert r_unavail.json()["error_code"] == "MISSING_CHECKPOINT"

    # Corrupt image rejected with 400 CORRUPT_IMAGE
    r_bad = client.post(
        "/api/v1/predict",
        files={"image": ("broken.jpg", b"not-valid-jpeg", "image/jpeg")},
        data={"model_id": "resnet50-b00-seed42"},
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error_code"] == "CORRUPT_IMAGE"

    # 2. Compare endpoint runs available models & reports unavailable ones honestly
    r_cmp = client.post(
        "/api/v1/compare",
        files={"image": ("sample_photo.jpg", img_bytes, "image/jpeg")},
    )
    assert r_cmp.status_code == 200
    cmp_body = r_cmp.json()
    assert cmp_body["persisted"] is True
    assert cmp_body["agreement"]["completed_models"] == 2
    assert cmp_body["agreement"]["fake_count"] == 1
    assert cmp_body["agreement"]["real_count"] == 1
    assert cmp_body["agreement"]["unanimous"] is False
    statuses = {row["model_id"]: row["status"] for row in cmp_body["results"]}
    assert statuses["resnet50-b00-seed42"] == "completed"
    assert statuses["mobilenetv3-large-b00-seed42"] == "completed"
    assert statuses["densenet121-b00-seed42"] == "unavailable"

    # 3. Robustness endpoint runs M2 presets cleanly and persists transformations
    r_rob = client.post(
        "/api/v1/robustness",
        files={"image": ("sample_photo.jpg", img_bytes, "image/jpeg")},
        data={
            "model_id": "resnet50-b00-seed42",
            "presets": "jpeg_q95,res_050",
            "include_previews": "true",
        },
    )
    assert r_rob.status_code == 200
    rob = r_rob.json()
    assert rob["persisted"] is True
    assert len(rob["conditions"]) == 2
    assert rob["conditions"][0]["condition_id"] == "J01"
    assert rob["conditions"][1]["condition_id"] == "R02"
    assert rob["conditions"][1]["transformed_width"] == 90

    # 4. Saved analyses list, detail, and cascading delete
    r_list = client.get("/api/v1/analyses")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["total"] == 4  # 2 predict + 1 compare + 1 robustness

    rob_id = rob["analysis_id"]
    r_detail = client.get(f"/api/v1/analyses/{rob_id}")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert len(detail["predictions"]) == 1
    assert len(detail["transformations"]) == 2

    r_del = client.delete(f"/api/v1/analyses/{rob_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True

    r_after = client.get(f"/api/v1/analyses/{rob_id}")
    assert r_after.status_code == 404


def test_transaction_failure_rolls_back_cleanly(
    configured_app_client: tuple[TestClient, Settings],
    monkeypatch: Any,
) -> None:
    client, _ = configured_app_client
    img_bytes = make_test_image_bytes(width=96, height=96, fmt="PNG", seed=3)

    original_commit = AnalysisRepository.create_session_with_predictions

    def _boom(self: AnalysisRepository, **kwargs: Any) -> Any:
        # Simulate SQLite commit failure inside repository
        def _fail_commit() -> None:
            raise SQLAlchemyError("simulated disk full")

        monkeypatch.setattr(self._db, "commit", _fail_commit)
        return original_commit(self, **kwargs)

    monkeypatch.setattr(AnalysisRepository, "create_session_with_predictions", _boom)

    r = client.post(
        "/api/v1/predict",
        files={"image": ("t.png", img_bytes, "image/png")},
        data={"model_id": "resnet50-b00-seed42"},
    )
    assert r.status_code == 500
    assert r.json()["error_code"] == "STORAGE_FAILURE"
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_explicit_demo_mode_never_persists_fixture_results(tmp_path: Path) -> None:
    manifest_p = tmp_path / "empty_ckpts.json"
    manifest_p.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "resnet50-b00-seed42",
                        "display_name": "ResNet50",
                        "architecture": "resnet50",
                        "experiment_id": "B00",
                        "seed": 42,
                        "checkpoint_path": None,
                        "default_for_architecture": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'demo.db').as_posix()}",
        model_manifest=str(manifest_p),
        artifacts_root=str(tmp_path),
        device="cpu",
        demo_mode=True,
    )
    app = create_app(settings)
    img_bytes = make_test_image_bytes(width=120, height=120, fmt="JPEG", seed=5)
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/predict",
            files={"image": ("demo.jpg", img_bytes, "image/jpeg")},
            data={"model_id": "resnet50-b00-seed42"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["is_demo"] is True
        assert body["persisted"] is False
        assert body["analysis_id"] is None
        # Confirmed zero genuine records stored in SQLite
        assert client.get("/api/v1/analyses").json()["total"] == 0
