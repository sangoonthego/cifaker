"""Model registry inspection endpoints (`GET /api/v1/models`, `GET /api/v1/models/{model_id}`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppRuntimeState, get_runtime
from app.ml.registry import ModelRegistryEntry
from app.schemas import ModelListResponse, ModelSummary, PreprocessInfo

router = APIRouter(prefix="/models", tags=["models"])


def _serialize_model(entry: ModelRegistryEntry, demo_mode: bool) -> ModelSummary:
    return ModelSummary(
        model_id=entry.model_id,
        display_name=entry.display_name,
        architecture=entry.architecture,
        short_description=entry.short_description,
        experiment_id=entry.experiment_id,
        seed=entry.seed,
        checkpoint_epoch=entry.checkpoint_epoch,
        checkpoint_sha256=entry.actual_sha256 or entry.expected_sha256,
        config_path=entry.config_rel_path,
        metrics_path=entry.metrics_rel_path,
        training_strategy=entry.training_strategy,
        dataset_release=entry.dataset_release,
        input_size=list(entry.preprocessing.input_size),
        preprocessing=PreprocessInfo(**entry.preprocessing.to_dict()),
        label_mapping=entry.label_mapping,
        decision_threshold=entry.decision_threshold,
        output_type=entry.output_type,
        calibrated=entry.calibrated,
        calibration_available=entry.calibration_available,
        frozen_temperature=entry.frozen_temperature,
        calibration_source=entry.calibration_source,
        is_default=entry.is_default,
        default_for_architecture=entry.default_for_architecture,
        availability=entry.availability,
        availability_reason=entry.availability_reason,
        contract_verified=entry.contract_verified,
        demo_runnable=bool(demo_mode and not entry.is_available_for_real_inference),
        research_metadata=entry.research_metadata,
        notes=entry.notes,
    )


@router.get("", response_model=ModelListResponse)
def list_models(runtime: AppRuntimeState = Depends(get_runtime)) -> ModelListResponse:
    entries = runtime.registry.list_models()
    serialized = [_serialize_model(e, runtime.settings.demo_mode) for e in entries]
    available_count = sum(1 for e in entries if e.is_available_for_real_inference)
    return ModelListResponse(
        demo_mode=runtime.settings.demo_mode,
        manifest_source=runtime.registry.manifest_source,
        default_model_id=runtime.registry.default_model_id,
        total=len(serialized),
        available_count=available_count,
        models=serialized,
    )


@router.get("/{model_id}", response_model=ModelSummary)
def get_model(
    model_id: str,
    runtime: AppRuntimeState = Depends(get_runtime),
) -> ModelSummary:
    entry = runtime.registry.get_model(model_id)
    return _serialize_model(entry, runtime.settings.demo_mode)
