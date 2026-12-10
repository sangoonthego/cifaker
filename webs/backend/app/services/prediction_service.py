"""Single-image prediction service preserving original bytes and model provenance."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ml.inference_engine import InferenceEngine, InferenceExecutionResult
from app.ml.preprocessing import ValidatedImage, validate_and_decode_image
from app.repositories.analysis_repository import AnalysisRepository
from app.schemas import (
    ExecutionPayload,
    ImageInfoPayload,
    ModelIdentityPayload,
    PredictionPayload,
    PredictResponse,
)

PREDICTION_DISCLAIMER = (
    "Model prediction, not definitive proof of image origin. "
    "Results may be uncertain for heavily edited, compressed, or out-of-distribution images."
)


def human_display_label(research_label: str) -> str:
    return "Likely AI-generated" if research_label.upper() == "FAKE" else "Likely real"


def build_model_identity(exe: InferenceExecutionResult) -> ModelIdentityPayload:
    return ModelIdentityPayload(
        id=exe.entry.model_id,
        architecture=exe.entry.display_name,
        architecture_key=exe.entry.architecture,
        experiment_id=exe.entry.experiment_id,
        seed=exe.entry.seed,
        checkpoint_epoch=exe.entry.checkpoint_epoch,
        checkpoint_sha256=exe.entry.actual_sha256 or exe.entry.expected_sha256,
        dataset_release=exe.entry.dataset_release,
    )


def build_prediction_payload(exe: InferenceExecutionResult) -> PredictionPayload:
    return PredictionPayload(
        label=exe.label,
        display_label=human_display_label(exe.label),
        raw_logit=round(exe.raw_logit, 6) if exe.raw_logit is not None else None,
        ai_score=round(exe.ai_score, 6),
        real_score=round(exe.real_score, 6),
        predicted_class_score=round(exe.predicted_class_score, 6),
        threshold=exe.threshold,
        threshold_is_custom=exe.threshold_is_custom,
        calibrated=exe.calibrated,
        inference_mode=exe.inference_mode,
        temperature=round(exe.temperature, 6),
        raw_ai_score=round(exe.raw_ai_score, 6) if exe.raw_ai_score is not None else None,
        raw_real_score=round(exe.raw_real_score, 6) if exe.raw_real_score is not None else None,
        threshold_space=exe.threshold_space,
    )


def build_image_info(img: ValidatedImage) -> ImageInfoPayload:
    return ImageInfoPayload(
        filename=img.filename,
        format=img.image_format,
        width=img.width,
        height=img.height,
        size_bytes=img.size_bytes,
        sha256=img.sha256,
    )


def build_execution_payload(exe: InferenceExecutionResult) -> ExecutionPayload:
    return ExecutionPayload(
        device=exe.device,
        input_size=[exe.input_size[0], exe.input_size[1]],
        model_load_time_ms=exe.model_load_time_ms,
        preprocess_time_ms=exe.preprocess_time_ms,
        inference_time_ms=exe.inference_time_ms,
        total_time_ms=exe.total_time_ms,
        cache_hit=exe.cache_hit,
    )


class PredictionService:
    """Validates original uploaded image, runs inference, and persists genuine outputs."""

    def __init__(self, settings: Settings, engine: InferenceEngine) -> None:
        self._settings = settings
        self._engine = engine

    async def predict(
        self,
        *,
        raw_bytes: bytes,
        filename: str | None,
        model_id: str | None,
        threshold: float | None,
        inference_mode: str = "raw",
        db: Session,
    ) -> PredictResponse:
        validated = validate_and_decode_image(raw_bytes, filename, self._settings)
        exe = await self._engine.predict(
            rgb_image=validated.rgb_image,
            image_sha256=validated.sha256,
            model_id=model_id,
            threshold_override=threshold,
            inference_mode=inference_mode,
        )

        # Never persist opt-in demo fixture outputs as genuine research records
        analysis_id: str | None = None
        persisted = False
        if not exe.is_demo:
            repo = AnalysisRepository(db)
            saved = repo.create_session_with_predictions(
                workflow_type="predict",
                image=validated,
                executions=[exe],
            )
            analysis_id = saved.id
            persisted = True

        return PredictResponse(
            analysis_id=analysis_id,
            persisted=persisted,
            status="completed",
            is_demo=exe.is_demo,
            model=build_model_identity(exe),
            prediction=build_prediction_payload(exe),
            image=build_image_info(validated),
            execution=build_execution_payload(exe),
            disclaimer=PREDICTION_DISCLAIMER,
        )
