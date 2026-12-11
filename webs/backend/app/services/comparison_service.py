"""Multi-model comparison service executing available models on identical original bytes."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppError
from app.ml.inference_engine import InferenceEngine, InferenceExecutionResult
from app.ml.preprocessing import validate_and_decode_image
from app.repositories.analysis_repository import AnalysisRepository
from app.schemas import CompareAgreementSummary, CompareModelItem, CompareResponse
from app.services.prediction_service import (
    build_execution_payload,
    build_image_info,
    build_prediction_payload,
)

AGREEMENT_SCIENTIFIC_NOTE = (
    "Model agreement is reported for observational comparison only. "
    "Agreement does not prove correctness, majority vote is not a validated ensemble, "
    "and uncalibrated model scores are not averaged."
)


class ComparisonService:
    """Runs multiple models against one validated original image and reports agreement honestly."""

    def __init__(self, settings: Settings, engine: InferenceEngine) -> None:
        self._settings = settings
        self._engine = engine

    async def compare(
        self,
        *,
        raw_bytes: bytes,
        filename: str | None,
        model_ids: list[str] | None,
        threshold: float | None,
        inference_mode: str = "raw",
        compare_raw_vs_calibrated: bool = False,
        db: Session,
    ) -> CompareResponse:
        validated = validate_and_decode_image(raw_bytes, filename, self._settings)

        if model_ids:
            target_ids = [m.strip() for m in model_ids if m.strip()]
        else:
            # Default: one primary model per architecture for balanced architectural comparison
            all_models = self._engine.registry.list_models()
            defaults = [m.model_id for m in all_models if m.default_for_architecture]
            target_ids = defaults or [m.model_id for m in all_models]

        requested_modes = (
            ["raw", "calibrated"]
            if compare_raw_vs_calibrated
            else [(inference_mode or "raw").strip().lower()]
        )

        items: list[CompareModelItem] = []
        completed_execs: list[InferenceExecutionResult] = []
        any_demo = False

        for mid in target_ids:
            try:
                entry = self._engine.registry.get_model(mid)
            except AppError as exc:
                items.append(
                    CompareModelItem(
                        model_id=mid,
                        display_name=mid,
                        architecture="unknown",
                        experiment_id="-",
                        seed=None,
                        inference_mode=requested_modes[0],
                        temperature=1.0,
                        status="failed",
                        error_code=exc.error_code,
                        error_message=exc.message,
                    )
                )
                continue

            if not entry.is_available_for_real_inference and not self._settings.demo_mode:
                items.append(
                    CompareModelItem(
                        model_id=entry.model_id,
                        display_name=entry.display_name,
                        architecture=entry.architecture,
                        experiment_id=entry.experiment_id,
                        seed=entry.seed,
                        inference_mode=requested_modes[0],
                        temperature=1.0,
                        status="unavailable",
                        error_code="MISSING_CHECKPOINT"
                        if entry.availability == "not_installed"
                        else "INVALID_CHECKPOINT",
                        error_message=entry.availability_reason
                        or "Checkpoint unavailable locally.",
                    )
                )
                continue

            for mode in requested_modes:
                if mode == "calibrated" and not entry.calibration_available:
                    items.append(
                        CompareModelItem(
                            model_id=entry.model_id,
                            display_name=entry.display_name,
                            architecture=entry.architecture,
                            experiment_id=entry.experiment_id,
                            seed=entry.seed,
                            inference_mode="calibrated",
                            temperature=1.0,
                            status="unavailable",
                            error_code="CALIBRATION_UNAVAILABLE",
                            error_message=(
                                f"Calibrated mode is unavailable for '{entry.model_id}': "
                                "no verified temperature scaling is registered for this checkpoint."
                            ),
                        )
                    )
                    continue
                try:
                    exe = await self._engine.predict(
                        rgb_image=validated.rgb_image,
                        image_sha256=validated.sha256,
                        model_id=entry.model_id,
                        threshold_override=threshold,
                        inference_mode=mode,
                    )
                    any_demo = any_demo or exe.is_demo
                    completed_execs.append(exe)
                    items.append(
                        CompareModelItem(
                            model_id=entry.model_id,
                            display_name=entry.display_name,
                            architecture=entry.architecture,
                            experiment_id=entry.experiment_id,
                            seed=entry.seed,
                            inference_mode=exe.inference_mode,
                            temperature=round(exe.temperature, 6),
                            status="completed",
                            is_demo=exe.is_demo,
                            prediction=build_prediction_payload(exe),
                            execution=build_execution_payload(exe),
                        )
                    )
                except AppError as exc:
                    items.append(
                        CompareModelItem(
                            model_id=entry.model_id,
                            display_name=entry.display_name,
                            architecture=entry.architecture,
                            experiment_id=entry.experiment_id,
                            seed=entry.seed,
                            inference_mode=mode,
                            temperature=1.0,
                            status="failed",
                            error_code=exc.error_code,
                            error_message=exc.message,
                        )
                    )

        fake_count = sum(1 for e in completed_execs if e.label == "FAKE")
        real_count = sum(1 for e in completed_execs if e.label == "REAL")
        completed_n = len(completed_execs)

        if completed_n == 0:
            unanimous = None
            summary_text = "No selected models were available to execute inference."
        elif completed_n == 1:
            unanimous = None
            summary_text = "Only 1 model completed; at least 2 available models are needed to assess agreement."
        elif fake_count == completed_n:
            unanimous = True
            summary_text = f"All {completed_n} completed models predicted Likely AI-generated."
        elif real_count == completed_n:
            unanimous = True
            summary_text = f"All {completed_n} completed models predicted Likely real."
        else:
            unanimous = False
            summary_text = (
                f"Models disagreed: {fake_count} predicted Likely AI-generated, "
                f"{real_count} predicted Likely real."
            )

        analysis_id: str | None = None
        persisted = False
        real_execs = [e for e in completed_execs if not e.is_demo]
        if real_execs and not any_demo:
            repo = AnalysisRepository(db)
            saved = repo.create_session_with_predictions(
                workflow_type="compare",
                image=validated,
                executions=real_execs,
            )
            analysis_id = saved.id
            persisted = True

        return CompareResponse(
            analysis_id=analysis_id,
            persisted=persisted,
            status="completed" if completed_n > 0 else "unavailable",
            is_demo=any_demo,
            image=build_image_info(validated),
            results=items,
            agreement=CompareAgreementSummary(
                completed_models=completed_n,
                fake_count=fake_count,
                real_count=real_count,
                unanimous=unanimous,
                summary_text=summary_text,
                scientific_note=AGREEMENT_SCIENTIFIC_NOTE,
            ),
        )
