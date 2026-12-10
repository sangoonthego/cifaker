"""Controlled robustness evaluation service mirroring verified M2 perturbation operators."""

from __future__ import annotations

import anyio
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import InvalidParameterError
from app.ml.inference_engine import InferenceEngine
from app.ml.preprocessing import validate_and_decode_image
from app.ml.transformations import (
    TransformationSpec,
    apply_transformation,
    build_transformation_spec,
)
from app.repositories.analysis_repository import AnalysisRepository
from app.schemas import RobustnessConditionOutcome, RobustnessResponse
from app.services.prediction_service import (
    build_execution_payload,
    build_image_info,
    build_model_identity,
    build_prediction_payload,
    human_display_label,
)

ROBUSTNESS_SCIENTIFIC_NOTE = (
    "Single-image score changes illustrate sensitivity on this image only and do not represent "
    "dataset-level Macro F1 degradation. Re-encoding at a target JPEG quality does not reveal "
    "the image's unknown original compression history. Combined transformations are experimental "
    "and were not validated as an M2 evaluation condition."
)

DEFAULT_M2_PRESETS: tuple[str, ...] = (
    "jpeg_q95",
    "jpeg_q75",
    "jpeg_q50",
    "res_075",
    "res_050",
    "res_025",
)


class RobustnessService:
    """Runs baseline + controlled perturbed copies of an original image without mutating it."""

    def __init__(self, settings: Settings, engine: InferenceEngine) -> None:
        self._settings = settings
        self._engine = engine

    async def evaluate(
        self,
        *,
        raw_bytes: bytes,
        filename: str | None,
        model_id: str | None,
        presets: list[str] | None,
        jpeg_quality: int | None,
        resolution_scale: float | None,
        threshold: float | None,
        inference_mode: str = "raw",
        include_previews: bool,
        db: Session,
    ) -> RobustnessResponse:
        validated = validate_and_decode_image(raw_bytes, filename, self._settings)

        specs: list[TransformationSpec] = []
        if presets:
            for p in presets:
                if p.strip():
                    specs.append(build_transformation_spec(preset=p.strip()))
        elif jpeg_quality is not None or (resolution_scale is not None and resolution_scale < 1.0):
            specs.append(
                build_transformation_spec(
                    jpeg_quality=jpeg_quality,
                    resolution_scale=resolution_scale,
                )
            )
        else:
            specs = [build_transformation_spec(preset=p) for p in DEFAULT_M2_PRESETS]

        if len(specs) > 8:
            raise InvalidParameterError("At most 8 robustness conditions may be evaluated per run.")

        # 1. Baseline original image inference
        base_exe = await self._engine.predict(
            rgb_image=validated.rgb_image,
            image_sha256=validated.sha256,
            model_id=model_id,
            threshold_override=threshold,
            inference_mode=inference_mode,
        )

        # 2. Evaluate each transformation on an isolated copy of the original image
        outcomes: list[RobustnessConditionOutcome] = []
        persistence_rows: list[dict[str, object]] = []

        for spec in specs:
            transformed = await anyio.to_thread.run_sync(
                lambda s=spec: apply_transformation(
                    validated.rgb_image, s, include_preview=include_previews
                )
            )
            tr_exe = await self._engine.predict(
                rgb_image=transformed.rgb_image,
                image_sha256=f"{validated.sha256}:{spec.condition_id}",
                model_id=model_id,
                threshold_override=threshold,
                inference_mode=inference_mode,
            )
            score_delta = round(tr_exe.ai_score - base_exe.ai_score, 6)
            pred_changed = tr_exe.label != base_exe.label

            outcome = RobustnessConditionOutcome(
                condition_id=spec.condition_id,
                label=spec.label,
                transformation_type=spec.transformation_type,
                is_experimental=spec.is_experimental,
                params=spec.params_dict(),
                transformed_width=transformed.width,
                transformed_height=transformed.height,
                transformed_size_bytes=transformed.encoded_size_bytes,
                original_score=round(base_exe.ai_score, 6),
                transformed_score=round(tr_exe.ai_score, 6),
                score_delta=score_delta,
                original_label=base_exe.label,
                transformed_label=tr_exe.label,
                transformed_display_label=human_display_label(tr_exe.label),
                prediction_changed=pred_changed,
                inference_time_ms=tr_exe.inference_time_ms,
                preview_data_url=transformed.preview_data_url if include_previews else None,
            )
            outcomes.append(outcome)
            persistence_rows.append(
                {
                    "condition_id": spec.condition_id,
                    "transformation_type": spec.transformation_type,
                    "params": spec.params_dict(),
                    "is_experimental": spec.is_experimental,
                    "transformed_width": transformed.width,
                    "transformed_height": transformed.height,
                    "transformed_size_bytes": transformed.encoded_size_bytes,
                    "original_score": base_exe.ai_score,
                    "transformed_score": tr_exe.ai_score,
                    "score_delta": score_delta,
                    "original_label": base_exe.label,
                    "transformed_label": tr_exe.label,
                    "prediction_changed": pred_changed,
                    "inference_time_ms": tr_exe.inference_time_ms,
                }
            )

        analysis_id: str | None = None
        persisted = False
        if not base_exe.is_demo:
            repo = AnalysisRepository(db)
            saved = repo.create_session_with_predictions(
                workflow_type="robustness",
                image=validated,
                executions=[base_exe],
                transformations=persistence_rows,
            )
            analysis_id = saved.id
            persisted = True

        return RobustnessResponse(
            analysis_id=analysis_id,
            persisted=persisted,
            status="completed",
            is_demo=base_exe.is_demo,
            model=build_model_identity(base_exe),
            image=build_image_info(validated),
            baseline=build_prediction_payload(base_exe),
            baseline_execution=build_execution_payload(base_exe),
            conditions=outcomes,
            scientific_note=ROBUSTNESS_SCIENTIFIC_NOTE,
        )
