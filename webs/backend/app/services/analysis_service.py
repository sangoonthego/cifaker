"""Saved analysis retrieval and deletion service."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import AnalysisSession
from app.repositories.analysis_repository import AnalysisRepository
from app.schemas import (
    DeleteAnalysisResponse,
    SavedAnalysisDetail,
    SavedAnalysisListResponse,
    SavedAnalysisSummary,
    SavedPredictionItem,
    SavedTransformationItem,
)


def _to_summary(row: AnalysisSession) -> SavedAnalysisSummary:
    primary = row.predictions[0] if row.predictions else None
    predicted_class_score: float | None = None
    if primary is not None:
        predicted_class_score = (
            primary.ai_score if primary.predicted_label == "FAKE" else primary.real_score
        )
    return SavedAnalysisSummary(
        analysis_id=row.id,
        created_at=row.created_at,
        workflow_type=row.workflow_type,
        status=row.status,
        filename=row.filename,
        image_format=row.image_format,
        width=row.width,
        height=row.height,
        size_bytes=row.size_bytes,
        image_sha256=row.image_sha256,
        prediction_count=len(row.predictions),
        transformation_count=len(row.transformations),
        primary_model_id=primary.model_id if primary else None,
        primary_experiment_id=primary.experiment_id if primary else None,
        primary_label=primary.predicted_label if primary else None,
        primary_ai_score=round(primary.ai_score, 6) if primary else None,
        primary_real_score=round(primary.real_score, 6) if primary else None,
        primary_predicted_class_score=(
            round(predicted_class_score, 6) if predicted_class_score is not None else None
        ),
        primary_inference_mode=(
            getattr(primary, "inference_mode", "raw") if primary else "raw"
        ),
        primary_temperature=round(float(getattr(primary, "temperature", 1.0)), 6) if primary else 1.0,
        primary_calibrated=bool(primary.calibrated) if primary else False,
    )


def _to_detail(row: AnalysisSession) -> SavedAnalysisDetail:
    return SavedAnalysisDetail(
        analysis_id=row.id,
        created_at=row.created_at,
        workflow_type=row.workflow_type,
        status=row.status,
        filename=row.filename,
        image_format=row.image_format,
        width=row.width,
        height=row.height,
        size_bytes=row.size_bytes,
        image_sha256=row.image_sha256,
        predictions=[
            SavedPredictionItem(
                id=p.id,
                model_id=p.model_id,
                architecture=p.architecture,
                experiment_id=p.experiment_id,
                seed=p.seed,
                checkpoint_epoch=p.checkpoint_epoch,
                checkpoint_sha256=p.checkpoint_sha256,
                dataset_release=p.dataset_release,
                raw_logit=p.raw_logit,
                ai_score=p.ai_score,
                real_score=p.real_score,
                predicted_label=p.predicted_label,
                decision_threshold=p.decision_threshold,
                threshold_is_custom=p.threshold_is_custom,
                calibrated=p.calibrated,
                inference_mode=getattr(p, "inference_mode", "raw"),
                temperature=float(getattr(p, "temperature", 1.0)),
                device=p.device,
                input_size=[p.input_width, p.input_height],
                model_load_time_ms=p.model_load_time_ms,
                preprocess_time_ms=p.preprocess_time_ms,
                inference_time_ms=p.inference_time_ms,
                total_time_ms=p.total_time_ms,
                cache_hit=p.cache_hit,
                created_at=p.created_at,
            )
            for p in row.predictions
        ],
        transformations=[
            SavedTransformationItem(
                id=t.id,
                condition_id=t.condition_id,
                transformation_type=t.transformation_type,
                transformation_params=t.transformation_params,
                is_experimental=t.is_experimental,
                transformed_width=t.transformed_width,
                transformed_height=t.transformed_height,
                transformed_size_bytes=t.transformed_size_bytes,
                original_score=t.original_score,
                transformed_score=t.transformed_score,
                score_delta=t.score_delta,
                original_label=t.original_label,
                transformed_label=t.transformed_label,
                prediction_changed=t.prediction_changed,
                inference_time_ms=t.inference_time_ms,
                created_at=t.created_at,
            )
            for t in row.transformations
        ],
    )


class AnalysisService:
    """Queries and removes persisted analysis sessions."""

    def list_analyses(
        self,
        db: Session,
        *,
        limit: int = 25,
        offset: int = 0,
        workflow_type: str | None = None,
    ) -> SavedAnalysisListResponse:
        repo = AnalysisRepository(db)
        total, rows = repo.list_sessions(limit=limit, offset=offset, workflow_type=workflow_type)
        return SavedAnalysisListResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[_to_summary(r) for r in rows],
        )

    def get_analysis(self, db: Session, analysis_id: str) -> SavedAnalysisDetail:
        repo = AnalysisRepository(db)
        return _to_detail(repo.get_session(analysis_id))

    def delete_analysis(self, db: Session, analysis_id: str) -> DeleteAnalysisResponse:
        repo = AnalysisRepository(db)
        repo.delete_session(analysis_id)
        return DeleteAnalysisResponse(deleted=True, analysis_id=analysis_id)
