"""SQLAlchemy repository for saving, querying, and deleting analysis history."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import ResourceNotFoundError, StoragePersistenceError
from app.db.models import AnalysisSession, PredictionResult, TransformationResult
from app.ml.inference_engine import InferenceExecutionResult
from app.ml.preprocessing import ValidatedImage


class AnalysisRepository:
    """Encapsulates transactional persistence for analysis sessions and outputs."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_session_with_predictions(
        self,
        *,
        workflow_type: str,
        image: ValidatedImage,
        executions: list[InferenceExecutionResult],
        transformations: list[dict[str, Any]] | None = None,
        status: str = "completed",
    ) -> AnalysisSession:
        """Persist a real analysis session and its predictions/transformations atomically."""
        session_id = str(uuid.uuid4())
        try:
            session_obj = AnalysisSession(
                id=session_id,
                workflow_type=workflow_type,
                image_sha256=image.sha256,
                filename=image.filename,
                image_format=image.image_format,
                width=image.width,
                height=image.height,
                size_bytes=image.size_bytes,
                status=status,
                is_demo=False,
            )
            self._db.add(session_obj)

            pred_objs: list[PredictionResult] = []
            for exe in executions:
                pred = PredictionResult(
                    id=str(uuid.uuid4()),
                    analysis_session_id=session_id,
                    model_id=exe.entry.model_id,
                    architecture=exe.entry.display_name,
                    experiment_id=exe.entry.experiment_id,
                    seed=exe.entry.seed,
                    checkpoint_epoch=exe.entry.checkpoint_epoch,
                    checkpoint_sha256=exe.entry.actual_sha256 or exe.entry.expected_sha256,
                    dataset_release=exe.entry.dataset_release,
                    raw_logit=exe.raw_logit,
                    ai_score=exe.ai_score,
                    real_score=exe.real_score,
                    predicted_label=exe.label,
                    decision_threshold=exe.threshold,
                    threshold_is_custom=exe.threshold_is_custom,
                    calibrated=exe.calibrated,
                    inference_mode=exe.inference_mode,
                    temperature=exe.temperature,
                    device=exe.device,
                    input_width=exe.input_size[0],
                    input_height=exe.input_size[1],
                    model_load_time_ms=exe.model_load_time_ms,
                    preprocess_time_ms=exe.preprocess_time_ms,
                    inference_time_ms=exe.inference_time_ms,
                    total_time_ms=exe.total_time_ms,
                    cache_hit=exe.cache_hit,
                    is_demo=False,
                )
                self._db.add(pred)
                pred_objs.append(pred)

            if transformations and pred_objs:
                base_pred_id = pred_objs[0].id
                for tr in transformations:
                    tr_obj = TransformationResult(
                        id=str(uuid.uuid4()),
                        analysis_session_id=session_id,
                        prediction_result_id=base_pred_id,
                        condition_id=str(tr["condition_id"]),
                        transformation_type=str(tr["transformation_type"]),
                        transformation_params=dict(tr["params"]),
                        is_experimental=bool(tr["is_experimental"]),
                        transformed_width=int(tr["transformed_width"]),
                        transformed_height=int(tr["transformed_height"]),
                        transformed_size_bytes=int(tr["transformed_size_bytes"]),
                        original_score=float(tr["original_score"]),
                        transformed_score=float(tr["transformed_score"]),
                        score_delta=float(tr["score_delta"]),
                        original_label=str(tr["original_label"]),
                        transformed_label=str(tr["transformed_label"]),
                        prediction_changed=bool(tr["prediction_changed"]),
                        inference_time_ms=float(tr["inference_time_ms"]),
                    )
                    self._db.add(tr_obj)

            self._db.commit()
            self._db.refresh(session_obj)
            return session_obj
        except SQLAlchemyError as exc:
            self._db.rollback()
            raise StoragePersistenceError(
                "Failed to persist analysis session to database."
            ) from exc

    def list_sessions(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        workflow_type: str | None = None,
    ) -> tuple[int, list[AnalysisSession]]:
        base_stmt = select(AnalysisSession).where(AnalysisSession.is_demo.is_(False))
        count_stmt = (
            select(func.count())
            .select_from(AnalysisSession)
            .where(AnalysisSession.is_demo.is_(False))
        )

        if workflow_type:
            base_stmt = base_stmt.where(AnalysisSession.workflow_type == workflow_type)
            count_stmt = count_stmt.where(AnalysisSession.workflow_type == workflow_type)

        total = int(self._db.execute(count_stmt).scalar_one())
        rows = (
            self._db.execute(
                base_stmt.options(
                    selectinload(AnalysisSession.predictions),
                    selectinload(AnalysisSession.transformations),
                )
                .order_by(AnalysisSession.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return total, list(rows)

    def get_session(self, analysis_id: str) -> AnalysisSession:
        stmt = (
            select(AnalysisSession)
            .where(AnalysisSession.id == analysis_id)
            .options(
                selectinload(AnalysisSession.predictions),
                selectinload(AnalysisSession.transformations),
            )
        )
        obj = self._db.execute(stmt).scalar_one_or_none()
        if obj is None:
            raise ResourceNotFoundError(f"Analysis '{analysis_id}' was not found.")
        return obj

    def delete_session(self, analysis_id: str) -> None:
        obj = self.get_session(analysis_id)
        try:
            self._db.delete(obj)
            self._db.commit()
        except SQLAlchemyError as exc:
            self._db.rollback()
            raise StoragePersistenceError("Failed to delete analysis session.") from exc
