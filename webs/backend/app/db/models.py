"""Persistent SQLAlchemy entities for analyses, predictions, and robustness transformations.

Schema is PostgreSQL-portable while running on SQLite by default for local single-user MVP.
Raw uploaded image bytes are NOT stored in the database.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AnalysisSession(Base):
    """Single user-initiated analysis workflow session (predict, compare, or robustness)."""

    __tablename__ = "analysis_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )
    workflow_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    image_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_format: Mapped[str] = mapped_column(String(32), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)

    predictions: Mapped[list[PredictionResult]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PredictionResult.created_at",
    )
    transformations: Mapped[list[TransformationResult]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="TransformationResult.created_at",
    )


class PredictionResult(Base):
    """Model inference outcome coupled with exact model and checkpoint provenance."""

    __tablename__ = "prediction_results"
    __table_args__ = (
        Index("ix_prediction_results_session_model", "analysis_session_id", "model_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    analysis_session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("analysis_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str] = mapped_column(String(32), nullable=False)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    checkpoint_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    checkpoint_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dataset_release: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_logit: Mapped[float | None] = mapped_column(Float, nullable=True)
    ai_score: Mapped[float] = mapped_column(Float, nullable=False)
    real_score: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(16), nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_is_custom: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    inference_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="raw")
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    device: Mapped[str] = mapped_column(String(32), nullable=False)
    input_width: Mapped[int] = mapped_column(Integer, nullable=False)
    input_height: Mapped[int] = mapped_column(Integer, nullable=False)
    model_load_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    preprocess_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    inference_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    session: Mapped[AnalysisSession] = relationship(back_populates="predictions")
    transformations: Mapped[list[TransformationResult]] = relationship(
        back_populates="base_prediction",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class TransformationResult(Base):
    """Single controlled robustness perturbation outcome compared against the original image."""

    __tablename__ = "transformation_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    analysis_session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("analysis_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction_result_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("prediction_results.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    condition_id: Mapped[str] = mapped_column(String(32), nullable=False)
    transformation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    transformation_params: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_experimental: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    transformed_width: Mapped[int] = mapped_column(Integer, nullable=False)
    transformed_height: Mapped[int] = mapped_column(Integer, nullable=False)
    transformed_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    original_score: Mapped[float] = mapped_column(Float, nullable=False)
    transformed_score: Mapped[float] = mapped_column(Float, nullable=False)
    score_delta: Mapped[float] = mapped_column(Float, nullable=False)
    original_label: Mapped[str] = mapped_column(String(16), nullable=False)
    transformed_label: Mapped[str] = mapped_column(String(16), nullable=False)
    prediction_changed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    inference_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    session: Mapped[AnalysisSession] = relationship(back_populates="transformations")
    base_prediction: Mapped[PredictionResult] = relationship(back_populates="transformations")
