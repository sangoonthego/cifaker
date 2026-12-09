"""Initial Cifaker analysis, prediction, and robustness persistence schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-09 12:00:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "analysis_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("workflow_type", sa.String(length=32), nullable=False),
        sa.Column("image_sha256", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("image_format", sa.String(length=32), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("is_demo", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.String(length=512), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analysis_sessions_created_at", "analysis_sessions", ["created_at"])
    op.create_index("ix_analysis_sessions_workflow_type", "analysis_sessions", ["workflow_type"])
    op.create_index("ix_analysis_sessions_image_sha256", "analysis_sessions", ["image_sha256"])

    op.create_table(
        "prediction_results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("analysis_session_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("architecture", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=32), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=True),
        sa.Column("checkpoint_epoch", sa.Integer(), nullable=True),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=True),
        sa.Column("dataset_release", sa.String(length=64), nullable=False),
        sa.Column("raw_logit", sa.Float(), nullable=True),
        sa.Column("ai_score", sa.Float(), nullable=False),
        sa.Column("real_score", sa.Float(), nullable=False),
        sa.Column("predicted_label", sa.String(length=16), nullable=False),
        sa.Column("decision_threshold", sa.Float(), nullable=False),
        sa.Column("threshold_is_custom", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("calibrated", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("device", sa.String(length=32), nullable=False),
        sa.Column("input_width", sa.Integer(), nullable=False),
        sa.Column("input_height", sa.Integer(), nullable=False),
        sa.Column("model_load_time_ms", sa.Float(), nullable=False),
        sa.Column("preprocess_time_ms", sa.Float(), nullable=False),
        sa.Column("inference_time_ms", sa.Float(), nullable=False),
        sa.Column("total_time_ms", sa.Float(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("is_demo", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["analysis_session_id"], ["analysis_sessions.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_prediction_results_analysis_session_id", "prediction_results", ["analysis_session_id"]
    )
    op.create_index("ix_prediction_results_model_id", "prediction_results", ["model_id"])
    op.create_index(
        "ix_prediction_results_session_model",
        "prediction_results",
        ["analysis_session_id", "model_id"],
    )

    op.create_table(
        "transformation_results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("analysis_session_id", sa.String(length=36), nullable=False),
        sa.Column("prediction_result_id", sa.String(length=36), nullable=False),
        sa.Column("condition_id", sa.String(length=32), nullable=False),
        sa.Column("transformation_type", sa.String(length=32), nullable=False),
        sa.Column("transformation_params", sa.JSON(), nullable=False),
        sa.Column("is_experimental", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("transformed_width", sa.Integer(), nullable=False),
        sa.Column("transformed_height", sa.Integer(), nullable=False),
        sa.Column("transformed_size_bytes", sa.Integer(), nullable=False),
        sa.Column("original_score", sa.Float(), nullable=False),
        sa.Column("transformed_score", sa.Float(), nullable=False),
        sa.Column("score_delta", sa.Float(), nullable=False),
        sa.Column("original_label", sa.String(length=16), nullable=False),
        sa.Column("transformed_label", sa.String(length=16), nullable=False),
        sa.Column("prediction_changed", sa.Boolean(), nullable=False),
        sa.Column("inference_time_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["analysis_session_id"], ["analysis_sessions.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["prediction_result_id"], ["prediction_results.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_transformation_results_analysis_session_id",
        "transformation_results",
        ["analysis_session_id"],
    )
    op.create_index(
        "ix_transformation_results_prediction_result_id",
        "transformation_results",
        ["prediction_result_id"],
    )


def downgrade() -> None:
    op.drop_table("transformation_results")
    op.drop_table("prediction_results")
    op.drop_table("analysis_sessions")
