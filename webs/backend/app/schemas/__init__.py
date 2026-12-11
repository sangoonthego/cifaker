"""Pydantic API schemas for Cifaker / ProofLens REST endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    device: str
    cuda_available: bool
    demo_mode: bool
    database_ready: bool
    registered_models: int
    available_models: int
    cached_models: list[str]
    github_repo_url: str


class PreprocessInfo(BaseModel):
    input_size: list[int]
    mode: str
    resize_strategy: str
    interpolation: str
    antialias: bool
    mean: list[float]
    std: list[float]
    verified: bool


class ModelSummary(BaseModel):
    model_id: str
    display_name: str
    architecture: str
    short_description: str
    experiment_id: str
    seed: int | None
    checkpoint_epoch: int | None
    checkpoint_sha256: str | None
    config_path: str | None = None
    metrics_path: str | None = None
    training_strategy: str = ""
    dataset_release: str
    input_size: list[int]
    preprocessing: PreprocessInfo
    label_mapping: dict[str, str]
    decision_threshold: float
    output_type: str
    calibrated: bool
    calibration_available: bool = False
    frozen_temperature: float | None = None
    calibration_source: str | None = None
    is_default: bool = False
    default_for_architecture: bool
    availability: str
    availability_reason: str | None
    contract_verified: bool
    demo_runnable: bool
    research_metadata: dict[str, Any] = Field(default_factory=dict)
    notes: str


class ModelListResponse(BaseModel):
    demo_mode: bool
    manifest_source: str
    default_model_id: str | None = None
    total: int
    available_count: int
    models: list[ModelSummary]


class ModelIdentityPayload(BaseModel):
    id: str
    architecture: str
    architecture_key: str
    experiment_id: str
    seed: int | None
    checkpoint_epoch: int | None
    checkpoint_sha256: str | None
    dataset_release: str


class PredictionPayload(BaseModel):
    label: str  # Internal research label: "REAL" or "FAKE"
    display_label: str  # Human-facing: "Likely AI-generated" or "Likely real"
    raw_logit: float | None
    ai_score: float
    real_score: float
    predicted_class_score: float
    threshold: float
    threshold_is_custom: bool
    calibrated: bool
    inference_mode: str = "raw"
    temperature: float = 1.0
    raw_ai_score: float | None = None
    raw_real_score: float | None = None
    threshold_space: str = "raw_probability"


class ImageInfoPayload(BaseModel):
    filename: str
    format: str
    width: int
    height: int
    size_bytes: int
    sha256: str


class ExecutionPayload(BaseModel):
    device: str
    input_size: list[int]
    model_load_time_ms: float
    preprocess_time_ms: float
    inference_time_ms: float
    total_time_ms: float
    cache_hit: bool


class PredictResponse(BaseModel):
    analysis_id: str | None
    persisted: bool
    status: str
    is_demo: bool
    model: ModelIdentityPayload
    prediction: PredictionPayload
    image: ImageInfoPayload
    execution: ExecutionPayload
    disclaimer: str


class CompareModelItem(BaseModel):
    model_id: str
    display_name: str
    architecture: str
    experiment_id: str
    seed: int | None
    inference_mode: str = "raw"
    temperature: float = 1.0
    status: str  # "completed", "unavailable", "failed"
    error_code: str | None = None
    error_message: str | None = None
    is_demo: bool = False
    prediction: PredictionPayload | None = None
    execution: ExecutionPayload | None = None


class CompareAgreementSummary(BaseModel):
    completed_models: int
    fake_count: int
    real_count: int
    unanimous: bool | None
    summary_text: str
    scientific_note: str


class CompareResponse(BaseModel):
    analysis_id: str | None
    persisted: bool
    status: str
    is_demo: bool
    image: ImageInfoPayload
    results: list[CompareModelItem]
    agreement: CompareAgreementSummary


class RobustnessConditionOutcome(BaseModel):
    condition_id: str
    label: str
    transformation_type: str
    is_experimental: bool
    params: dict[str, Any]
    transformed_width: int
    transformed_height: int
    transformed_size_bytes: int
    original_score: float
    transformed_score: float
    score_delta: float
    original_label: str
    transformed_label: str
    transformed_display_label: str
    prediction_changed: bool
    inference_time_ms: float
    preview_data_url: str | None = None


class RobustnessResponse(BaseModel):
    analysis_id: str | None
    persisted: bool
    status: str
    is_demo: bool
    model: ModelIdentityPayload
    image: ImageInfoPayload
    baseline: PredictionPayload
    baseline_execution: ExecutionPayload
    conditions: list[RobustnessConditionOutcome]
    scientific_note: str


class SavedPredictionItem(BaseModel):
    id: str
    model_id: str
    architecture: str
    experiment_id: str
    seed: int | None
    checkpoint_epoch: int | None
    checkpoint_sha256: str | None
    dataset_release: str
    raw_logit: float | None
    ai_score: float
    real_score: float
    predicted_label: str
    decision_threshold: float
    threshold_is_custom: bool
    calibrated: bool
    inference_mode: str = "raw"
    temperature: float = 1.0
    device: str
    input_size: list[int]
    model_load_time_ms: float
    preprocess_time_ms: float
    inference_time_ms: float
    total_time_ms: float
    cache_hit: bool
    created_at: datetime


class SavedTransformationItem(BaseModel):
    id: str
    condition_id: str
    transformation_type: str
    transformation_params: dict[str, Any]
    is_experimental: bool
    transformed_width: int
    transformed_height: int
    transformed_size_bytes: int
    original_score: float
    transformed_score: float
    score_delta: float
    original_label: str
    transformed_label: str
    prediction_changed: bool
    inference_time_ms: float
    created_at: datetime


class SavedAnalysisSummary(BaseModel):
    analysis_id: str
    created_at: datetime
    workflow_type: str
    status: str
    filename: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    image_sha256: str
    prediction_count: int
    transformation_count: int
    primary_model_id: str | None = None
    primary_experiment_id: str | None = None
    primary_label: str | None = None
    primary_ai_score: float | None = None
    primary_real_score: float | None = None
    primary_predicted_class_score: float | None = None
    primary_inference_mode: str = "raw"
    primary_temperature: float = 1.0
    primary_calibrated: bool = False


class SavedAnalysisDetail(BaseModel):
    analysis_id: str
    created_at: datetime
    workflow_type: str
    status: str
    filename: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    image_sha256: str
    predictions: list[SavedPredictionItem]
    transformations: list[SavedTransformationItem]


class SavedAnalysisListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[SavedAnalysisSummary]


class DeleteAnalysisResponse(BaseModel):
    deleted: bool
    analysis_id: str


class ResearchOverviewResponse(BaseModel):
    project_name: str
    application_name: str
    repository_url: str
    dataset: dict[str, Any]
    architectures: list[dict[str, Any]]
    experiments: list[dict[str, Any]]
    methodology: list[str]
    limitations: list[str]
    provenance_sources: list[dict[str, Any]]


class ResearchBenchmarksResponse(BaseModel):
    dataset_release: str
    evidence_scope: str
    test_sets_status: dict[str, str]
    resnet50_b00_multiseed_dev: list[dict[str, Any]]
    resnet50_b00_dev_summary: dict[str, Any]
    m2_intervention_dev: list[dict[str, Any]]
    m2_metadata_predictability_dev: list[dict[str, Any]]
    seed42_six_model_comparison: list[dict[str, Any]] = Field(default_factory=list)
    seed42_calibration_transfer_external: list[dict[str, Any]] = Field(default_factory=list)
    seed42_evidence_metadata: dict[str, Any] = Field(default_factory=dict)
    scratch_b00_benchmark: dict[str, Any] | None = None
    other_architectures_status: list[dict[str, Any]]
    scientific_cautions: list[str]
