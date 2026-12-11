export interface ApiErrorBody {
  error_code: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  app_version: string;
  device: string;
  cuda_available: boolean;
  demo_mode: boolean;
  database_ready: boolean;
  registered_models: number;
  available_models: number;
  cached_models: string[];
  github_repo_url: string;
}

export interface PreprocessInfo {
  input_size: [number, number];
  mode: string;
  resize_strategy: string;
  interpolation: string;
  antialias: boolean;
  mean: number[];
  std: number[];
  verified: boolean;
}

export type ModelAvailability = "available" | "not_installed" | "invalid_artifact" | "unavailable";

export interface ModelSummary {
  model_id: string;
  display_name: string;
  architecture: string;
  short_description: string;
  experiment_id: string;
  seed: number | null;
  checkpoint_epoch: number | null;
  checkpoint_sha256: string | null;
  config_path?: string | null;
  metrics_path?: string | null;
  training_strategy?: string;
  dataset_release: string;
  input_size: [number, number];
  preprocessing: PreprocessInfo;
  label_mapping: Record<string, string>;
  decision_threshold: number;
  output_type: string;
  calibrated: boolean;
  calibration_available?: boolean;
  frozen_temperature?: number | null;
  calibration_source?: string | null;
  is_default?: boolean;
  default_for_architecture: boolean;
  availability: ModelAvailability;
  availability_reason: string | null;
  contract_verified: boolean;
  demo_runnable: boolean;
  research_metadata?: Record<string, unknown>;
  notes: string;
}

export interface ModelListResponse {
  demo_mode: boolean;
  manifest_source: string;
  default_model_id?: string | null;
  total: number;
  available_count: number;
  models: ModelSummary[];
}

export interface ModelIdentityPayload {
  id: string;
  architecture: string;
  architecture_key: string;
  experiment_id: string;
  seed: number | null;
  checkpoint_epoch: number | null;
  checkpoint_sha256: string | null;
  dataset_release: string;
}

export type InferenceMode = "raw" | "calibrated";

export interface PredictionPayload {
  label: "REAL" | "FAKE";
  display_label: string;
  raw_logit: number | null;
  ai_score: number;
  real_score: number;
  predicted_class_score?: number;
  threshold: number;
  threshold_is_custom: boolean;
  calibrated: boolean;
  inference_mode?: InferenceMode;
  temperature?: number;
  raw_ai_score?: number | null;
  raw_real_score?: number | null;
  threshold_space?: string;
}

export interface ImageInfoPayload {
  filename: string;
  format: string;
  width: number;
  height: number;
  size_bytes: number;
  sha256: string;
}

export interface ExecutionPayload {
  device: string;
  input_size: [number, number];
  model_load_time_ms: number;
  preprocess_time_ms: number;
  inference_time_ms: number;
  total_time_ms: number;
  cache_hit: boolean;
}

export interface PredictResponse {
  analysis_id: string | null;
  persisted: boolean;
  status: string;
  is_demo: boolean;
  model: ModelIdentityPayload;
  prediction: PredictionPayload;
  image: ImageInfoPayload;
  execution: ExecutionPayload;
  disclaimer: string;
}

export interface CompareModelItem {
  model_id: string;
  display_name: string;
  architecture: string;
  experiment_id: string;
  seed: number | null;
  inference_mode?: InferenceMode;
  temperature?: number;
  status: "completed" | "unavailable" | "failed";
  error_code: string | null;
  error_message: string | null;
  is_demo: boolean;
  prediction: PredictionPayload | null;
  execution: ExecutionPayload | null;
}

export interface CompareAgreementSummary {
  completed_models: number;
  fake_count: number;
  real_count: number;
  unanimous: boolean | null;
  summary_text: string;
  scientific_note: string;
}

export interface CompareResponse {
  analysis_id: string | null;
  persisted: boolean;
  status: string;
  is_demo: boolean;
  image: ImageInfoPayload;
  results: CompareModelItem[];
  agreement: CompareAgreementSummary;
}

export interface RobustnessConditionOutcome {
  condition_id: string;
  label: string;
  transformation_type: string;
  is_experimental: boolean;
  params: Record<string, unknown>;
  transformed_width: number;
  transformed_height: number;
  transformed_size_bytes: number;
  original_score: number;
  transformed_score: number;
  score_delta: number;
  original_label: "REAL" | "FAKE";
  transformed_label: "REAL" | "FAKE";
  transformed_display_label: string;
  prediction_changed: boolean;
  inference_time_ms: number;
  preview_data_url: string | null;
}

export interface RobustnessResponse {
  analysis_id: string | null;
  persisted: boolean;
  status: string;
  is_demo: boolean;
  model: ModelIdentityPayload;
  image: ImageInfoPayload;
  baseline: PredictionPayload;
  baseline_execution: ExecutionPayload;
  conditions: RobustnessConditionOutcome[];
  scientific_note: string;
}

export interface SavedAnalysisSummary {
  analysis_id: string;
  created_at: string;
  workflow_type: string;
  status: string;
  filename: string;
  image_format: string;
  width: number;
  height: number;
  size_bytes: number;
  image_sha256: string;
  prediction_count: number;
  transformation_count: number;
  primary_model_id: string | null;
  primary_experiment_id?: string | null;
  primary_label: string | null;
  primary_ai_score: number | null;
  primary_real_score?: number | null;
  primary_predicted_class_score?: number | null;
  primary_inference_mode?: InferenceMode;
  primary_temperature?: number;
  primary_calibrated?: boolean;
}

export interface SavedAnalysisListResponse {
  total: number;
  limit: number;
  offset: number;
  items: SavedAnalysisSummary[];
}

export interface DeleteAnalysisResponse {
  deleted: boolean;
  analysis_id: string;
}

export interface ResearchOverviewResponse {
  project_name: string;
  application_name: string;
  repository_url: string;
  dataset: {
    release_id: string;
    source_repository: string;
    source_revision: string;
    sampling_plan_id: string;
    total_images: number;
    real_images: number;
    fake_images: number;
    splits: Record<string, { total: number; real: number; fake: number; status: string }>;
    seen_generators: string[];
    unseen_generators: string[];
    label_convention: Record<string, string>;
    quality_status: string;
  };
  architectures: Array<{
    architecture: string;
    display_name: string;
    classifier_head: string;
    parameters: number | null;
    input_size: [number, number];
    research_status: string;
    local_available_checkpoints: number;
    registered_variants: string[];
    notes: string;
  }>;
  experiments: Array<{
    experiment_id: string;
    name: string;
    jpeg_augmentation: boolean;
    resolution_augmentation: boolean;
    seeds: number[];
    status: string;
    architecture: string;
    selected_epochs: Record<string, number>;
  }>;
  methodology: string[];
  limitations: string[];
  provenance_sources: Array<{ artifact: string; scope: string; status: string }>;
}

export interface ResearchBenchmarksResponse {
  dataset_release: string;
  evidence_scope: string;
  test_sets_status: Record<string, string>;
  resnet50_b00_multiseed_dev: Array<{
    model_id: string;
    seed: number;
    selected_epoch: number;
    completed_epochs: number;
    split: string;
    accuracy: number;
    macro_f1: number;
    auroc: number;
    average_precision: number;
    loss: number;
    fp: number;
    fn: number;
    total_errors: number;
    calibrated: boolean;
    provenance: string;
  }>;
  resnet50_b00_dev_summary: {
    split: string;
    seeds: number[];
    threshold: number;
    macro_f1_mean: number;
    auroc_mean: number;
    fpr_mean: number;
    fnr_mean: number;
    provenance: string;
  };
  m2_intervention_dev: Array<{
    condition_id: string;
    condition: string;
    family: string;
    macro_f1_mean: number;
    delta_macro_f1_pp: number;
    ci_95_low_pp: number;
    ci_95_high_pp: number;
    auroc_mean: number;
    fpr_mean: number;
    fnr_mean: number;
  }>;
  m2_metadata_predictability_dev: Array<{
    baseline: string;
    macro_f1: number;
    note: string;
  }>;
  seed42_six_model_comparison?: Array<{
    model_id: string;
    arm: string;
    checkpoint_epoch: number;
    checkpoint_sha256: string;
    frozen_temperature: number;
    dev_clean_macro_f1_pct: number;
    seen_clean_macro_f1_pct: number;
    unseen_clean_macro_f1_pct: number;
    mean_corrupted_unseen_macro_f1_pct: number;
    worst_corrupted_unseen_macro_f1_pct: number;
    external_clean_macro_f1_pct: number;
    raw_unseen_saturation_pct: number;
    calibrated_unseen_saturation_pct?: number;
    raw_external_saturation_pct: number;
    calibrated_external_saturation_pct: number;
  }>;
  seed42_calibration_transfer_external?: Array<{
    arm: string;
    raw_saturation_pct: number;
    calibrated_saturation_pct: number;
    raw_ece_pp: number;
    calibrated_ece_pp: number;
    raw_nll: number;
    calibrated_nll: number;
    raw_high_conf_errors_999: number;
    calibrated_high_conf_errors_999: number;
  }>;
  seed42_evidence_metadata?: Record<string, unknown>;
  scratch_b00_benchmark?: {
    model_id: string;
    experiment_id: string;
    architecture: string;
    initialization: string;
    training_strategy: string;
    seed: number;
    completed_epochs: number;
    selected_epoch: number;
    parameters: number;
    classifier_head: string;
    decision_threshold: number;
    calibrated: boolean;
    checkpoint_sha256: string;
    manifest_sha256: string;
    dataset_release: string;
    evidence_scope: string;
    splits: Array<{
      split_key: string;
      split_label: string;
      num_samples: number;
      accuracy: number;
      macro_f1: number;
      auroc: number;
      recall_fake: number;
      precision_fake: number;
      ece: number;
      loss: number;
    }>;
    generalization_gaps_pp: {
      dev_to_seen_pp: number;
      dev_to_unseen_pp: number;
      seen_to_unseen_pp: number;
    };
    provenance: string;
  } | null;
  other_architectures_status: Array<{
    architecture: string;
    dev_metrics: unknown;
    seen_test_metrics: unknown;
    unseen_test_metrics: unknown;
    status: string;
  }>;
  scientific_cautions: string[];
}

export interface SelectedImageAsset {
  /** Exact original unmodified File object sent to backend multipart endpoints. */
  file: File;
  /** Temporary blob URL revoked cleanly upon image replacement or unmount. */
  previewUrl: string;
  filename: string;
  sizeBytes: number;
  width: number;
  height: number;
  formatLabel: string;
  sourceKind: "upload" | "sample";
  sampleId?: string;
  /** Unique client key incremented on every selection so stale API results are ignored. */
  selectionKey: string;
}

export interface SampleImageItem {
  id: string;
  title: string;
  filename: string;
  url: string;
  formatLabel: string;
}
