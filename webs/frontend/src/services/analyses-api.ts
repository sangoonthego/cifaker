import { apiRequest } from "@/services/api-client";
import type {
  CompareResponse,
  DeleteAnalysisResponse,
  InferenceMode,
  PredictResponse,
  RobustnessResponse,
  SavedAnalysisListResponse,
} from "@/types/api";

export interface PredictRequestParams {
  file: File;
  modelId: string;
  threshold?: number | null;
  inferenceMode?: InferenceMode;
  signal?: AbortSignal;
}

export function runPrediction({
  file,
  modelId,
  threshold,
  inferenceMode = "raw",
  signal,
}: PredictRequestParams): Promise<PredictResponse> {
  const form = new FormData();
  // Send exact original uploaded File bytes unmodified (never re-encoded via canvas!)
  form.append("image", file, file.name);
  form.append("model_id", modelId);
  form.append("inference_mode", inferenceMode);
  if (threshold !== undefined && threshold !== null) {
    form.append("threshold", String(threshold));
  }
  return apiRequest<PredictResponse>("/api/v1/predict", {
    method: "POST",
    body: form,
    signal,
  });
}

export interface CompareRequestParams {
  file: File;
  modelIds?: string[];
  threshold?: number | null;
  inferenceMode?: InferenceMode;
  compareRawVsCalibrated?: boolean;
  signal?: AbortSignal;
}

export function runComparison({
  file,
  modelIds,
  threshold,
  inferenceMode = "raw",
  compareRawVsCalibrated = false,
  signal,
}: CompareRequestParams): Promise<CompareResponse> {
  const form = new FormData();
  form.append("image", file, file.name);
  if (modelIds && modelIds.length > 0) {
    form.append("model_ids", modelIds.join(","));
  }
  if (threshold !== undefined && threshold !== null) {
    form.append("threshold", String(threshold));
  }
  form.append("inference_mode", inferenceMode);
  if (compareRawVsCalibrated) {
    form.append("compare_raw_vs_calibrated", "true");
  }
  return apiRequest<CompareResponse>("/api/v1/compare", {
    method: "POST",
    body: form,
    signal,
  });
}

export interface RobustnessRequestParams {
  file: File;
  modelId: string;
  presets?: string[];
  jpegQuality?: number | null;
  resolutionScale?: number | null;
  threshold?: number | null;
  inferenceMode?: InferenceMode;
  includePreviews?: boolean;
  signal?: AbortSignal;
}

export function runRobustness({
  file,
  modelId,
  presets,
  jpegQuality,
  resolutionScale,
  threshold,
  inferenceMode = "raw",
  includePreviews = true,
  signal,
}: RobustnessRequestParams): Promise<RobustnessResponse> {
  const form = new FormData();
  form.append("image", file, file.name);
  form.append("model_id", modelId);
  form.append("inference_mode", inferenceMode);
  if (presets && presets.length > 0) {
    form.append("presets", presets.join(","));
  }
  if (jpegQuality !== undefined && jpegQuality !== null) {
    form.append("jpeg_quality", String(jpegQuality));
  }
  if (resolutionScale !== undefined && resolutionScale !== null) {
    form.append("resolution_scale", String(resolutionScale));
  }
  if (threshold !== undefined && threshold !== null) {
    form.append("threshold", String(threshold));
  }
  form.append("include_previews", includePreviews ? "true" : "false");

  return apiRequest<RobustnessResponse>("/api/v1/robustness", {
    method: "POST",
    body: form,
    signal,
  });
}

export function fetchSavedAnalyses(limit = 20, offset = 0): Promise<SavedAnalysisListResponse> {
  return apiRequest<SavedAnalysisListResponse>(
    `/api/v1/analyses?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(offset)}`,
  );
}

export function deleteSavedAnalysis(analysisId: string): Promise<DeleteAnalysisResponse> {
  return apiRequest<DeleteAnalysisResponse>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}`,
    { method: "DELETE" },
  );
}
