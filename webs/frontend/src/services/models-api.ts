import { apiRequest } from "@/services/api-client";
import type {
  HealthResponse,
  ModelListResponse,
  ModelSummary,
  ResearchBenchmarksResponse,
  ResearchOverviewResponse,
} from "@/types/api";

export function fetchHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>("/health");
}

export function fetchModels(): Promise<ModelListResponse> {
  return apiRequest<ModelListResponse>("/api/v1/models");
}

export function fetchModelById(modelId: string): Promise<ModelSummary> {
  return apiRequest<ModelSummary>(`/api/v1/models/${encodeURIComponent(modelId)}`);
}

export function fetchResearchOverview(): Promise<ResearchOverviewResponse> {
  return apiRequest<ResearchOverviewResponse>("/api/v1/research/overview");
}

export function fetchResearchBenchmarks(): Promise<ResearchBenchmarksResponse> {
  return apiRequest<ResearchBenchmarksResponse>("/api/v1/research/benchmarks");
}
