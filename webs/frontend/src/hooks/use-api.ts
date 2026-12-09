import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  deleteSavedAnalysis,
  fetchSavedAnalyses,
  runComparison,
  runPrediction,
  runRobustness,
  type CompareRequestParams,
  type PredictRequestParams,
  type RobustnessRequestParams,
} from "@/services/analyses-api";
import {
  fetchHealth,
  fetchModels,
  fetchResearchBenchmarks,
  fetchResearchOverview,
} from "@/services/models-api";

export function useHealthQuery() {
  return useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    staleTime: 30_000,
    retry: 1,
  });
}

export function useModelsQuery() {
  return useQuery({
    queryKey: ["models"],
    queryFn: fetchModels,
    staleTime: 30_000,
    retry: 1,
  });
}

export function useResearchOverviewQuery() {
  return useQuery({
    queryKey: ["research", "overview"],
    queryFn: fetchResearchOverview,
    staleTime: 60_000,
  });
}

export function useResearchBenchmarksQuery() {
  return useQuery({
    queryKey: ["research", "benchmarks"],
    queryFn: fetchResearchBenchmarks,
    staleTime: 60_000,
  });
}

export function useSavedAnalysesQuery(limit = 20) {
  return useQuery({
    queryKey: ["analyses", limit],
    queryFn: () => fetchSavedAnalyses(limit, 0),
    staleTime: 10_000,
  });
}

export function usePredictMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (params: PredictRequestParams) => runPrediction(params),
    onSuccess: (data) => {
      if (data.persisted) {
        void qc.invalidateQueries({ queryKey: ["analyses"] });
      }
    },
  });
}

export function useCompareMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (params: CompareRequestParams) => runComparison(params),
    onSuccess: (data) => {
      if (data.persisted) {
        void qc.invalidateQueries({ queryKey: ["analyses"] });
      }
    },
  });
}

export function useRobustnessMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (params: RobustnessRequestParams) => runRobustness(params),
    onSuccess: (data) => {
      if (data.persisted) {
        void qc.invalidateQueries({ queryKey: ["analyses"] });
      }
    },
  });
}

export function useDeleteAnalysisMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (analysisId: string) => deleteSavedAnalysis(analysisId),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["analyses"] });
    },
  });
}
