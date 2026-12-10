import React, { useEffect, useMemo, useRef, useState } from "react";
import { useModelsQuery, usePredictMutation } from "@/hooks/use-api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { ImageWorkspaceCard } from "@/features/analyze/ImageWorkspaceCard";
import { ModelSelectorCard } from "@/features/analyze/ModelSelectorCard";
import { AnalysisResultCard, type InferencePhase } from "@/features/analyze/AnalysisResultCard";
import { SavedHistorySection } from "@/features/analyze/SavedHistorySection";
import { ApiClientError } from "@/services/api-client";

export const AnalyzePage: React.FC = () => {
  const selectedImage = useAnalysisStore((s) => s.selectedImage);
  const selectedModelId = useAnalysisStore((s) => s.selectedModelId);
  const inferenceMode = useAnalysisStore((s) => s.inferenceMode);
  const threshold = useAnalysisStore((s) => s.threshold);
  const lastPrediction = useAnalysisStore((s) => s.lastPrediction);
  const setSelectedModelId = useAnalysisStore((s) => s.setSelectedModelId);
  const setInferenceMode = useAnalysisStore((s) => s.setInferenceMode);
  const setLastPrediction = useAnalysisStore((s) => s.setLastPrediction);

  const { data: modelsData, isLoading: modelsLoading, error: modelsErr } = useModelsQuery();
  const predictMutation = usePredictMutation();

  const [phase, setPhase] = useState<InferencePhase>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const activeRequestIdRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  // Sync store default with backend default_model_id if selectedModelId is absent from manifest
  useEffect(() => {
    if (!modelsData || modelsData.models.length === 0) return;
    const exists = modelsData.models.some((m) => m.model_id === selectedModelId);
    if (!exists) {
      const targetId = modelsData.default_model_id || modelsData.models[0].model_id;
      const target = modelsData.models.find((m) => m.model_id === targetId) ?? modelsData.models[0];
      setSelectedModelId(target.model_id, target.decision_threshold);
    }
  }, [modelsData, selectedModelId, setSelectedModelId]);

  const selectedModel = useMemo(
    () =>
      modelsData?.models.find((m) => m.model_id === selectedModelId) ??
      modelsData?.models.find((m) => m.model_id === modelsData.default_model_id) ??
      modelsData?.models[0],
    [modelsData, selectedModelId],
  );

  // Reset to raw mode if user switches to a model without verified frozen calibration
  useEffect(() => {
    if (selectedModel && !selectedModel.calibration_available && inferenceMode === "calibrated") {
      setInferenceMode("raw");
    }
  }, [selectedModel, inferenceMode, setInferenceMode]);

  // Abort any in-flight request if image, model, mode, or threshold changes so stale responses never overwrite state
  useEffect(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    activeRequestIdRef.current += 1;
    setPhase("idle");
    setErrorMessage(null);
  }, [selectedImage?.selectionKey, selectedModelId, inferenceMode, threshold]);

  useEffect(() => {
    return () => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
    };
  }, []);

  // Only show lastPrediction if it belongs to the CURRENTLY selected image!
  const resultForCurrentImage =
    selectedImage && lastPrediction?.imageSelectionKey === selectedImage.selectionKey
      ? lastPrediction
      : null;

  const isStaleConfig = Boolean(
    resultForCurrentImage &&
      (resultForCurrentImage.modelId !== (selectedModel?.model_id ?? selectedModelId) ||
        resultForCurrentImage.inferenceMode !== inferenceMode ||
        Math.abs(resultForCurrentImage.threshold - threshold) > 1e-6),
  );

  async function handleAnalyze() {
    if (!selectedImage || !selectedModel || phase === "preparing" || phase === "running") {
      return;
    }

    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;
    const reqId = activeRequestIdRef.current + 1;
    activeRequestIdRef.current = reqId;

    setErrorMessage(null);
    setPhase("preparing");

    const imageKey = selectedImage.selectionKey;
    const modelId = selectedModel.model_id;
    const activeThreshold = threshold;
    const activeMode = selectedModel.calibration_available ? inferenceMode : "raw";

    try {
      setPhase("running");
      const response = await predictMutation.mutateAsync({
        file: selectedImage.file,
        modelId,
        threshold: activeThreshold,
        inferenceMode: activeMode,
        signal: controller.signal,
      });

      if (activeRequestIdRef.current !== reqId) {
        return;
      }

      setLastPrediction({
        result: response,
        imageSelectionKey: imageKey,
        modelId,
        threshold: activeThreshold,
        inferenceMode: activeMode,
      });
      setPhase("idle");
    } catch (err) {
      if (activeRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        setPhase("idle");
        return;
      }
      const msg =
        err instanceof ApiClientError
          ? err.message
          : err instanceof Error
            ? err.message
            : "Inference failed unexpectedly.";
      setErrorMessage(msg);
      setPhase("error");
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }

  return (
    <div>
      {/* Reference-faithful Two-Column Staggered Workspace (~46% Left / ~54% Right) */}
      <div className="grid grid-cols-1 items-start gap-7 lg:grid-cols-[46%_1fr] xl:gap-8">
        {/* Left Column: Editorial Hero + Input Image Panel */}
        <div className="min-w-0">
          <div className="mb-6 pt-1">
            <h1 className="font-serif-editorial text-[44px] leading-[1.06] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[50px] xl:text-[54px]">
              Look beyond the pixels.
            </h1>
            <p className="mt-2.5 text-[15px] leading-relaxed text-[var(--text-secondary)]">
              Detect AI-generated images, compare models, and explore reliability.
            </p>
          </div>

          <ImageWorkspaceCard />
        </div>

        {/* Right Column: Detection Model Panel + Analysis Result Panel */}
        <div className="min-w-0 space-y-6">
          <ModelSelectorCard
            modelsData={modelsData}
            modelsLoading={modelsLoading}
            modelsError={modelsErr instanceof Error ? modelsErr.message : null}
            isRunning={phase === "preparing" || phase === "running"}
            onAnalyze={() => void handleAnalyze()}
          />

          <AnalysisResultCard
            selectedImage={selectedImage}
            selectedModel={selectedModel}
            demoMode={Boolean(modelsData?.demo_mode)}
            threshold={threshold}
            phase={phase}
            errorMessage={errorMessage}
            result={resultForCurrentImage?.result ?? null}
            isStaleConfig={isStaleConfig}
          />
        </div>
      </div>

      {/* Collapsible Saved Analyses History Below the Primary Fold */}
      <SavedHistorySection />
    </div>
  );
};
