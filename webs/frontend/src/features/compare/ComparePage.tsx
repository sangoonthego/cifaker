import React, { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  GitCompare,
  Info,
  Loader2,
  Play,
  Zap,
} from "lucide-react";
import { useCompareMutation, useModelsQuery } from "@/hooks/use-api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { ApiClientError } from "@/services/api-client";
import { formatBytes, formatMs } from "@/utils/format";
import { derivePredictionDisplay } from "@/utils/prediction-display";
import type { InferenceMode } from "@/types/api";

export const ComparePage: React.FC = () => {
  const selectedImage = useAnalysisStore((s) => s.selectedImage);
  const threshold = useAnalysisStore((s) => s.threshold);
  const lastComparison = useAnalysisStore((s) => s.lastComparison);
  const setLastComparison = useAnalysisStore((s) => s.setLastComparison);

  const { data: modelsData, isLoading: modelsLoading } = useModelsQuery();
  const compareMutation = useCompareMutation();

  const defaultModels = useMemo(() => {
    const all = modelsData?.models ?? [];
    const available = all.filter((m) => m.availability === "available");
    if (available.length >= 2) {
      // Default to SCRATCH_B00 + B00 baseline for fast side-by-side comparison; user can toggle all installed models
      const pair = available.filter(
        (m) => m.model_id === "resnet50-scratch-b00-seed42" || m.model_id === "resnet50-b00-seed42",
      );
      return pair.length >= 2 ? pair : available.slice(0, 2);
    }
    const defaults = all.filter((m) => m.default_for_architecture);
    return defaults.length > 0 ? defaults : all;
  }, [modelsData]);

  const [selectedIds, setSelectedIds] = useState<string[] | null>(null);
  const [compareMode, setCompareMode] = useState<"raw" | "calibrated" | "both">("raw");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const activeIds = useMemo(() => {
    if (selectedIds !== null) return selectedIds;
    return defaultModels.map((m) => m.model_id);
  }, [selectedIds, defaultModels]);

  const currentResult =
    selectedImage && lastComparison?.imageSelectionKey === selectedImage.selectionKey
      ? lastComparison.result
      : null;

  const isStaleThreshold = Boolean(
    currentResult && lastComparison && Math.abs(lastComparison.threshold - threshold) > 1e-6,
  );

  function toggleModel(modelId: string) {
    const base = activeIds;
    const exists = base.includes(modelId);
    const next = exists ? base.filter((id) => id !== modelId) : [...base, modelId];
    setSelectedIds(next);
  }

  async function handleCompare() {
    if (!selectedImage || activeIds.length === 0 || compareMutation.isPending) return;
    setErrorMessage(null);
    const imgKey = selectedImage.selectionKey;
    const activeThresh = threshold;
    const inferenceMode: InferenceMode = compareMode === "calibrated" ? "calibrated" : "raw";
    const compareRawVsCalibrated = compareMode === "both";
    try {
      const resp = await compareMutation.mutateAsync({
        file: selectedImage.file,
        modelIds: activeIds,
        threshold: activeThresh,
        inferenceMode,
        compareRawVsCalibrated,
      });
      setLastComparison({
        result: resp,
        imageSelectionKey: imgKey,
        threshold: activeThresh,
        inferenceMode,
        compareRawVsCalibrated,
      });
    } catch (err) {
      setErrorMessage(
        err instanceof ApiClientError
          ? err.message
          : err instanceof Error
            ? err.message
            : "Comparison failed.",
      );
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-serif-editorial text-[42px] leading-[1.08] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[48px]">
            Compare architectures.
          </h1>
          <p className="mt-2 text-[15px] text-[var(--text-secondary)]">
            Evaluate the same original image across registered CNN models side by side.
          </p>
        </div>

        <Link
          to="/analyze"
          className="btn-secondary-charcoal inline-flex items-center gap-1.5 px-3.5 py-2 text-[13px] font-medium no-underline"
        >
          <span>Back to Analyze</span>
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {!selectedImage ? (
        <section
          data-testid="compare-no-image"
          className="surface-panel flex flex-col items-center justify-center p-10 text-center"
        >
          <p className="font-serif-editorial text-[28px] text-[var(--text-primary)]">
            No active image in session
          </p>
          <p className="mt-2 max-w-[440px] text-[14px] text-[var(--text-secondary)]">
            Select or upload an image on the Analyze workspace first. Your original image stays
            loaded as you switch between Analyze, Compare, and Robustness.
          </p>
          <Link
            to="/analyze"
            className="btn-primary-luminous mt-5 inline-flex items-center gap-2 px-5 py-2.5 text-[14px] font-semibold no-underline"
          >
            Select an image
            <ArrowRight className="h-4 w-4" />
          </Link>
        </section>
      ) : (
        <div className="grid grid-cols-1 items-start gap-7 lg:grid-cols-[360px_1fr]">
          {/* Left: Shared Original Image + Model Checklist */}
          <div className="min-w-0 space-y-5">
            <section className="surface-panel p-5">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-[14px] font-medium text-[var(--text-primary)]">
                  Active original image
                </span>
                <span className="surface-chip px-2 py-0.5 font-mono-tech text-[11px] text-[var(--text-secondary)]">
                  {selectedImage.formatLabel}
                </span>
              </div>
              <div className="aspect-[4/3] overflow-hidden rounded-[10px] border border-[var(--border-subtle)] bg-[#101010]">
                <img
                  src={selectedImage.previewUrl}
                  alt={selectedImage.filename}
                  className="h-full w-full object-contain"
                  data-testid="compare-active-image"
                />
              </div>
              <div className="mt-3 space-y-1 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                <div className="truncate text-[var(--text-body)]" title={selectedImage.filename}>
                  {selectedImage.filename}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span>
                    {selectedImage.width} × {selectedImage.height}
                  </span>
                  <span>·</span>
                  <span>{formatBytes(selectedImage.sizeBytes)}</span>
                </div>
              </div>
            </section>

            <section className="surface-panel p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <GitCompare className="h-4 w-4 text-[var(--text-secondary)]" />
                  <h2 className="font-sans text-[15px] font-medium text-[var(--text-primary)]">
                    Models to compare
                  </h2>
                </div>
                {(modelsData?.available_count ?? 0) >= 6 ? (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedIds(
                          (modelsData?.models ?? [])
                            .filter((m) => m.availability === "available")
                            .map((m) => m.model_id),
                        )
                      }
                      className="surface-chip cursor-pointer px-2 py-0.5 font-mono-tech text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    >
                      All {modelsData?.available_count}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedIds(["resnet50-scratch-b00-seed42", "resnet50-b00-seed42"])
                      }
                      className="surface-chip cursor-pointer px-2 py-0.5 font-mono-tech text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    >
                      Scratch vs B00
                    </button>
                  </div>
                ) : null}
              </div>

              {/* Inference Mode Toggle (Raw / Calibrated / Both) */}
              <div className="mb-3 flex rounded-[8px] border border-[var(--border)] bg-[var(--surface-inset)] p-0.5 font-mono-tech text-[11px]">
                {(
                  [
                    ["raw", "Raw"],
                    ["calibrated", "Calibrated"],
                    ["both", "Raw vs Cal"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    data-testid={`compare-mode-${key}`}
                    onClick={() => setCompareMode(key)}
                    className={[
                      "flex-1 cursor-pointer rounded-[6px] px-2 py-1 transition-colors",
                      compareMode === key
                        ? "bg-[var(--surface-elevated)] font-medium text-[var(--text-primary)]"
                        : "text-[var(--text-muted)] hover:text-[var(--text-secondary)]",
                    ].join(" ")}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {modelsLoading ? (
                <p className="text-[13px] text-[var(--text-muted)]">Loading models…</p>
              ) : (
                <div className="space-y-2">
                  {(modelsData?.models ?? []).map((m) => {
                    const checked = activeIds.includes(m.model_id);
                    const available =
                      m.availability === "available" ||
                      (Boolean(modelsData?.demo_mode) && m.demo_runnable);
                    return (
                      <label
                        key={m.model_id}
                        className={[
                          "flex cursor-pointer items-center justify-between gap-3 rounded-[10px] border px-3 py-2.5 text-[13px] transition-colors",
                          checked
                            ? "border-[var(--border-active)] bg-[var(--surface-elevated)]"
                            : "border-[var(--border-subtle)] bg-[var(--surface-inset)] hover:border-[var(--border-highlight)]",
                        ].join(" ")}
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleModel(m.model_id)}
                            className="h-4 w-4 cursor-pointer accent-[var(--text-primary)]"
                          />
                          <div className="min-w-0">
                            <div className="truncate font-medium text-[var(--text-primary)]">
                              {m.display_name}{" "}
                              <span className="font-mono-tech text-[11.5px] font-normal text-[var(--text-muted)]">
                                {m.experiment_id} · s{m.seed ?? "—"}
                              </span>
                            </div>
                          </div>
                        </div>
                        <span className="shrink-0 font-mono-tech text-[11px] text-[var(--text-muted)]">
                          {m.availability === "available"
                            ? "Ready"
                            : available
                              ? "Demo"
                              : "Unavailable"}
                        </span>
                      </label>
                    );
                  })}
                </div>
              )}

              <button
                type="button"
                disabled={activeIds.length === 0 || compareMutation.isPending}
                onClick={() => void handleCompare()}
                data-testid="run-compare-button"
                className="btn-primary-luminous mt-4 flex h-[44px] w-full cursor-pointer items-center justify-center gap-2 text-[14px] font-semibold"
              >
                {compareMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Running comparison…</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5 fill-current" />
                    <span>Run multi-model comparison</span>
                  </>
                )}
              </button>
            </section>
          </div>

          {/* Right: Comparison Outcome Grid + Observational Agreement */}
          <div className="min-w-0 space-y-5">
            {errorMessage ? (
              <div
                role="alert"
                className="surface-panel flex items-start gap-3 p-5 text-[13.5px] text-[var(--text-body)]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
                <span className="min-w-0 break-words">{errorMessage}</span>
              </div>
            ) : null}

            {isStaleThreshold ? (
              <div className="surface-chip flex items-center gap-2 px-4 py-2.5 text-[12.5px] text-[var(--text-secondary)]">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>
                  Decision threshold changed ({threshold.toFixed(2)}). Re-run comparison to refresh.
                </span>
              </div>
            ) : null}

            {currentResult ? (
              <>
                {/* Observational Agreement Summary */}
                <section className="surface-panel p-5" data-testid="compare-agreement-panel">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                      Model agreement
                    </h2>
                    <span className="surface-chip px-2.5 py-1 font-mono-tech text-[12px] text-[var(--text-secondary)]">
                      {currentResult.agreement.completed_models} completed ·{" "}
                      {currentResult.agreement.fake_count} AI / {currentResult.agreement.real_count}{" "}
                      Real
                    </span>
                  </div>
                  <p className="mt-2 text-[14.5px] text-[var(--text-primary)]">
                    {currentResult.agreement.summary_text}
                  </p>
                  <div className="mt-3 flex items-start gap-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-[12px] text-[var(--text-muted)]">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
                    <span>{currentResult.agreement.scientific_note}</span>
                  </div>
                </section>

                {/* Per-Model Breakdown */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {currentResult.results.map((item) => {
                    const display =
                      item.status === "completed" && item.prediction
                        ? derivePredictionDisplay(item.prediction)
                        : null;
                    const cardKey = `${item.model_id}-${item.inference_mode ?? "raw"}`;

                    return (
                      <article
                        key={cardKey}
                        className="surface-panel flex min-w-0 flex-col justify-between p-5"
                        data-testid={`compare-result-${cardKey}`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <h3 className="truncate text-[16px] font-medium text-[var(--text-primary)]">
                              {item.display_name}
                            </h3>
                            <p className="font-mono-tech text-[12px] text-[var(--text-muted)]">
                              {item.experiment_id} · Seed {item.seed ?? "—"} ·{" "}
                              {item.inference_mode === "calibrated"
                                ? `Cal T=${(item.temperature ?? 1).toFixed(2)}`
                                : "Raw T=1.00"}
                            </p>
                          </div>
                          <span className="surface-chip shrink-0 px-2 py-0.5 font-mono-tech text-[11px] text-[var(--text-secondary)]">
                            {item.status === "completed"
                              ? item.is_demo
                                ? "Demo"
                                : "Completed"
                              : item.status === "unavailable"
                                ? "Unavailable"
                                : "Failed"}
                          </span>
                        </div>

                        {item.status === "completed" && item.prediction && item.execution && display ? (
                          <div className="mt-4 space-y-3">
                            <div className="flex items-baseline justify-between gap-2">
                              <div>
                                <span
                                  data-testid={`compare-primary-score-${cardKey}`}
                                  className="text-[30px] font-normal tracking-[-0.02em] text-[var(--text-primary)] tabular-nums"
                                >
                                  {display.primaryPercentText}
                                </span>
                                <div className="text-[11px] text-[var(--text-muted)]">
                                  Predicted class score
                                </div>
                              </div>
                              <span className="font-serif-editorial text-right text-[21px] text-[var(--text-primary)]">
                                {display.displayLabel}
                              </span>
                            </div>

                            {/* Split Monochrome Class Bar */}
                            <div>
                              <div className="mb-1 flex items-center justify-between font-mono-tech text-[11px]">
                                <span
                                  className={
                                    display.predictedLabel === "REAL"
                                      ? "font-medium text-[var(--text-primary)]"
                                      : "text-[var(--text-muted)]"
                                  }
                                >
                                  Real {display.realPercentText}
                                </span>
                                <span
                                  className={
                                    display.predictedLabel === "FAKE"
                                      ? "font-medium text-[var(--text-primary)]"
                                      : "text-[var(--text-muted)]"
                                  }
                                >
                                  AI {display.aiPercentText}
                                </span>
                              </div>
                              <div className="score-bar-track flex h-2 w-full overflow-hidden">
                                <div
                                  className="h-full"
                                  style={{
                                    width: `${display.realPercent}%`,
                                    background:
                                      display.predictedLabel === "REAL"
                                        ? "var(--bar-fill)"
                                        : "var(--border-highlight)",
                                    opacity: display.predictedLabel === "REAL" ? 1 : 0.4,
                                  }}
                                />
                                <div
                                  className="h-full"
                                  style={{
                                    width: `${display.aiPercent}%`,
                                    background:
                                      display.predictedLabel === "FAKE"
                                        ? "var(--bar-fill)"
                                        : "var(--border-highlight)",
                                    opacity: display.predictedLabel === "FAKE" ? 1 : 0.4,
                                  }}
                                />
                              </div>
                            </div>

                            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2.5 font-mono-tech text-[11px] text-[var(--text-muted)]">
                              <span>
                                Logit:{" "}
                                {item.prediction.raw_logit !== null
                                  ? item.prediction.raw_logit.toFixed(3)
                                  : "—"}
                              </span>
                              <span>
                                {display.secondaryLabel}: {display.secondaryPercentText}
                              </span>
                              <span className="inline-flex items-center gap-1">
                                <Zap className="h-3 w-3" />
                                {formatMs(item.execution.inference_time_ms)}
                              </span>
                            </div>
                          </div>
                        ) : (
                          <div className="mt-4 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-[12.5px] text-[var(--text-muted)]">
                            {item.error_message || "Model checkpoint is not installed locally."}
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              </>
            ) : (
              <section className="surface-panel flex min-h-[300px] flex-col items-center justify-center p-8 text-center">
                <p className="font-serif-editorial text-[28px] text-[var(--text-primary)]">
                  Ready to compare models
                </p>
                <p className="mt-2 max-w-[440px] text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
                  Select one or more registered models on the left and run comparison. Unavailable
                  architectures are reported explicitly without fabricating predictions.
                </p>
              </section>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
