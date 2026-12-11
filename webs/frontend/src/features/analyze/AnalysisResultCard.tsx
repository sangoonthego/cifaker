import React, { useState } from "react";
import {
  AlertTriangle,
  BarChart2,
  ChevronDown,
  Image as ImageIcon,
  Info,
  Loader2,
  Maximize2,
  Zap,
} from "lucide-react";
import type { ModelSummary, PredictResponse, SelectedImageAsset } from "@/types/api";
import { formatMs } from "@/utils/format";
import { derivePredictionDisplay } from "@/utils/prediction-display";

export type InferencePhase =
  | "idle"
  | "preparing"
  | "running"
  | "error";

interface AnalysisResultCardProps {
  selectedImage: SelectedImageAsset | null;
  selectedModel: ModelSummary | undefined;
  demoMode: boolean;
  threshold: number;
  phase: InferencePhase;
  errorMessage: string | null;
  result: PredictResponse | null;
  isStaleConfig: boolean;
}

export const AnalysisResultCard: React.FC<AnalysisResultCardProps> = ({
  selectedImage,
  selectedModel,
  demoMode,
  threshold,
  phase,
  errorMessage,
  result,
  isStaleConfig,
}) => {
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);

  const isRunnable = Boolean(
    selectedModel &&
      (selectedModel.availability === "available" || (demoMode && selectedModel.demo_runnable)),
  );

  const badgeText = result
    ? result.model.architecture.includes(result.model.experiment_id)
      ? result.model.architecture
      : `${result.model.architecture} · ${result.model.experiment_id}`
    : selectedModel
      ? selectedModel.display_name.includes(selectedModel.experiment_id)
        ? selectedModel.display_name
        : `${selectedModel.display_name} · ${selectedModel.experiment_id}`
      : "—";

  const display = result ? derivePredictionDisplay(result.prediction) : null;
  const isRealPredicted = display?.predictedLabel === "REAL";
  const isFakePredicted = display?.predictedLabel === "FAKE";
  void threshold;

  return (
    <section
      aria-label="Analysis result"
      aria-live="polite"
      className="surface-panel min-w-0 p-5 sm:p-6"
      data-testid="analysis-result-card"
    >
      {/* Card Header */}
      <div className="mb-4 flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <BarChart2 className="mt-0.5 h-[18px] w-[18px] shrink-0 text-[var(--text-secondary)]" />
          <div>
            <h2 className="font-sans text-[17px] font-medium leading-snug tracking-[-0.01em] text-[var(--text-primary)]">
              Analysis result
            </h2>
            <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
              Detection outcome and key metrics for the input image.
            </p>
          </div>
        </div>

        <span className="surface-chip shrink-0 px-2.5 py-1 font-mono-tech text-[12px] text-[var(--text-body)]">
          {badgeText}
        </span>
      </div>

      {/* Explicit Stale-Result Notice (config/threshold changed after previous run on same image) */}
      {result && isStaleConfig ? (
        <div
          role="status"
          data-testid="stale-result-banner"
          className="mb-4 flex items-center gap-2 rounded-[10px] border border-[var(--border-highlight)] bg-[var(--surface-inset)] px-3.5 py-2 text-[12.5px] text-[var(--text-body)]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
          <span>
            Model or threshold settings changed since this prediction. Click{" "}
            <strong className="font-medium text-[var(--text-primary)]">Analyze image</strong> to
            refresh.
          </span>
        </div>
      ) : null}

      {/* Demo fixture provenance tag when opt-in demo mode generated the output */}
      {result?.is_demo ? (
        <div
          role="status"
          data-testid="demo-result-badge"
          className="mb-4 rounded-[10px] border border-[var(--border-highlight)] bg-[var(--surface-inset)] px-3.5 py-2 text-[12px] text-[var(--text-secondary)]"
        >
          <strong className="font-medium text-[var(--text-primary)]">Demo fixture output:</strong>{" "}
          Generated in opt-in demo mode (not real trained-checkpoint inference; not persisted).
        </div>
      ) : null}

      {/* State Machine Body */}
      {phase === "preparing" || phase === "running" ? (
        <div className="flex min-h-[210px] flex-col items-center justify-center gap-3 text-center">
          <Loader2 className="h-7 w-7 animate-spin text-[var(--text-primary)]" />
          <div>
            <p className="text-[15px] font-medium text-[var(--text-primary)]">
              {phase === "preparing" ? "Preparing original image…" : "Running model inference…"}
            </p>
            <p className="mt-1 text-[13px] text-[var(--text-muted)]">
              Validating file bytes, applying {selectedModel?.input_size[0] ?? 224}×
              {selectedModel?.input_size[1] ?? 224} preprocessing, and computing binary logit.
            </p>
          </div>
        </div>
      ) : phase === "error" && errorMessage ? (
        <div
          role="alert"
          data-testid="inference-error-state"
          className="flex min-h-[200px] flex-col items-center justify-center rounded-[12px] border border-[var(--border)] bg-[var(--surface-inset)] p-6 text-center"
        >
          <AlertTriangle className="mb-3 h-6 w-6 text-[var(--text-secondary)]" />
          <p className="text-[15px] font-medium text-[var(--text-primary)]">Analysis failed</p>
          <p className="mt-1.5 w-full max-w-[440px] break-words text-[13px] leading-relaxed text-[var(--text-secondary)]">
            {errorMessage}
          </p>
        </div>
      ) : result && display ? (
        <div className="animate-fade-in" data-testid="prediction-outcome">
          {/* Primary Score & Classification Row */}
          <div className="grid grid-cols-1 items-center gap-4 pb-4 sm:grid-cols-[auto_1fr] sm:gap-7">
            <div className="sm:border-r sm:border-[var(--border-subtle)] sm:pr-7">
              <div
                className="font-sans text-[50px] leading-none font-normal tracking-[-0.03em] text-[var(--text-primary)] tabular-nums sm:text-[56px]"
                data-testid="primary-score-value"
              >
                {display.primaryPercentText}
              </div>
              <div
                className="mt-2 text-[13px] text-[var(--text-muted)]"
                data-testid="primary-score-caption"
              >
                {display.primaryCaption}
              </div>
            </div>

            <div>
              <div className="text-[11px] font-medium tracking-[0.09em] text-[var(--text-muted)] uppercase">
                Classification
              </div>
              <div
                className="font-serif-editorial mt-1 text-[32px] leading-[1.12] tracking-[-0.01em] text-[var(--text-primary)] sm:text-[36px]"
                data-testid="classification-label"
              >
                {display.displayLabel}
              </div>
              <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                <span>Internal: {result.prediction.label}</span>
                {result.model.experiment_id === "SCRATCH_B00" ? (
                  <span data-testid="training-origin-badge">Training: From Scratch</span>
                ) : null}
                {result.model.seed !== null ? <span>Seed {result.model.seed}</span> : null}
                {result.model.checkpoint_epoch !== null ? (
                  <span>Epoch {result.model.checkpoint_epoch}</span>
                ) : null}
                <span data-testid="active-calibration-status">
                  {display.calibrated
                    ? `Calibrated (T=${display.temperature.toFixed(2)})`
                    : "Uncalibrated (Raw · T=1.00)"}
                </span>
              </div>
            </div>
          </div>

          {/* Monochrome Class-Score Distribution Bar (Predicted class highlighted brightly) */}
          <div className="py-1" data-testid="score-distribution-section">
            <div className="mb-1.5 flex items-center justify-between gap-2 text-[12px]">
              <span
                data-testid="distribution-real-label"
                className={
                  isRealPredicted
                    ? "font-medium text-[var(--text-primary)]"
                    : "text-[var(--text-muted)]"
                }
              >
                Real{" "}
                <span className="font-mono-tech">{display.realPercentText}</span>
              </span>
              <span
                data-testid="distribution-ai-label"
                className={
                  isFakePredicted
                    ? "font-medium text-[var(--text-primary)]"
                    : "text-[var(--text-muted)]"
                }
              >
                AI-generated{" "}
                <span className="font-mono-tech">{display.aiPercentText}</span>
              </span>
            </div>

            <div
              className="score-bar-track flex h-2.5 w-full overflow-hidden"
              role="img"
              aria-label={`Class score distribution: Real ${display.realPercentText}, AI-generated ${display.aiPercentText}`}
            >
              <div
                data-testid="distribution-real-segment"
                data-active={isRealPredicted ? "true" : "false"}
                className="h-full transition-all duration-300"
                style={{
                  width: `${display.realPercent}%`,
                  background: isRealPredicted ? "var(--bar-fill)" : "var(--border-highlight)",
                  opacity: isRealPredicted ? 1 : 0.45,
                }}
              />
              {display.realPercent > 0 && display.aiPercent > 0 ? (
                <div
                  aria-hidden="true"
                  className="h-full w-px shrink-0 bg-[var(--background-deep)]"
                />
              ) : null}
              <div
                data-testid="distribution-ai-segment"
                data-active={isFakePredicted ? "true" : "false"}
                className="h-full transition-all duration-300"
                style={{
                  width: `${display.aiPercent}%`,
                  background: isFakePredicted ? "var(--bar-fill)" : "var(--border-highlight)",
                  opacity: isFakePredicted ? 1 : 0.45,
                }}
              />
            </div>

            {/* Separate, Explicitly Labeled AI-Score Threshold Axis */}
            <div
              className="mt-2.5 rounded-[8px] border border-[var(--border-subtle)] bg-[var(--surface-inset)]/70 px-2.5 py-1.5"
              data-testid="ai-threshold-axis"
            >
              <div className="mb-1 flex items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
                <span>AI-score decision axis</span>
                <span className="font-mono-tech text-[var(--text-secondary)]">
                  AI threshold: {display.threshold.toFixed(2)}
                  {display.thresholdIsCustom ? " (custom)" : ""}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="shrink-0 font-mono-tech text-[10px] text-[var(--text-muted)]">
                  0% AI
                </span>
                <div
                  className="relative h-1.5 w-full rounded-full bg-[var(--bar-track)]"
                  role="meter"
                  aria-label="AI-generated score relative to AI decision threshold"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Number(display.aiPercent.toFixed(1))}
                >
                  <div
                    className="h-full rounded-full bg-[var(--text-secondary)] transition-all duration-300"
                    style={{ width: `${display.aiPercent}%`, opacity: 0.7 }}
                  />
                  <div
                    aria-hidden="true"
                    className="absolute top-1/2 h-3 w-[1.5px] -translate-y-1/2 bg-[var(--text-primary)]"
                    style={{ left: `${display.thresholdPercent}%` }}
                  />
                </div>
                <span className="shrink-0 font-mono-tech text-[10px] text-[var(--text-muted)]">
                  100% AI
                </span>
              </div>
            </div>
          </div>

          {/* 3-Column Metrics Strip */}
          <div className="mt-3 grid grid-cols-3 divide-x divide-[var(--border-subtle)] border-t border-[var(--border-subtle)] pt-3">
            <div className="pr-3">
              <div
                className="flex items-center gap-1.5 text-[12px] text-[var(--text-muted)]"
                data-testid="secondary-score-label"
              >
                <ImageIcon className="h-3.5 w-3.5 shrink-0" />
                <span>{display.secondaryLabel}</span>
              </div>
              <div
                className="font-mono-tech mt-1 whitespace-nowrap text-[15px] font-medium text-[var(--text-primary)] sm:text-[17px]"
                data-testid="secondary-score-value"
              >
                {display.secondaryPercentText}
              </div>
            </div>

            <div className="px-3 sm:px-4">
              <div className="flex items-center gap-1.5 text-[12px] text-[var(--text-muted)]">
                <Maximize2 className="h-3.5 w-3.5 shrink-0" />
                <span>Input size</span>
              </div>
              <div className="font-mono-tech mt-1 whitespace-nowrap text-[15px] font-medium text-[var(--text-primary)] sm:text-[17px]">
                {result.execution.input_size[0]} × {result.execution.input_size[1]}
              </div>
            </div>

            <div className="pl-3 sm:pl-4">
              <div className="flex items-center gap-1.5 text-[12px] text-[var(--text-muted)]">
                <Zap className="h-3.5 w-3.5 shrink-0" />
                <span>Inference time</span>
              </div>
              <div className="font-mono-tech mt-1 whitespace-nowrap text-[15px] font-medium text-[var(--text-primary)] sm:text-[17px]">
                {formatMs(result.execution.inference_time_ms)}
              </div>
            </div>
          </div>

          {/* Expandable Research Diagnostics */}
          <div className="mt-3 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)]/70 px-3 py-2">
            <button
              type="button"
              onClick={() => setDiagnosticsOpen((v) => !v)}
              aria-expanded={diagnosticsOpen}
              data-testid="diagnostics-toggle"
              className="flex w-full cursor-pointer items-center justify-between text-[12px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <span>Research diagnostics (exact API values)</span>
              <ChevronDown
                className={[
                  "h-3.5 w-3.5 transition-transform duration-150",
                  diagnosticsOpen ? "rotate-180" : "",
                ].join(" ")}
              />
            </button>
            {diagnosticsOpen ? (
              <div
                data-testid="diagnostics-panel"
                className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 border-t border-[var(--border-subtle)] pt-2 font-mono-tech text-[11.5px] text-[var(--text-muted)]"
              >
                <span>Model ID: {result.model.id}</span>
                <span>Mode: {display.inferenceMode} (T={display.temperature.toFixed(4)})</span>
                <span>
                  Raw logit:{" "}
                  {result.prediction.raw_logit !== null
                    ? result.prediction.raw_logit.toFixed(6)
                    : "—"}
                </span>
                <span>Exact AI / Real: {result.prediction.ai_score.toFixed(6)} / {result.prediction.real_score.toFixed(6)}</span>
                {result.prediction.raw_ai_score !== undefined &&
                result.prediction.raw_ai_score !== null &&
                display.calibrated ? (
                  <span>
                    Raw AI / Real: {result.prediction.raw_ai_score.toFixed(6)} /{" "}
                    {(result.prediction.raw_real_score ?? 1 - result.prediction.raw_ai_score).toFixed(6)}
                  </span>
                ) : null}
                <span>
                  SHA-256: {result.model.checkpoint_sha256 ? result.model.checkpoint_sha256.slice(0, 12) : "—"}
                </span>
              </div>
            ) : null}
          </div>

          {/* Scientific Disclaimer Box */}
          <div className="mt-3 flex items-start gap-2.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] px-3.5 py-2.5 text-[12px] leading-relaxed text-[var(--text-muted)]">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
            <span>
              {result.disclaimer}
              {display.isExtremeScore
                ? " Scores above 99.9% are displayed as >99.9% to avoid implying absolute certainty; exact unrounded outputs remain in Research diagnostics."
                : ""}
            </span>
          </div>
        </div>
      ) : !selectedImage ? (
        <div
          data-testid="no-image-state"
          className="flex min-h-[205px] flex-col items-center justify-center rounded-[12px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-6 text-center"
        >
          <p className="font-serif-editorial text-[24px] text-[var(--text-primary)]">
            No image selected
          </p>
          <p className="mt-1.5 max-w-[380px] text-[13px] leading-relaxed text-[var(--text-muted)]">
            Upload an image or choose a sample on the left to inspect original metadata and run
            detection inference.
          </p>
        </div>
      ) : !isRunnable ? (
        <div
          data-testid="model-unavailable-state"
          className="flex min-h-[205px] flex-col items-center justify-center rounded-[12px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-6 text-center"
        >
          <p className="font-serif-editorial text-[24px] text-[var(--text-primary)]">
            Model checkpoint unavailable
          </p>
          <p className="mt-1.5 w-full max-w-[440px] break-words text-[13px] leading-relaxed text-[var(--text-secondary)]">
            {selectedModel?.availability_reason ||
              "No verified local checkpoint is registered for this architecture. Register weights in webs/model_artifacts/manifest.json or start the backend with CIFAKER_DEMO_MODE=true for fixture preview."}
          </p>
        </div>
      ) : (
        <div
          data-testid="image-ready-state"
          className="flex min-h-[205px] min-w-0 flex-col items-center justify-center overflow-hidden rounded-[12px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-6 text-center"
        >
          <p className="font-serif-editorial text-[24px] text-[var(--text-primary)]">
            Ready for analysis
          </p>
          <p className="mt-1.5 w-full max-w-[400px] text-[13px] leading-relaxed text-[var(--text-secondary)]">
            <span
              className="font-mono-tech inline-block max-w-[min(100%,280px)] truncate align-bottom text-[var(--text-primary)]"
              title={selectedImage.filename}
            >
              {selectedImage.filename}
            </span>{" "}
            is loaded ({selectedImage.width} × {selectedImage.height}, {selectedImage.formatLabel}).
            Click <strong className="font-medium text-[var(--text-primary)]">Analyze image</strong>{" "}
            to run {selectedModel?.display_name ?? "the selected model"}.
          </p>
        </div>
      )}
    </section>
  );
};
