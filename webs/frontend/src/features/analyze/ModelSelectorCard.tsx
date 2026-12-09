import React, { useMemo, useState } from "react";
import {
  BarChart2,
  Box,
  ChevronDown,
  FlaskConical,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  Smartphone,
  Target,
} from "lucide-react";
import { useAnalysisStore } from "@/stores/analysis-store";
import { MonochromeSelect } from "@/components/ui/MonochromeSelect";
import type { ModelListResponse, ModelSummary } from "@/types/api";

const ARCHITECTURE_ORDER = [
  "resnet50",
  "mobilenetv3_large",
  "densenet121",
  "convnext_tiny",
] as const;

const ARCH_ICONS: Record<string, React.FC<{ className?: string }>> = {
  resnet50: BarChart2,
  mobilenetv3_large: Smartphone,
  densenet121: Share2,
  convnext_tiny: Layers,
};

interface ModelSelectorCardProps {
  modelsData: ModelListResponse | undefined;
  modelsLoading: boolean;
  modelsError: string | null;
  isRunning: boolean;
  onAnalyze: () => void;
}

export const ModelSelectorCard: React.FC<ModelSelectorCardProps> = ({
  modelsData,
  modelsLoading,
  modelsError,
  isRunning,
  onAnalyze,
}) => {
  const selectedImage = useAnalysisStore((s) => s.selectedImage);
  const selectedModelId = useAnalysisStore((s) => s.selectedModelId);
  const threshold = useAnalysisStore((s) => s.threshold);
  const thresholdIsCustom = useAnalysisStore((s) => s.thresholdIsCustom);
  const setSelectedModelId = useAnalysisStore((s) => s.setSelectedModelId);
  const setThreshold = useAnalysisStore((s) => s.setThreshold);
  const resetThreshold = useAnalysisStore((s) => s.resetThreshold);

  const [advancedOpen, setAdvancedOpen] = useState(false);

  const models = useMemo(() => modelsData?.models ?? [], [modelsData]);
  const demoMode = Boolean(modelsData?.demo_mode);

  const selectedModel: ModelSummary | undefined = useMemo(
    () => models.find((m) => m.model_id === selectedModelId) ?? models[0],
    [models, selectedModelId],
  );

  // Group models by the 4 canonical architectures while preserving order
  const architectureGroups = useMemo(() => {
    return ARCHITECTURE_ORDER.map((arch) => {
      const variants = models.filter((m) => m.architecture === arch);
      const preferred =
        variants.find((v) => v.model_id === selectedModelId) ||
        variants.find((v) => v.availability === "available") ||
        variants.find((v) => v.default_for_architecture) ||
        variants[0];
      return { arch, variants, representative: preferred };
    }).filter((g) => g.representative !== undefined);
  }, [models, selectedModelId]);

  const activeVariants = useMemo(() => {
    if (!selectedModel) return [];
    return models.filter((m) => m.architecture === selectedModel.architecture);
  }, [models, selectedModel]);

  const isSelectedRunnable = Boolean(
    selectedModel &&
      (selectedModel.availability === "available" || (demoMode && selectedModel.demo_runnable)),
  );

  const canAnalyze = Boolean(selectedImage && selectedModel && isSelectedRunnable && !isRunning);

  const availabilityBadge = (m: ModelSummary): string | null => {
    if (m.availability === "available") return null;
    if (demoMode && m.demo_runnable) return "Demo";
    if (m.availability === "invalid_artifact") return "Invalid";
    return "Not installed";
  };

  return (
    <section aria-label="Detection model configuration" className="surface-panel p-5 sm:p-6">
      {/* Header */}
      <div className="mb-4 flex items-start gap-2.5">
        <Layers className="mt-0.5 h-[18px] w-[18px] shrink-0 text-[var(--text-secondary)]" />
        <div>
          <h2 className="font-sans text-[17px] font-medium leading-snug tracking-[-0.01em] text-[var(--text-primary)]">
            Detection model
          </h2>
          <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
            Choose a model architecture for image analysis.
          </p>
        </div>
      </div>

      {/* 2 x 2 Architecture Selector Grid */}
      {modelsLoading ? (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2" aria-busy="true">
          {[0, 1, 2, 3].map((k) => (
            <div
              key={k}
              className="surface-card h-[72px] animate-pulse opacity-60"
            />
          ))}
        </div>
      ) : modelsError ? (
        <div
          role="alert"
          className="surface-chip p-3.5 text-[13px] text-[var(--text-secondary)]"
        >
          Unable to load model registry: {modelsError}
        </div>
      ) : (
        <div
          role="radiogroup"
          aria-label="Detection model architecture"
          className="grid grid-cols-1 gap-3 sm:grid-cols-2"
        >
          {architectureGroups.map(({ arch, representative }) => {
            if (!representative) return null;
            const Icon = ARCH_ICONS[arch] || Layers;
            const isSelected = selectedModel?.architecture === arch;
            const badge = availabilityBadge(representative);

            return (
              <button
                key={arch}
                type="button"
                role="radio"
                aria-checked={isSelected}
                data-testid={`model-card-${arch}`}
                onClick={() =>
                  setSelectedModelId(representative.model_id, representative.decision_threshold)
                }
                className={[
                  "group relative flex cursor-pointer items-center justify-between gap-3 px-4 py-3.5 text-left transition-all duration-150",
                  isSelected ? "surface-card-selected" : "surface-card",
                ].join(" ")}
              >
                <div className="flex min-w-0 items-center gap-3">
                  <Icon
                    className={[
                      "h-5 w-5 shrink-0 transition-colors",
                      isSelected ? "text-[var(--text-primary)]" : "text-[var(--text-secondary)]",
                    ].join(" ")}
                  />
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-[14.5px] font-medium text-[var(--text-primary)]">
                        {representative.display_name}
                      </span>
                      {badge ? (
                        <span className="shrink-0 rounded border border-[var(--border)] bg-[var(--surface-inset)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-muted)]">
                          {badge}
                        </span>
                      ) : null}
                    </div>
                    <p className="mt-0.5 truncate text-[12px] text-[var(--text-muted)]">
                      {representative.short_description}
                    </p>
                  </div>
                </div>

                {/* Accessible Radio Indicator */}
                <span
                  aria-hidden="true"
                  className={[
                    "flex h-4 w-4 shrink-0 items-center justify-center rounded-full border transition-colors",
                    isSelected
                      ? "border-[var(--text-primary)]"
                      : "border-[var(--border-highlight)] group-hover:border-[var(--text-secondary)]",
                  ].join(" ")}
                >
                  {isSelected ? (
                    <span className="h-2 w-2 rounded-full bg-[var(--text-primary)]" />
                  ) : null}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Compact Advanced Settings Row + Metadata Summary Chips */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2.5">
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          aria-expanded={advancedOpen}
          aria-controls="advanced-settings-drawer"
          data-testid="advanced-settings-toggle"
          className="inline-flex cursor-pointer items-center gap-2 text-[13px] font-medium text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]"
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
          <span>Advanced settings</span>
          <ChevronDown
            className={[
              "h-3.5 w-3.5 transition-transform duration-150",
              advancedOpen ? "rotate-180" : "",
            ].join(" ")}
          />
        </button>

        <div className="flex flex-wrap items-center gap-2">
          <span className="surface-chip inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px] text-[var(--text-secondary)]">
            <FlaskConical className="h-3 w-3 text-[var(--text-muted)]" />
            <span>Experiment</span>
            <strong className="font-mono-tech font-medium text-[var(--text-primary)]">
              {selectedModel?.experiment_id ?? "B00"}
            </strong>
          </span>

          <span className="surface-chip inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px] text-[var(--text-secondary)]">
            <Box className="h-3 w-3 text-[var(--text-muted)]" />
            <span>Seed</span>
            <strong className="font-mono-tech font-medium text-[var(--text-primary)]">
              {selectedModel?.seed ?? "—"}
            </strong>
          </span>

          <span className="surface-chip inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px] text-[var(--text-secondary)]">
            <Target className="h-3 w-3 text-[var(--text-muted)]" />
            <span>Threshold</span>
            <strong className="font-mono-tech font-medium text-[var(--text-primary)]">
              {threshold.toFixed(2)}
            </strong>
            {thresholdIsCustom ? (
              <span className="text-[10.5px] text-[var(--text-muted)]">(Custom)</span>
            ) : null}
          </span>
        </div>
      </div>

      {/* Progressive Disclosure Drawer (Collapsed by default) */}
      {advancedOpen && selectedModel ? (
        <div
          id="advanced-settings-drawer"
          className="animate-fade-in mt-3.5 space-y-3.5 rounded-[12px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-4 text-[13px]"
        >
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
            {/* Registered Checkpoint / Seed Variant */}
            <div>
              <span
                id="checkpoint-variant-label"
                className="mb-1.5 block text-[12px] font-medium text-[var(--text-secondary)]"
              >
                Registered experiment &amp; seed
              </span>
              <MonochromeSelect
                id="checkpoint-variant-select"
                labelId="checkpoint-variant-label"
                testId="checkpoint-variant-select"
                value={selectedModel.model_id}
                onChange={(nextId) => {
                  const next = activeVariants.find((v) => v.model_id === nextId);
                  if (next) setSelectedModelId(next.model_id, next.decision_threshold);
                }}
                options={activeVariants.map((variant) => {
                  const isReady = variant.availability === "available";
                  const isDemo = !isReady && demoMode && variant.demo_runnable;
                  return {
                    value: variant.model_id,
                    label: `${variant.experiment_id} · Seed ${variant.seed ?? "—"}`,
                    meta:
                      variant.checkpoint_epoch !== null
                        ? `Epoch ${variant.checkpoint_epoch}`
                        : "No local checkpoint",
                    badge: isReady ? "Ready" : isDemo ? "Demo" : "Not installed",
                    available: isReady || isDemo,
                  };
                })}
              />
            </div>

            {/* Decision Threshold Control */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label
                  htmlFor="decision-threshold-slider"
                  className="text-[12px] font-medium text-[var(--text-secondary)]"
                >
                  Decision threshold
                </label>
                {thresholdIsCustom ? (
                  <button
                    type="button"
                    onClick={() => resetThreshold(selectedModel.decision_threshold)}
                    className="inline-flex cursor-pointer items-center gap-1 text-[11.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Reset ({selectedModel.decision_threshold.toFixed(2)})
                  </button>
                ) : (
                  <span className="text-[11.5px] text-[var(--text-muted)]">
                    Documented B00 operating point
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3">
                <input
                  id="decision-threshold-slider"
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={threshold}
                  onChange={(e) =>
                    setThreshold(parseFloat(e.target.value), selectedModel.decision_threshold)
                  }
                  className="h-1.5 flex-1 cursor-pointer accent-[var(--text-primary)]"
                />
                <span className="font-mono-tech w-12 text-right text-[13px] text-[var(--text-primary)]">
                  {threshold.toFixed(2)}
                </span>
              </div>
              {thresholdIsCustom ? (
                <p className="mt-1 text-[11.5px] text-[var(--text-secondary)]">
                  User-defined operating point (differs from documented{" "}
                  {selectedModel.decision_threshold.toFixed(2)} threshold).
                </p>
              ) : null}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3 text-[12px] text-[var(--text-muted)]">
            <span>
              Calibration:{" "}
              <strong className="font-medium text-[var(--text-secondary)]">
                {selectedModel.calibrated ? "Calibrated" : "Uncalibrated raw sigmoid"}
              </strong>
            </span>
            <span className="font-mono-tech">
              Input: {selectedModel.input_size[0]}×{selectedModel.input_size[1]} ·{" "}
              {selectedModel.preprocessing.interpolation}
              {selectedModel.preprocessing.verified ? " (verified)" : " (unverified)"}
            </span>
          </div>
        </div>
      ) : null}

      {/* Primary Analyze CTA */}
      <div className="mt-4">
        <button
          type="button"
          disabled={!canAnalyze}
          onClick={onAnalyze}
          data-testid="analyze-image-button"
          className="btn-primary-luminous flex h-[48px] w-full cursor-pointer items-center justify-center gap-2.5 text-[15px] font-semibold tracking-[-0.01em]"
        >
          {isRunning ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Analyzing image…</span>
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>Analyze image</span>
            </>
          )}
        </button>

        {selectedModel && !isSelectedRunnable ? (
          <p
            role="status"
            className="mt-2.5 text-center text-[12px] text-[var(--text-muted)]"
          >
            {selectedModel.availability_reason ||
              `${selectedModel.display_name} checkpoint is not installed locally.`}
          </p>
        ) : null}
      </div>
    </section>
  );
};
