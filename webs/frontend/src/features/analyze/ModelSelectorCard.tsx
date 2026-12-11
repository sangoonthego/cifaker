import React, { useMemo, useState } from "react";
import {
  BarChart2,
  Box,
  ChevronDown,
  FlaskConical,
  Gauge,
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

const SECONDARY_ARCHITECTURES = [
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
  const inferenceMode = useAnalysisStore((s) => s.inferenceMode);
  const threshold = useAnalysisStore((s) => s.threshold);
  const thresholdIsCustom = useAnalysisStore((s) => s.thresholdIsCustom);
  const setSelectedModelId = useAnalysisStore((s) => s.setSelectedModelId);
  const setInferenceMode = useAnalysisStore((s) => s.setInferenceMode);
  const setThreshold = useAnalysisStore((s) => s.setThreshold);
  const resetThreshold = useAnalysisStore((s) => s.resetThreshold);

  const [advancedOpen, setAdvancedOpen] = useState(false);

  const models = useMemo(() => modelsData?.models ?? [], [modelsData]);
  const demoMode = Boolean(modelsData?.demo_mode);
  const defaultModelId = modelsData?.default_model_id ?? "resnet50-scratch-b00-seed42";

  const selectedModel: ModelSummary | undefined = useMemo(
    () =>
      models.find((m) => m.model_id === selectedModelId) ??
      models.find((m) => m.model_id === defaultModelId) ??
      models[0],
    [models, selectedModelId, defaultModelId],
  );

  // All registered ResNet50 configurations (6 trained Seed 42 arms)
  const resnetConfigs = useMemo(
    () => models.filter((m) => m.architecture === "resnet50"),
    [models],
  );

  // Secondary uninstalled architectures preserved transparently
  const otherArchitectureCards = useMemo(() => {
    return SECONDARY_ARCHITECTURES.map((arch) => {
      const variants = models.filter((m) => m.architecture === arch);
      const rep =
        variants.find((v) => v.model_id === selectedModelId) ||
        variants.find((v) => v.default_for_architecture) ||
        variants[0];
      return { arch, representative: rep };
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

  const canUseCalibrated = Boolean(
    selectedModel?.calibration_available &&
      selectedModel.frozen_temperature !== null &&
      selectedModel.frozen_temperature !== undefined &&
      selectedModel.frozen_temperature > 0,
  );

  const canAnalyze = Boolean(selectedImage && selectedModel && isSelectedRunnable && !isRunning);

  const availabilityBadge = (m: ModelSummary): string | null => {
    if (m.availability === "available") return null;
    if (demoMode && m.demo_runnable) return "Demo";
    if (m.availability === "invalid_artifact") return "Invalid";
    return "Not installed";
  };

  const isB11LsFtCalibratedWarning =
    selectedModel?.experiment_id === "B11-LS-FT" && inferenceMode === "calibrated";

  return (
    <section aria-label="Detection model configuration" className="surface-panel min-w-0 p-5 sm:p-6">
      {/* Header */}
      <div className="mb-3.5 flex items-start justify-between gap-2.5">
        <div className="flex items-start gap-2.5">
          <Layers className="mt-0.5 h-[18px] w-[18px] shrink-0 text-[var(--text-secondary)]" />
          <div>
            <h2 className="font-sans text-[17px] font-medium leading-snug tracking-[-0.01em] text-[var(--text-primary)]">
              Detection model
            </h2>
            <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
              Select a ResNet50 research configuration (Seed 42) or inspect planned architectures.
            </p>
          </div>
        </div>
        {modelsData ? (
          <span className="surface-chip shrink-0 px-2.5 py-1 font-mono-tech text-[11px] text-[var(--text-secondary)]">
            {modelsData.available_count} ready
          </span>
        ) : null}
      </div>

      {/* Six-Configuration ResNet50 Grid */}
      {modelsLoading ? (
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2" aria-busy="true">
          {[0, 1, 2, 3, 4, 5].map((k) => (
            <div key={k} className="surface-card h-[66px] animate-pulse opacity-60" />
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
        <div className="space-y-3">
          <div
            role="radiogroup"
            aria-label="ResNet50 research configurations"
            className="grid grid-cols-1 gap-2.5 sm:grid-cols-2"
          >
            {resnetConfigs.map((cfg, idx) => {
              const isSelected = selectedModel?.model_id === cfg.model_id;
              const badge = availabilityBadge(cfg);
              const isDefaultModel = cfg.model_id === defaultModelId || Boolean(cfg.is_default);

              return (
                <button
                  key={cfg.model_id}
                  type="button"
                  role="radio"
                  aria-checked={isSelected}
                  data-testid={
                    idx === 0 ? "model-card-resnet50" : `model-option-${cfg.model_id}`
                  }
                  data-model-id={cfg.model_id}
                  onClick={() => setSelectedModelId(cfg.model_id, cfg.decision_threshold)}
                  className={[
                    "group relative flex cursor-pointer items-center justify-between gap-2.5 px-3.5 py-2.5 text-left transition-all duration-150",
                    isSelected ? "surface-card-selected" : "surface-card",
                  ].join(" ")}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono-tech truncate text-[13.5px] font-medium text-[var(--text-primary)]">
                        {cfg.experiment_id}
                      </span>
                      {isDefaultModel ? (
                        <span className="shrink-0 rounded border border-[var(--border-active)] bg-[var(--surface-elevated)] px-1.5 py-0.5 text-[9.5px] font-medium tracking-wide text-[var(--text-primary)] uppercase">
                          Default
                        </span>
                      ) : null}
                      {badge ? (
                        <span className="shrink-0 rounded border border-[var(--border)] bg-[var(--surface-inset)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-muted)]">
                          {badge}
                        </span>
                      ) : null}
                    </div>
                    <p className="mt-0.5 truncate text-[11.5px] text-[var(--text-muted)]">
                      {cfg.short_description}
                    </p>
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

          {/* Planned / Uninstalled Other Architectures Strip */}
          {otherArchitectureCards.length > 0 ? (
            <div className="grid grid-cols-3 gap-2">
              {otherArchitectureCards.map(({ arch, representative }) => {
                if (!representative) return null;
                const Icon = ARCH_ICONS[arch] || Layers;
                const isSelected = selectedModel?.model_id === representative.model_id;
                const badge = availabilityBadge(representative);

                return (
                  <button
                    key={arch}
                    type="button"
                    aria-pressed={isSelected}
                    data-testid={`model-card-${arch}`}
                    onClick={() =>
                      setSelectedModelId(representative.model_id, representative.decision_threshold)
                    }
                    className={[
                      "flex min-w-0 cursor-pointer items-center justify-between gap-1.5 rounded-[10px] border px-2.5 py-2 text-left transition-colors",
                      isSelected
                        ? "border-[var(--border-active)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                        : "border-[var(--border-subtle)] bg-[var(--surface-inset)]/70 text-[var(--text-muted)] hover:border-[var(--border-highlight)]",
                    ].join(" ")}
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <Icon className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate text-[11.5px] font-medium">
                        {representative.display_name}
                      </span>
                    </div>
                    {badge ? (
                      <span className="hidden shrink-0 font-mono-tech text-[9.5px] opacity-75 xl:inline">
                        {badge}
                      </span>
                    ) : null}
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
      )}

      {/* Explicit Inference Mode Control (Raw default vs Frozen Dev-Fitted Calibrated) */}
      <div className="mt-3.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[12px] text-[var(--text-secondary)]">
            <Gauge className="h-3.5 w-3.5 text-[var(--text-muted)]" />
            <span className="font-medium">Inference mode</span>
          </div>

          <div
            role="radiogroup"
            aria-label="Inference probability mode"
            className="inline-flex rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-0.5"
          >
            <button
              type="button"
              role="radio"
              aria-checked={inferenceMode === "raw"}
              data-testid="inference-mode-raw"
              onClick={() => setInferenceMode("raw")}
              className={[
                "cursor-pointer rounded-[6px] px-2.5 py-1 font-mono-tech text-[11.5px] transition-colors",
                inferenceMode === "raw"
                  ? "bg-[var(--surface-elevated)] font-medium text-[var(--text-primary)]"
                  : "text-[var(--text-muted)] hover:text-[var(--text-secondary)]",
              ].join(" ")}
            >
              Raw (T=1.0)
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={inferenceMode === "calibrated"}
              disabled={!canUseCalibrated}
              data-testid="inference-mode-calibrated"
              title={
                canUseCalibrated
                  ? `Apply frozen Dev-fitted temperature T=${selectedModel?.frozen_temperature?.toFixed(4)}`
                  : "Frozen temperature calibration is unavailable for this model"
              }
              onClick={() => setInferenceMode("calibrated")}
              className={[
                "rounded-[6px] px-2.5 py-1 font-mono-tech text-[11.5px] transition-colors",
                !canUseCalibrated
                  ? "cursor-not-allowed text-[var(--text-muted)] opacity-45"
                  : inferenceMode === "calibrated"
                    ? "cursor-pointer bg-[var(--surface-elevated)] font-medium text-[var(--text-primary)]"
                    : "cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-secondary)]",
              ].join(" ")}
            >
              {canUseCalibrated && selectedModel?.frozen_temperature
                ? `Calibrated (T=${selectedModel.frozen_temperature.toFixed(2)})`
                : "Calibrated (N/A)"}
            </button>
          </div>
        </div>

        {isB11LsFtCalibratedWarning ? (
          <p
            data-testid="ls-calibrated-caution"
            className="mt-2 border-t border-[var(--border-subtle)] pt-1.5 text-[11.5px] leading-relaxed text-[var(--text-muted)]"
          >
            Research note: B11-LS-FT frozen Dev temperature (T=
            {selectedModel?.frozen_temperature?.toFixed(4)}) sharpens logits and restores
            saturation under domain shift (Unseen 0.11% raw → 59.63% calibrated; External 0% →
            43.33%). Raw mode is the default demonstration setting.
          </p>
        ) : null}
      </div>

      {/* Compact Advanced Settings Row + Metadata Summary Chips */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2.5">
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
              {selectedModel?.experiment_id ?? "—"}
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
          className="animate-fade-in mt-3 space-y-3.5 rounded-[12px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-4 text-[13px]"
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
                        ? `Epoch ${variant.checkpoint_epoch}${
                            variant.frozen_temperature
                              ? ` · T=${variant.frozen_temperature.toFixed(2)}`
                              : ""
                          }`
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
                    Documented {selectedModel.experiment_id} operating point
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
                  Applied in {inferenceMode === "calibrated" ? "calibrated" : "raw"} probability
                  space.
                </p>
              ) : null}
            </div>
          </div>

          {selectedModel.training_strategy ? (
            <div className="border-t border-[var(--border-subtle)] pt-2.5 text-[12px] text-[var(--text-secondary)]">
              <span className="text-[var(--text-muted)]">Strategy: </span>
              {selectedModel.training_strategy}
            </div>
          ) : null}

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2.5 text-[12px] text-[var(--text-muted)]">
            <span>
              Frozen T:{" "}
              <strong className="font-mono-tech font-medium text-[var(--text-secondary)]">
                {selectedModel.frozen_temperature
                  ? selectedModel.frozen_temperature.toFixed(4)
                  : "Unavailable"}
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
