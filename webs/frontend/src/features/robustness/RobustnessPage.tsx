import React, { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  Info,
  Loader2,
  Play,
  Sliders,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useModelsQuery, useRobustnessMutation } from "@/hooks/use-api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { ApiClientError } from "@/services/api-client";
import { MonochromeSelect } from "@/components/ui/MonochromeSelect";
import { formatBytes, formatMs, formatPercent, formatSignedDeltaPp } from "@/utils/format";

const JPEG_OPTIONS = [
  { label: "Original", value: null as number | null },
  { label: "Q95", value: 95 },
  { label: "Q75", value: 75 },
  { label: "Q50", value: 50 },
];

const SCALE_OPTIONS = [
  { label: "1.00×", value: 1.0 },
  { label: "0.75×", value: 0.75 },
  { label: "0.50×", value: 0.5 },
  { label: "0.25×", value: 0.25 },
];

export const RobustnessPage: React.FC = () => {
  const selectedImage = useAnalysisStore((s) => s.selectedImage);
  const selectedModelId = useAnalysisStore((s) => s.selectedModelId);
  const setSelectedModelId = useAnalysisStore((s) => s.setSelectedModelId);
  const threshold = useAnalysisStore((s) => s.threshold);
  const lastRobustness = useAnalysisStore((s) => s.lastRobustness);
  const setLastRobustness = useAnalysisStore((s) => s.setLastRobustness);

  const { data: modelsData } = useModelsQuery();
  const robustnessMutation = useRobustnessMutation();

  const [jpegQuality, setJpegQuality] = useState<number | null>(75);
  const [resolutionScale, setResolutionScale] = useState<number>(1.0);
  const [activeConditionIdx, setActiveConditionIdx] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const selectedModel = useMemo(
    () =>
      modelsData?.models.find((m) => m.model_id === selectedModelId) ?? modelsData?.models[0],
    [modelsData, selectedModelId],
  );

  const isRunnable = Boolean(
    selectedModel &&
      (selectedModel.availability === "available" ||
        (Boolean(modelsData?.demo_mode) && selectedModel.demo_runnable)),
  );

  const isCombinedExperimental = jpegQuality !== null && resolutionScale < 1.0;

  const currentResult =
    selectedImage && lastRobustness?.imageSelectionKey === selectedImage.selectionKey
      ? lastRobustness.result
      : null;

  async function executeRobustness(mode: "single" | "m2_suite") {
    if (!selectedImage || !selectedModel || !isRunnable || robustnessMutation.isPending) return;
    setErrorMessage(null);
    const imgKey = selectedImage.selectionKey;
    const mid = selectedModel.model_id;
    const activeThresh = threshold;

    try {
      const resp =
        mode === "m2_suite"
          ? await robustnessMutation.mutateAsync({
              file: selectedImage.file,
              modelId: mid,
              presets: ["jpeg_q95", "jpeg_q75", "jpeg_q50", "res_075", "res_050", "res_025"],
              threshold: activeThresh,
              includePreviews: true,
            })
          : await robustnessMutation.mutateAsync({
              file: selectedImage.file,
              modelId: mid,
              jpegQuality,
              resolutionScale: resolutionScale < 1.0 ? resolutionScale : null,
              threshold: activeThresh,
              includePreviews: true,
            });
      setActiveConditionIdx(0);
      setLastRobustness({
        result: resp,
        imageSelectionKey: imgKey,
        modelId: mid,
        threshold: activeThresh,
      });
    } catch (err) {
      setErrorMessage(
        err instanceof ApiClientError
          ? err.message
          : err instanceof Error
            ? err.message
            : "Robustness evaluation failed.",
      );
    }
  }

  const activeCondition = currentResult?.conditions[activeConditionIdx] ?? currentResult?.conditions[0];

  const chartData = useMemo(() => {
    if (!currentResult) return [];
    return [
      {
        name: "Original",
        score: Number((currentResult.baseline.ai_score * 100).toFixed(2)),
      },
      ...currentResult.conditions.map((c) => ({
        name: c.label.replace("Resolution ", "Res ").replace("Experimental: ", "Exp "),
        score: Number((c.transformed_score * 100).toFixed(2)),
      })),
    ];
  }, [currentResult]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-serif-editorial text-[42px] leading-[1.08] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[48px]">
            Explore robustness.
          </h1>
          <p className="mt-2 text-[15px] text-[var(--text-secondary)]">
            Measure single-image prediction sensitivity under verified M2 JPEG re-encoding and
            native resolution scaling.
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
        <section className="surface-panel flex flex-col items-center justify-center p-10 text-center">
          <p className="font-serif-editorial text-[28px] text-[var(--text-primary)]">
            No active image in session
          </p>
          <p className="mt-2 max-w-[460px] text-[14px] text-[var(--text-secondary)]">
            Upload or pick a sample image on the Analyze workspace first. Each robustness
            perturbation runs on an isolated copy while keeping your original image untouched.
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
        <div className="grid grid-cols-1 items-start gap-7 lg:grid-cols-[380px_1fr]">
          {/* Left: Perturbation Controls */}
          <section className="surface-panel min-w-0 space-y-5 p-5 sm:p-6">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-[var(--text-secondary)]" />
              <h2 className="font-sans text-[16px] font-medium text-[var(--text-primary)]">
                Controlled perturbation
              </h2>
            </div>

            <div>
              <span
                id="robustness-model-label"
                className="mb-1.5 block text-[12px] font-medium text-[var(--text-secondary)]"
              >
                Model
              </span>
              <MonochromeSelect
                id="robustness-model-select"
                labelId="robustness-model-label"
                testId="robustness-model-select"
                value={selectedModel?.model_id ?? ""}
                onChange={(nextId) => {
                  const found = modelsData?.models.find((m) => m.model_id === nextId);
                  if (found) setSelectedModelId(found.model_id, found.decision_threshold);
                }}
                options={(modelsData?.models ?? []).map((m) => {
                  const isReady = m.availability === "available";
                  const isDemo = !isReady && Boolean(modelsData?.demo_mode) && m.demo_runnable;
                  return {
                    value: m.model_id,
                    label: m.display_name,
                    meta: `${m.experiment_id} · Seed ${m.seed ?? "—"}${
                      m.checkpoint_epoch !== null ? ` · Ep ${m.checkpoint_epoch}` : ""
                    }`,
                    badge: isReady ? "Ready" : isDemo ? "Demo" : "Not installed",
                    available: isReady || isDemo,
                  };
                })}
              />
            </div>

            {/* JPEG Quality Selector */}
            <div>
              <div className="mb-2 flex items-center justify-between text-[12.5px]">
                <span className="font-medium text-[var(--text-secondary)]">JPEG quality</span>
                <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                  Pillow · subsampling=0
                </span>
              </div>
              <div className="grid grid-cols-4 gap-2">
                {JPEG_OPTIONS.map((opt) => {
                  const active = jpegQuality === opt.value;
                  return (
                    <button
                      key={opt.label}
                      type="button"
                      onClick={() => setJpegQuality(opt.value)}
                      className={[
                        "cursor-pointer rounded-[8px] border py-2 font-mono-tech text-[12.5px] transition-colors",
                        active
                          ? "border-[var(--border-active)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                          : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--text-secondary)] hover:border-[var(--border-highlight)]",
                      ].join(" ")}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Native Resolution Scale Selector */}
            <div>
              <div className="mb-2 flex items-center justify-between text-[12.5px]">
                <span className="font-medium text-[var(--text-secondary)]">
                  Native resolution scale
                </span>
                <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                  BILINEAR · round()
                </span>
              </div>
              <div className="grid grid-cols-4 gap-2">
                {SCALE_OPTIONS.map((opt) => {
                  const active = resolutionScale === opt.value;
                  return (
                    <button
                      key={opt.label}
                      type="button"
                      onClick={() => setResolutionScale(opt.value)}
                      className={[
                        "cursor-pointer rounded-[8px] border py-2 font-mono-tech text-[12.5px] transition-colors",
                        active
                          ? "border-[var(--border-active)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                          : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--text-secondary)] hover:border-[var(--border-highlight)]",
                      ].join(" ")}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {isCombinedExperimental ? (
              <div className="rounded-[10px] border border-[var(--border-highlight)] bg-[var(--surface-inset)] p-3 text-[12px] text-[var(--text-secondary)]">
                <strong className="font-medium text-[var(--text-primary)]">
                  Experimental combined condition:
                </strong>{" "}
                Applies Resolution → JPEG sequentially. Combined perturbations were not validated as
                an M2 evaluation condition.
              </div>
            ) : null}

            <div className="space-y-2.5 pt-1">
              <button
                type="button"
                disabled={
                  !isRunnable ||
                  (jpegQuality === null && resolutionScale === 1.0) ||
                  robustnessMutation.isPending
                }
                onClick={() => void executeRobustness("single")}
                data-testid="run-single-robustness-button"
                className="btn-primary-luminous flex h-[44px] w-full cursor-pointer items-center justify-center gap-2 text-[14px] font-semibold"
              >
                {robustnessMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Evaluating…</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5 fill-current" />
                    <span>Run selected perturbation</span>
                  </>
                )}
              </button>

              <button
                type="button"
                disabled={!isRunnable || robustnessMutation.isPending}
                onClick={() => void executeRobustness("m2_suite")}
                data-testid="run-m2-suite-button"
                className="btn-secondary-charcoal flex min-h-[42px] w-full cursor-pointer items-center justify-center gap-2 px-3 py-2 text-center text-[13px] leading-snug font-medium"
              >
                Run full M2 suite (Q95/Q75/Q50 + 0.75×/0.50×/0.25×)
              </button>

              {!isRunnable ? (
                <p className="text-center text-[12px] text-[var(--text-muted)]">
                  {selectedModel?.availability_reason ||
                    "Selected model checkpoint is not installed locally."}
                </p>
              ) : null}
            </div>
          </section>

          {/* Right: Previews, Score Delta, and Condition Comparison */}
          <div className="min-w-0 space-y-5">
            {errorMessage ? (
              <div
                role="alert"
                className="surface-panel flex items-start gap-2.5 p-5 text-[13.5px] text-[var(--text-body)]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span className="min-w-0 break-words">{errorMessage}</span>
              </div>
            ) : null}

            {currentResult && activeCondition ? (
              <>
                {/* Condition selector tabs if multiple conditions were evaluated */}
                {currentResult.conditions.length > 1 ? (
                  <div className="flex flex-wrap gap-2">
                    {currentResult.conditions.map((cond, idx) => (
                      <button
                        key={cond.condition_id}
                        type="button"
                        onClick={() => setActiveConditionIdx(idx)}
                        className={[
                          "cursor-pointer rounded-full border px-3.5 py-1.5 text-[12.5px] font-medium transition-colors",
                          idx === activeConditionIdx
                            ? "border-[var(--border-active)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                            : "border-[var(--border-subtle)] bg-[var(--surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]",
                        ].join(" ")}
                      >
                        {cond.label} ({formatSignedDeltaPp(cond.score_delta, 1)})
                      </button>
                    ))}
                  </div>
                ) : null}

                {/* Original vs Transformed Side-by-Side Comparison */}
                <section className="surface-panel p-5 sm:p-6">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                        {activeCondition.label}
                      </h2>
                      <p className="font-mono-tech text-[12px] text-[var(--text-muted)]">
                        Condition {activeCondition.condition_id} ·{" "}
                        {activeCondition.is_experimental ? "Experimental" : "Verified M2 operator"}
                      </p>
                    </div>
                    <span className="surface-chip px-3 py-1 font-mono-tech text-[12.5px] text-[var(--text-primary)]">
                      Δ {formatSignedDeltaPp(activeCondition.score_delta, 2)} ·{" "}
                      {activeCondition.prediction_changed
                        ? "Prediction changed"
                        : "Prediction unchanged"}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    {/* Original */}
                    <div className="surface-card p-3.5">
                      <div className="mb-2 flex items-center justify-between text-[12px]">
                        <span className="font-medium text-[var(--text-primary)]">Original</span>
                        <span className="font-mono-tech text-[var(--text-muted)]">
                          {currentResult.image.width}×{currentResult.image.height} ·{" "}
                          {formatBytes(currentResult.image.size_bytes)}
                        </span>
                      </div>
                      <div className="aspect-[4/3] overflow-hidden rounded-[8px] border border-[var(--border-subtle)] bg-[#101010]">
                        <img
                          src={selectedImage.previewUrl}
                          alt="Original unmodified input"
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <div className="mt-3 flex items-baseline justify-between">
                        <span className="font-mono-tech text-[22px] text-[var(--text-primary)]">
                          {formatPercent(currentResult.baseline.ai_score, 1)}
                        </span>
                        <span className="text-[13px] text-[var(--text-secondary)]">
                          {currentResult.baseline.display_label}
                        </span>
                      </div>
                    </div>

                    {/* Transformed Copy */}
                    <div className="surface-card p-3.5">
                      <div className="mb-2 flex items-center justify-between text-[12px]">
                        <span className="font-medium text-[var(--text-primary)]">
                          Transformed copy
                        </span>
                        <span className="font-mono-tech text-[var(--text-muted)]">
                          {activeCondition.transformed_width}×{activeCondition.transformed_height} ·{" "}
                          {formatBytes(activeCondition.transformed_size_bytes)}
                        </span>
                      </div>
                      <div className="aspect-[4/3] overflow-hidden rounded-[8px] border border-[var(--border-subtle)] bg-[#101010]">
                        {activeCondition.preview_data_url ? (
                          <img
                            src={activeCondition.preview_data_url}
                            alt={`Transformed copy: ${activeCondition.label}`}
                            className="h-full w-full object-contain"
                          />
                        ) : (
                          <div className="flex h-full items-center justify-center text-[12px] text-[var(--text-muted)]">
                            Preview omitted
                          </div>
                        )}
                      </div>
                      <div className="mt-3 flex items-baseline justify-between">
                        <span className="font-mono-tech text-[22px] text-[var(--text-primary)]">
                          {formatPercent(activeCondition.transformed_score, 1)}
                        </span>
                        <span className="text-[13px] text-[var(--text-secondary)]">
                          {activeCondition.transformed_display_label} (
                          {formatMs(activeCondition.inference_time_ms)})
                        </span>
                      </div>
                    </div>
                  </div>
                </section>

                {/* Score Sensitivity Chart */}
                <section className="surface-panel p-5 sm:p-6">
                  <h3 className="mb-4 font-sans text-[15px] font-medium text-[var(--text-primary)]">
                    AI score across conditions (%)
                  </h3>
                  <div className="h-[220px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                        <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" vertical={false} />
                        <XAxis
                          dataKey="name"
                          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
                          axisLine={{ stroke: "var(--border)" }}
                          tickLine={false}
                        />
                        <YAxis
                          domain={[0, 100]}
                          tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "var(--surface)",
                            borderColor: "var(--border)",
                            borderRadius: "8px",
                            color: "var(--text-primary)",
                            fontSize: "12px",
                          }}
                        />
                        <ReferenceLine
                          y={currentResult.baseline.threshold * 100}
                          stroke="var(--text-secondary)"
                          strokeDasharray="4 4"
                        />
                        <Bar dataKey="score" fill="var(--text-primary)" radius={[4, 4, 0, 0]} maxBarSize={42} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="mt-4 flex items-start gap-2.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-[12px] leading-relaxed text-[var(--text-muted)]">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
                    <span>{currentResult.scientific_note}</span>
                  </div>
                </section>
              </>
            ) : (
              <section className="surface-panel flex min-h-[300px] min-w-0 flex-col items-center justify-center overflow-hidden p-8 text-center">
                <p className="font-serif-editorial text-[28px] text-[var(--text-primary)]">
                  Ready for perturbation test
                </p>
                <p className="mt-2 w-full max-w-[460px] text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
                  Choose a JPEG quality or native downsampling scale on the left, or run the full
                  6-condition M2 suite to inspect score shifts on{" "}
                  <span
                    className="font-mono-tech inline-block max-w-[min(100%,300px)] truncate align-bottom text-[var(--text-primary)]"
                    title={selectedImage.filename}
                  >
                    {selectedImage.filename}
                  </span>
                  .
                </p>
              </section>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
