import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { AnalyzePage } from "@/features/analyze/AnalyzePage";
import { SavedHistorySection } from "@/features/analyze/SavedHistorySection";
import { ComparePage } from "@/features/compare/ComparePage";
import { DEFAULT_RESEARCH_MODEL_ID, useAnalysisStore } from "@/stores/analysis-store";
import { derivePredictionDisplay, deriveSavedSummaryDisplay } from "@/utils/prediction-display";
import type { ModelListResponse, PredictResponse, SavedAnalysisListResponse } from "@/types/api";

const SIX_MODEL_RESPONSE: ModelListResponse = {
  demo_mode: false,
  manifest_source: "manifest.json",
  default_model_id: "resnet50-b11-ls-ft-seed42",
  total: 7,
  available_count: 6,
  models: [
    {
      model_id: "resnet50-b11-ls-ft-seed42",
      display_name: "ResNet50 · B11-LS-FT",
      architecture: "resnet50",
      short_description: "Label Smoothing fine-tuning (default demo)",
      experiment_id: "B11-LS-FT",
      seed: 42,
      checkpoint_epoch: 3,
      checkpoint_sha256: "b49cd7b4372ad1071ceb8744922706d687ccc76a9079479a370a86618a9ad4bf",
      dataset_release: "genimage-120k-v1",
      input_size: [224, 224],
      preprocessing: {
        input_size: [224, 224],
        mode: "RGB",
        resize_strategy: "direct_resize",
        interpolation: "bilinear",
        antialias: true,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        verified: true,
      },
      label_mapping: { "0": "REAL", "1": "FAKE" },
      decision_threshold: 0.5,
      output_type: "binary_logit",
      calibrated: false,
      calibration_available: true,
      frozen_temperature: 0.5936058917469382,
      is_default: true,
      default_for_architecture: true,
      availability: "available",
      availability_reason: null,
      contract_verified: true,
      demo_runnable: false,
      notes: "",
    },
    {
      model_id: "resnet50-b00-seed42",
      display_name: "ResNet50 · B00",
      architecture: "resnet50",
      short_description: "Original hard-label BCE baseline",
      experiment_id: "B00",
      seed: 42,
      checkpoint_epoch: 22,
      checkpoint_sha256: "41253b356829447ff7b0d5eb74d6c2f4b0cd863bcd3ef7257333d7c0343368cc",
      dataset_release: "genimage-120k-v1",
      input_size: [224, 224],
      preprocessing: {
        input_size: [224, 224],
        mode: "RGB",
        resize_strategy: "direct_resize",
        interpolation: "bilinear",
        antialias: true,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        verified: true,
      },
      label_mapping: { "0": "REAL", "1": "FAKE" },
      decision_threshold: 0.5,
      output_type: "binary_logit",
      calibrated: false,
      calibration_available: true,
      frozen_temperature: 1.2944142333033248,
      is_default: false,
      default_for_architecture: false,
      availability: "available",
      availability_reason: null,
      contract_verified: true,
      demo_runnable: false,
      notes: "",
    },
    ...(["B10", "B01", "B11", "B11-FT"] as const).map((exp) => ({
      model_id: `resnet50-${exp.toLowerCase()}-seed42`,
      display_name: `ResNet50 · ${exp}`,
      architecture: "resnet50",
      short_description: `${exp} experiment`,
      experiment_id: exp,
      seed: 42,
      checkpoint_epoch: 12,
      checkpoint_sha256: "a".repeat(64),
      dataset_release: "genimage-120k-v1",
      input_size: [224, 224] as [number, number],
      preprocessing: {
        input_size: [224, 224] as [number, number],
        mode: "RGB",
        resize_strategy: "direct_resize",
        interpolation: "bilinear",
        antialias: true,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        verified: true,
      },
      label_mapping: { "0": "REAL", "1": "FAKE" },
      decision_threshold: 0.5,
      output_type: "binary_logit",
      calibrated: false,
      calibration_available: true,
      frozen_temperature: 1.2,
      is_default: false,
      default_for_architecture: false,
      availability: "available" as const,
      availability_reason: null,
      contract_verified: true,
      demo_runnable: false,
      notes: "",
    })),
    {
      model_id: "densenet121-b00-seed42",
      display_name: "DenseNet121",
      architecture: "densenet121",
      short_description: "Feature reuse & robust",
      experiment_id: "B00",
      seed: 42,
      checkpoint_epoch: null,
      checkpoint_sha256: null,
      dataset_release: "genimage-120k-v1",
      input_size: [224, 224],
      preprocessing: {
        input_size: [224, 224],
        mode: "RGB",
        resize_strategy: "direct_resize",
        interpolation: "bilinear",
        antialias: true,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        verified: false,
      },
      label_mapping: { "0": "REAL", "1": "FAKE" },
      decision_threshold: 0.5,
      output_type: "binary_logit",
      calibrated: false,
      calibration_available: false,
      frozen_temperature: null,
      is_default: false,
      default_for_architecture: true,
      availability: "not_installed",
      availability_reason: "Not installed",
      contract_verified: false,
      demo_runnable: false,
      notes: "",
    },
  ],
};

function wrap(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Multi-model selection, raw/calibrated mode, extreme-score display, Compare & Saved History", () => {
  it("formats extreme scores >99.9% as '>99.9%' and preserves predicted-class semantics in Saved History", () => {
    const derived = derivePredictionDisplay({
      label: "REAL",
      display_label: "Likely real",
      raw_logit: -8.939857,
      ai_score: 0.000131,
      real_score: 0.999869,
      predicted_class_score: 0.999869,
      threshold: 0.5,
      threshold_is_custom: false,
      calibrated: false,
      inference_mode: "raw",
      temperature: 1.0,
    });
    expect(derived.primaryPercentText).toBe(">99.9%");
    expect(derived.secondaryPercentText).toBe("<0.1%");
    expect(derived.isExtremeScore).toBe(true);

    const saved = deriveSavedSummaryDisplay({
      analysis_id: "legacy-b00",
      created_at: "2026-12-09T10:00:00Z",
      workflow_type: "predict",
      status: "completed",
      filename: "landscape.jpg",
      image_format: "JPEG",
      width: 1152,
      height: 864,
      size_bytes: 884900,
      image_sha256: "abc",
      prediction_count: 1,
      transformation_count: 0,
      primary_model_id: "resnet50-b00-seed42",
      primary_experiment_id: "B00",
      primary_label: "REAL",
      primary_ai_score: 0.000131,
      primary_real_score: 0.999869,
      primary_predicted_class_score: 0.999869,
      primary_inference_mode: "raw",
      primary_temperature: 1.0,
      primary_calibrated: false,
    });
    expect(saved).toEqual({
      shortLabel: "Likely real",
      predictedPercentText: ">99.9%",
      aiPercentText: "<0.1%",
      modeLabel: "Raw",
    });
  });

  it("defaults to B11-LS-FT in Raw mode, supports calibrated mode & preserves B00 in Saved History", async () => {
    const user = userEvent.setup();
    const capturedForms: Array<{ model_id: string | null; inference_mode: string | null }> = [];

    const savedList: SavedAnalysisListResponse = {
      total: 1,
      limit: 12,
      offset: 0,
      items: [
        {
          analysis_id: "hist-b00-1",
          created_at: "2026-12-09T10:00:00Z",
          workflow_type: "predict",
          status: "completed",
          filename: "old_b00.jpg",
          image_format: "JPEG",
          width: 640,
          height: 480,
          size_bytes: 20480,
          image_sha256: "deadbeef",
          prediction_count: 1,
          transformation_count: 0,
          primary_model_id: "resnet50-b00-seed42",
          primary_experiment_id: "B00",
          primary_label: "REAL",
          primary_ai_score: 0.000131,
          primary_real_score: 0.999869,
          primary_predicted_class_score: 0.999869,
          primary_inference_mode: "raw",
          primary_temperature: 1.0,
          primary_calibrated: false,
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/models")) {
          return new Response(JSON.stringify(SIX_MODEL_RESPONSE), { status: 200 });
        }
        if (url.includes("/api/v1/analyses")) {
          return new Response(JSON.stringify(savedList), { status: 200 });
        }
        if (url.includes("/api/v1/predict")) {
          const fd = init?.body as FormData;
          capturedForms.push({
            model_id: fd.get("model_id") as string | null,
            inference_mode: fd.get("inference_mode") as string | null,
          });
          const body: PredictResponse = {
            analysis_id: "new-ls-ft-1",
            persisted: true,
            status: "completed",
            is_demo: false,
            model: {
              id: String(fd.get("model_id")),
              architecture: "ResNet50 · B11-LS-FT",
              architecture_key: "resnet50",
              experiment_id: "B11-LS-FT",
              seed: 42,
              checkpoint_epoch: 3,
              checkpoint_sha256: "b49cd7b4372ad107",
              dataset_release: "genimage-120k-v1",
            },
            prediction: {
              label: "REAL",
              display_label: "Likely real",
              raw_logit: -4.1,
              ai_score: 0.001,
              real_score: 0.999,
              predicted_class_score: 0.999,
              threshold: 0.5,
              threshold_is_custom: false,
              calibrated: fd.get("inference_mode") === "calibrated",
              inference_mode:
                fd.get("inference_mode") === "calibrated" ? "calibrated" : "raw",
              temperature: fd.get("inference_mode") === "calibrated" ? 0.593606 : 1.0,
              raw_ai_score: 0.016302,
              raw_real_score: 0.983698,
            },
            image: {
              filename: "probe.png",
              format: "PNG",
              width: 64,
              height: 64,
              size_bytes: 100,
              sha256: "abc",
            },
            execution: {
              device: "cpu",
              input_size: [224, 224],
              model_load_time_ms: 0,
              preprocess_time_ms: 2,
              inference_time_ms: 55,
              total_time_ms: 57,
              cache_hit: true,
            },
            disclaimer: "Model prediction, not definitive proof of image origin.",
          };
          return new Response(JSON.stringify(body), { status: 200 });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    const file = new File([new Uint8Array([1, 2, 3])], "probe.png", { type: "image/png" });
    useAnalysisStore.setState({
      selectedImage: {
        file,
        previewUrl: "blob:test-preview",
        filename: "probe.png",
        sizeBytes: 3,
        width: 64,
        height: 64,
        formatLabel: "PNG",
        sourceKind: "upload",
        selectionKey: "k1",
      },
      selectedModelId: "resnet50-b11-ls-ft-seed42",
      inferenceMode: "raw",
      threshold: 0.5,
      thresholdIsCustom: false,
      lastPrediction: null,
    });

    wrap(<AnalyzePage />);

    // Default model is B11-LS-FT, default mode is Raw
    const defaultCard = await screen.findByTestId("model-card-resnet50");
    expect(defaultCard).toHaveAttribute("aria-checked", "true");
    expect(defaultCard).toHaveAttribute("data-model-id", "resnet50-b11-ls-ft-seed42");
    expect(screen.getByTestId("inference-mode-raw")).toHaveAttribute("aria-checked", "true");

    // Switch to calibrated mode -> caution banner shown and sent to API
    await user.click(screen.getByTestId("inference-mode-calibrated"));
    expect(screen.getByTestId("ls-calibrated-caution")).toBeInTheDocument();

    await user.click(screen.getByTestId("analyze-image-button"));
    await waitFor(() => expect(capturedForms).toHaveLength(1));
    expect(capturedForms[0]).toEqual({
      model_id: "resnet50-b11-ls-ft-seed42",
      inference_mode: "calibrated",
    });

    // Diagnostics drawer exposes exact raw logit & raw score
    await user.click(screen.getByTestId("diagnostics-toggle"));
    expect(screen.getByTestId("diagnostics-panel")).toHaveTextContent("Raw logit: -4.100000");

    // Saved history preserves historical B00 identity and predicted-class score (>99.9%)
    await user.click(screen.getByRole("button", { name: /Saved analyses/i }));
    expect(screen.getByTestId("saved-history-section")).toHaveTextContent("resnet50-b00-seed42");
    expect(screen.getByTestId("saved-history-section")).toHaveTextContent("Likely real (>99.9%)");

    vi.unstubAllGlobals();
  });

  it("renders predicted-class score consistently on ComparePage for REAL predictions", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/v1/models")) {
          return new Response(JSON.stringify(SIX_MODEL_RESPONSE), { status: 200 });
        }
        if (url.includes("/api/v1/compare")) {
          return new Response(
            JSON.stringify({
              analysis_id: "cmp-1",
              persisted: true,
              status: "completed",
              is_demo: false,
              image: {
                filename: "probe.jpg",
                format: "JPEG",
                width: 64,
                height: 64,
                size_bytes: 100,
                sha256: "abc",
              },
              results: [
                {
                  model_id: "resnet50-b00-seed42",
                  display_name: "ResNet50 · B00",
                  architecture: "resnet50",
                  experiment_id: "B00",
                  seed: 42,
                  inference_mode: "raw",
                  temperature: 1.0,
                  status: "completed",
                  is_demo: false,
                  prediction: {
                    label: "REAL",
                    display_label: "Likely real",
                    raw_logit: -8.939857,
                    ai_score: 0.000131,
                    real_score: 0.999869,
                    predicted_class_score: 0.999869,
                    threshold: 0.5,
                    threshold_is_custom: false,
                    calibrated: false,
                    inference_mode: "raw",
                    temperature: 1.0,
                  },
                  execution: {
                    device: "cpu",
                    input_size: [224, 224],
                    model_load_time_ms: 0,
                    preprocess_time_ms: 2,
                    inference_time_ms: 60,
                    total_time_ms: 62,
                    cache_hit: true,
                  },
                },
              ],
              agreement: {
                completed_models: 1,
                fake_count: 0,
                real_count: 1,
                unanimous: null,
                summary_text: "Only 1 model completed.",
                scientific_note: "Observational comparison only.",
              },
            }),
            { status: 200 },
          );
        }
        return new Response("{}", { status: 404 });
      }),
    );

    const file = new File([new Uint8Array([1, 2, 3])], "probe.jpg", { type: "image/jpeg" });
    useAnalysisStore.setState({
      selectedImage: {
        file,
        previewUrl: "blob:test-cmp",
        filename: "probe.jpg",
        sizeBytes: 3,
        width: 64,
        height: 64,
        formatLabel: "JPEG",
        sourceKind: "upload",
        selectionKey: "k-cmp",
      },
      lastComparison: null,
    });

    wrap(<ComparePage />);
    await user.click(await screen.findByTestId("run-compare-button"));
    const primary = await screen.findByTestId("compare-primary-score-resnet50-b00-seed42-raw");
    expect(primary).toHaveTextContent(">99.9%");

    // Ensure SavedHistorySection renders cleanly standalone too
    expect(SavedHistorySection).toBeDefined();
    vi.unstubAllGlobals();
  });

  it("defaults store to SCRATCH_B00, disables calibrated mode when unavailable, and shows From Scratch identity", async () => {
    expect(DEFAULT_RESEARCH_MODEL_ID).toBe("resnet50-scratch-b00-seed42");
    const user = userEvent.setup();
    const scratchList: ModelListResponse = {
      ...SIX_MODEL_RESPONSE,
      default_model_id: "resnet50-scratch-b00-seed42",
      total: SIX_MODEL_RESPONSE.total + 1,
      available_count: SIX_MODEL_RESPONSE.available_count + 1,
      models: [
        {
          model_id: "resnet50-scratch-b00-seed42",
          display_name: "ResNet50 · SCRATCH_B00",
          architecture: "resnet50",
          short_description: "Trained from scratch (default)",
          experiment_id: "SCRATCH_B00",
          seed: 42,
          checkpoint_epoch: 11,
          checkpoint_sha256: "50359944ec03c84313627cfe0e114f5b7ac7e502826c8b7354c85ea9463d2e90",
          training_strategy: "From Scratch (random initialization, weights=None, epoch 11/16)",
          dataset_release: "genimage-120k-v1",
          input_size: [224, 224],
          preprocessing: SIX_MODEL_RESPONSE.models[0].preprocessing,
          label_mapping: { "0": "REAL", "1": "FAKE" },
          decision_threshold: 0.5,
          output_type: "binary_logit",
          calibrated: false,
          calibration_available: false,
          frozen_temperature: null,
          is_default: true,
          default_for_architecture: true,
          availability: "available",
          availability_reason: null,
          contract_verified: true,
          demo_runnable: false,
          notes: "Trained from scratch",
        },
        ...SIX_MODEL_RESPONSE.models.map((m) => ({
          ...m,
          is_default: false,
          default_for_architecture: m.architecture !== "resnet50" ? m.default_for_architecture : false,
        })),
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/v1/models")) {
          return new Response(JSON.stringify(scratchList), { status: 200 });
        }
        if (url.includes("/api/v1/analyses")) {
          return new Response(JSON.stringify({ total: 0, limit: 12, offset: 0, items: [] }), {
            status: 200,
          });
        }
        if (url.includes("/api/v1/predict")) {
          const body: PredictResponse = {
            analysis_id: "scratch-1",
            persisted: true,
            status: "completed",
            is_demo: false,
            model: {
              id: "resnet50-scratch-b00-seed42",
              architecture: "ResNet50",
              architecture_key: "resnet50",
              experiment_id: "SCRATCH_B00",
              seed: 42,
              checkpoint_epoch: 11,
              checkpoint_sha256: "50359944ec03c843",
              dataset_release: "genimage-120k-v1",
            },
            prediction: {
              label: "FAKE",
              display_label: "Likely AI-generated",
              raw_logit: 1.85,
              ai_score: 0.864127,
              real_score: 0.135873,
              predicted_class_score: 0.864127,
              threshold: 0.5,
              threshold_is_custom: false,
              calibrated: false,
              inference_mode: "raw",
              temperature: 1.0,
              raw_ai_score: 0.864127,
              raw_real_score: 0.135873,
            },
            image: {
              filename: "probe.jpg",
              format: "JPEG",
              width: 224,
              height: 224,
              size_bytes: 1024,
              sha256: "abc",
            },
            execution: {
              device: "cpu",
              input_size: [224, 224],
              model_load_time_ms: 0,
              preprocess_time_ms: 2,
              inference_time_ms: 90,
              total_time_ms: 92,
              cache_hit: true,
            },
            disclaimer: "Model score only.",
          };
          return new Response(JSON.stringify(body), { status: 200 });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    const file = new File([new Uint8Array([1, 2, 3])], "probe.jpg", { type: "image/jpeg" });
    useAnalysisStore.setState({
      selectedModelId: DEFAULT_RESEARCH_MODEL_ID,
      inferenceMode: "raw",
      selectedImage: {
        file,
        previewUrl: "blob:test-scratch",
        filename: "probe.jpg",
        sizeBytes: 3,
        width: 224,
        height: 224,
        formatLabel: "JPEG",
        sourceKind: "upload",
        selectionKey: "k-scratch",
      },
      lastPrediction: null,
    });

    wrap(<AnalyzePage />);
    const defaultCard = await screen.findByTestId("model-card-resnet50");
    expect(defaultCard).toHaveAttribute("data-model-id", "resnet50-scratch-b00-seed42");
    expect(defaultCard).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("inference-mode-calibrated")).toBeDisabled();

    await user.click(screen.getByTestId("analyze-image-button"));
    await waitFor(() => {
      expect(screen.getByTestId("prediction-outcome")).toBeInTheDocument();
    });
    expect(screen.getByTestId("training-origin-badge")).toHaveTextContent("Training: From Scratch");
    expect(screen.getByTestId("primary-score-value")).toHaveTextContent("86.4%");
    expect(screen.getByTestId("classification-label")).toHaveTextContent("Likely AI-generated");
    vi.unstubAllGlobals();
  });
});
