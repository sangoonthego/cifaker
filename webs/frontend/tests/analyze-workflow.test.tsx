import { describe, expect, it, vi, beforeEach } from "vitest";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRouter } from "@/app/router";
import { useAnalysisStore } from "@/stores/analysis-store";
import type { ModelListResponse, PredictResponse } from "@/types/api";

const MOCK_MODELS_RESPONSE: ModelListResponse = {
  demo_mode: false,
  manifest_source: "manifest.json",
  total: 4,
  available_count: 1,
  models: [
    {
      model_id: "resnet50-b00-seed42",
      display_name: "ResNet50",
      architecture: "resnet50",
      short_description: "Strong baseline, well-studied",
      experiment_id: "B00",
      seed: 42,
      checkpoint_epoch: 22,
      checkpoint_sha256: "abc123",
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
      default_for_architecture: true,
      availability: "available",
      availability_reason: null,
      contract_verified: true,
      demo_runnable: false,
      notes: "Verified ResNet50 B00",
    },
    {
      model_id: "mobilenetv3-large-b00-seed42",
      display_name: "MobileNetV3-Large",
      architecture: "mobilenetv3_large",
      short_description: "Lightweight & efficient",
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
      default_for_architecture: true,
      availability: "not_installed",
      availability_reason: "MobileNetV3-Large checkpoint is not installed locally.",
      contract_verified: false,
      demo_runnable: false,
      notes: "Pending training",
    },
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
      default_for_architecture: true,
      availability: "not_installed",
      availability_reason: "DenseNet121 checkpoint is not installed locally.",
      contract_verified: false,
      demo_runnable: false,
      notes: "Pending training",
    },
    {
      model_id: "convnext-tiny-b00-seed42",
      display_name: "ConvNeXt-Tiny",
      architecture: "convnext_tiny",
      short_description: "Modern CNN with strong accuracy",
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
      default_for_architecture: true,
      availability: "not_installed",
      availability_reason: "ConvNeXt-Tiny checkpoint is not installed locally.",
      contract_verified: false,
      demo_runnable: false,
      notes: "Pending training",
    },
  ],
};

const MOCK_PREDICTION: PredictResponse = {
  analysis_id: "analysis-uuid-001",
  persisted: true,
  status: "completed",
  is_demo: false,
  model: {
    id: "resnet50-b00-seed42",
    architecture: "ResNet50",
    architecture_key: "resnet50",
    experiment_id: "B00",
    seed: 42,
    checkpoint_epoch: 22,
    checkpoint_sha256: "abc123",
    dataset_release: "genimage-120k-v1",
  },
  prediction: {
    label: "FAKE",
    display_label: "Likely AI-generated",
    raw_logit: 1.4,
    ai_score: 0.802184,
    real_score: 0.197816,
    threshold: 0.5,
    threshold_is_custom: false,
    calibrated: false,
  },
  image: {
    filename: "sample.jpg",
    format: "JPEG",
    width: 1024,
    height: 768,
    size_bytes: 12000,
    sha256: "deadbeef",
  },
  execution: {
    device: "cpu",
    input_size: [224, 224],
    model_load_time_ms: 120,
    preprocess_time_ms: 8,
    inference_time_ms: 37,
    total_time_ms: 165,
    cache_hit: false,
  },
  disclaimer:
    "Model prediction, not definitive proof of image origin. Results may be uncertain for heavily edited, compressed, or out-of-distribution images.",
};

function renderApp(initialEntries = ["/analyze"]) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRouter />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Cifaker Analyze, Availability, Stale State, and Cross-Route Session", () => {
  beforeEach(() => {
    useAnalysisStore.setState({
      selectedImage: null,
      selectedModelId: "resnet50-b00-seed42",
      threshold: 0.5,
      thresholdIsCustom: false,
      theme: "dark",
      infoModalOpen: false,
      lastPrediction: null,
      lastComparison: null,
      lastRobustness: null,
    });
  });

  it("handles upload, real prediction, stale invalidation, unavailable models, and cross-route persistence", async () => {
    const user = userEvent.setup();
    let lastFormData: FormData | null = null;
    let shouldFailPredict = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(
          JSON.stringify({
            status: "ok",
            app_name: "Cifaker",
            app_version: "0.1.0",
            device: "cpu",
            cuda_available: false,
            demo_mode: false,
            database_ready: true,
            registered_models: 4,
            available_models: 1,
            cached_models: [],
            github_repo_url: "https://github.com/sangoonthego/cifaker",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models")) {
        return new Response(JSON.stringify(MOCK_MODELS_RESPONSE), { status: 200 });
      }
      if (url.includes("/api/v1/analyses")) {
        return new Response(JSON.stringify({ total: 0, limit: 12, offset: 0, items: [] }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/v1/predict")) {
        lastFormData = init?.body as FormData;
        if (shouldFailPredict) {
          return new Response(
            JSON.stringify({ error_code: "INFERENCE_FAILURE", message: "Simulated inference failure" }),
            { status: 500 },
          );
        }
        return new Response(JSON.stringify(MOCK_PREDICTION), { status: 200 });
      }
      return new Response("Not found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp();

    // 1. Initial state: no image selected, analyze disabled
    expect(await screen.findByText("Look beyond the pixels.")).toBeInTheDocument();
    expect(screen.getByTestId("no-image-state")).toBeInTheDocument();
    expect(screen.getByTestId("analyze-image-button")).toBeDisabled();

    // 2. Reject empty file cleanly
    const input = screen.getByTestId("image-file-input") as HTMLInputElement;
    const emptyFile = new File([], "empty.jpg", { type: "image/jpeg" });
    await user.upload(input, emptyFile);
    expect(await screen.findByRole("alert")).toHaveTextContent(/empty/i);

    // 3. Upload valid original file -> metadata bar & image-ready state appear
    const origBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]);
    const origFile = new File([origBytes], "alpine.jpg", { type: "image/jpeg" });
    await user.upload(input, origFile);

    await waitFor(() => {
      expect(screen.getByTestId("selected-image-preview")).toBeInTheDocument();
    });
    expect(screen.getByTestId("image-metadata-bar")).toHaveTextContent("alpine.jpg");
    expect(screen.getByTestId("image-ready-state")).toBeInTheDocument();
    expect(screen.getByTestId("analyze-image-button")).toBeEnabled();

    // 4. Selecting unavailable DenseNet121 disables inference and shows honest reason
    await user.click(screen.getByTestId("model-card-densenet121"));
    expect(screen.getByTestId("analyze-image-button")).toBeDisabled();
    expect(screen.getByTestId("model-unavailable-state")).toBeInTheDocument();

    // 5. Switch back to available ResNet50 and execute analysis
    await user.click(screen.getByTestId("model-card-resnet50"));
    await user.click(screen.getByTestId("analyze-image-button"));

    expect(await screen.findByTestId("prediction-outcome")).toBeInTheDocument();
    expect(screen.getByTestId("primary-score-value")).toHaveTextContent("80.2%");
    expect(screen.getByTestId("primary-score-caption")).toHaveTextContent("Predicted class score");
    expect(screen.getByTestId("secondary-score-label")).toHaveTextContent("Real score");
    expect(screen.getByTestId("secondary-score-value")).toHaveTextContent("19.8%");
    expect(screen.getByTestId("classification-label")).toHaveTextContent("Likely AI-generated");
    // Verify exact original unmodified bytes were sent in multipart form
    expect(lastFormData).not.toBeNull();
    const sentFile = lastFormData!.get("image") as File;
    expect(sentFile).toBeInstanceOf(File);
    expect(sentFile.name).toBe(origFile.name);
    expect(sentFile.size).toBe(origBytes.byteLength);
    expect(sentFile.type).toBe(origFile.type);
    const readBytes = await new Promise<number[]>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(Array.from(new Uint8Array(reader.result as ArrayBuffer)));
      reader.onerror = () => reject(reader.error);
      reader.readAsArrayBuffer(sentFile);
    });
    expect(readBytes).toEqual(Array.from(origBytes));

    // 6. Changing threshold inside Advanced settings marks previous prediction as stale
    await user.click(screen.getByTestId("advanced-settings-toggle"));
    expect(screen.getByText(/Documented B00 operating point/i)).toBeInTheDocument();
    act(() => {
      useAnalysisStore.getState().setThreshold(0.75, 0.5);
    });
    expect(await screen.findByTestId("stale-result-banner")).toBeInTheDocument();

    // 7. Replacing image clears previous prediction so stale score NEVER displays for new image
    const secondFile = new File([new Uint8Array([1, 2, 3])], "street.jpg", { type: "image/jpeg" });
    await user.upload(input, secondFile);
    await waitFor(() => {
      expect(screen.getByTestId("image-metadata-bar")).toHaveTextContent("street.jpg");
    });
    expect(screen.queryByTestId("prediction-outcome")).not.toBeInTheDocument();
    expect(screen.getByTestId("image-ready-state")).toBeInTheDocument();

    // 8. API failure state renders error cleanly
    shouldFailPredict = true;
    await user.click(screen.getByTestId("analyze-image-button"));
    expect(await screen.findByTestId("inference-error-state")).toHaveTextContent(
      "Simulated inference failure",
    );

    // 9. Navigate to Compare route -> active image persists across routes!
    await user.click(screen.getAllByRole("link", { name: "Compare" })[0]);
    expect(await screen.findByTestId("compare-active-image")).toBeInTheDocument();
    expect(screen.getByText("street.jpg")).toBeInTheDocument();

    vi.unstubAllGlobals();
  });
});
