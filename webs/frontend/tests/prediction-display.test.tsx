import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { AnalysisResultCard } from "@/features/analyze/AnalysisResultCard";
import { derivePredictionDisplay } from "@/utils/prediction-display";
import type { PredictionPayload, PredictResponse } from "@/types/api";

function makePredictResponse(prediction: PredictionPayload): PredictResponse {
  return {
    analysis_id: "test-analysis-id",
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
      checkpoint_sha256: "41253b356829447ff7b0d5eb74d6c2f4b0cd863bcd3ef7257333d7c0343368cc",
      dataset_release: "genimage-120k-v1",
    },
    prediction,
    image: {
      filename: "sample.jpg",
      format: "JPEG",
      width: 1152,
      height: 864,
      size_bytes: 884900,
      sha256: "deadbeef",
    },
    execution: {
      device: "cpu",
      input_size: [224, 224],
      model_load_time_ms: 0,
      preprocess_time_ms: 6,
      inference_time_ms: 95,
      total_time_ms: 101,
      cache_hit: true,
    },
    disclaimer:
      "Model prediction, not definitive proof of image origin. Results may be uncertain for heavily edited, compressed, or out-of-distribution images.",
  };
}

describe("derivePredictionDisplay & AnalysisResultCard score hierarchy", () => {
  const cases: Array<{
    name: string;
    label: "REAL" | "FAKE";
    displayLabel: string;
    aiScore: number;
    realScore: number;
    threshold: number;
    thresholdIsCustom: boolean;
    expectedPrimary: string;
    expectedSecondaryLabel: "AI-generated score" | "Real score";
    expectedSecondaryValue: string;
  }> = [
    {
      name: "REAL with high confidence (0.005 AI / 0.995 Real)",
      label: "REAL",
      displayLabel: "Likely real",
      aiScore: 0.005,
      realScore: 0.995,
      threshold: 0.5,
      thresholdIsCustom: false,
      expectedPrimary: "99.5%",
      expectedSecondaryLabel: "AI-generated score",
      expectedSecondaryValue: "0.5%",
    },
    {
      name: "FAKE with high confidence (0.948 AI / 0.052 Real)",
      label: "FAKE",
      displayLabel: "Likely AI-generated",
      aiScore: 0.948,
      realScore: 0.052,
      threshold: 0.5,
      thresholdIsCustom: false,
      expectedPrimary: "94.8%",
      expectedSecondaryLabel: "Real score",
      expectedSecondaryValue: "5.2%",
    },
    {
      name: "REAL borderline (0.423 AI / 0.577 Real)",
      label: "REAL",
      displayLabel: "Likely real",
      aiScore: 0.423,
      realScore: 0.577,
      threshold: 0.5,
      thresholdIsCustom: false,
      expectedPrimary: "57.7%",
      expectedSecondaryLabel: "AI-generated score",
      expectedSecondaryValue: "42.3%",
    },
    {
      name: "FAKE borderline (0.532 AI / 0.468 Real)",
      label: "FAKE",
      displayLabel: "Likely AI-generated",
      aiScore: 0.532,
      realScore: 0.468,
      threshold: 0.5,
      thresholdIsCustom: false,
      expectedPrimary: "53.2%",
      expectedSecondaryLabel: "Real score",
      expectedSecondaryValue: "46.8%",
    },
    {
      name: "REAL under custom threshold 0.70 where ai_score > real_score (0.60 AI / 0.40 Real)",
      label: "REAL",
      displayLabel: "Likely real",
      aiScore: 0.6,
      realScore: 0.4,
      threshold: 0.7,
      thresholdIsCustom: true,
      expectedPrimary: "40.0%",
      expectedSecondaryLabel: "AI-generated score",
      expectedSecondaryValue: "60.0%",
    },
  ];

  it.each(cases)("$name", (tc) => {
    const payload: PredictionPayload = {
      label: tc.label,
      display_label: tc.displayLabel,
      raw_logit: 0,
      ai_score: tc.aiScore,
      real_score: tc.realScore,
      threshold: tc.threshold,
      threshold_is_custom: tc.thresholdIsCustom,
      calibrated: false,
    };

    const derived = derivePredictionDisplay(payload);
    expect(derived.primaryPercentText).toBe(tc.expectedPrimary);
    expect(derived.primaryCaption).toBe("Predicted class score");
    expect(derived.secondaryLabel).toBe(tc.expectedSecondaryLabel);
    expect(derived.secondaryPercentText).toBe(tc.expectedSecondaryValue);

    render(
      <AnalysisResultCard
        selectedImage={null}
        selectedModel={undefined}
        demoMode={false}
        threshold={tc.threshold}
        phase="idle"
        errorMessage={null}
        result={makePredictResponse(payload)}
        isStaleConfig={false}
      />,
    );

    expect(screen.getByTestId("primary-score-value")).toHaveTextContent(tc.expectedPrimary);
    expect(screen.getByTestId("primary-score-caption")).toHaveTextContent("Predicted class score");
    expect(screen.getByTestId("classification-label")).toHaveTextContent(tc.displayLabel);
    expect(screen.getByTestId("secondary-score-label")).toHaveTextContent(
      tc.expectedSecondaryLabel,
    );
    expect(screen.getByTestId("secondary-score-value")).toHaveTextContent(
      tc.expectedSecondaryValue,
    );

    // Predicted class receives the active bright segment in the distribution bar
    expect(screen.getByTestId("distribution-real-segment")).toHaveAttribute(
      "data-active",
      tc.label === "REAL" ? "true" : "false",
    );
    expect(screen.getByTestId("distribution-ai-segment")).toHaveAttribute(
      "data-active",
      tc.label === "FAKE" ? "true" : "false",
    );

    // Separate AI-score threshold axis stays explicitly identified and preserves custom flag
    const axis = screen.getByTestId("ai-threshold-axis");
    expect(axis).toHaveTextContent("AI-score decision axis");
    expect(axis).toHaveTextContent(`AI threshold: ${tc.threshold.toFixed(2)}`);
    if (tc.thresholdIsCustom) {
      expect(axis).toHaveTextContent("(custom)");
    }
  });
});
