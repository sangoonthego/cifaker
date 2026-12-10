import fs from "node:fs";
import path from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { AnalysisResultCard } from "@/features/analyze/AnalysisResultCard";
import { derivePredictionDisplay } from "@/utils/prediction-display";
import { formatDisplayPercent, formatPercent } from "@/utils/format";
import type { PredictionPayload, PredictResponse } from "@/types/api";

function stableSigmoid(z: number): number {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function round6(x: number): number {
  return Math.round(x * 1e6) / 1e6;
}

function makePredictResponse(prediction: PredictionPayload): PredictResponse {
  return {
    analysis_id: "h6-synthetic-utility-audit",
    persisted: false,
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
      filename: "synthetic_audit.jpg",
      format: "JPEG",
      width: 224,
      height: 224,
      size_bytes: 12345,
      sha256: "synthetic-utility-boundary-case",
    },
    execution: {
      device: "cpu",
      input_size: [224, 224],
      model_load_time_ms: 0,
      preprocess_time_ms: 2.0,
      inference_time_ms: 40.0,
      total_time_ms: 42.0,
      cache_hit: true,
    },
    disclaimer:
      "Model prediction, not definitive proof of image origin. Results may be uncertain for heavily edited, compressed, or out-of-distribution images.",
  };
}

interface SyntheticBoundaryCase {
  caseId: string;
  category: string;
  rawLogit: number;
  threshold: number;
  thresholdIsCustom: boolean;
  simulateApiRound6: boolean;
  expectedLabel: "REAL" | "FAKE";
  expectedPrimaryText: string;
  expectedSecondaryLabel: "AI-generated score" | "Real score";
  expectedSecondaryText: string;
}

const SYNTHETIC_BOUNDARY_CASES: SyntheticBoundaryCase[] = [
  {
    caseId: "syn_logit_zero",
    category: "zero_logit_boundary",
    rawLogit: 0.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "50.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "50.0%",
  },
  {
    caseId: "syn_near_threshold_neg_1e4",
    category: "near_threshold",
    rawLogit: -1e-4,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "50.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "50.0%",
  },
  {
    caseId: "syn_near_threshold_pos_1e4",
    category: "near_threshold",
    rawLogit: 1e-4,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "50.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "50.0%",
  },
  {
    caseId: "syn_near_threshold_neg_001",
    category: "near_threshold",
    rawLogit: -0.01,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "50.2%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "49.8%",
  },
  {
    caseId: "syn_near_threshold_pos_001",
    category: "near_threshold",
    rawLogit: 0.01,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "50.2%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "49.8%",
  },
  {
    caseId: "syn_pos_moderate_1",
    category: "positive_logit",
    rawLogit: 1.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "73.1%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "26.9%",
  },
  {
    caseId: "syn_neg_moderate_1",
    category: "negative_logit",
    rawLogit: -1.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "73.1%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "26.9%",
  },
  {
    caseId: "syn_100pct_below_pos_7599",
    category: "rounding_100pct_threshold",
    rawLogit: 7.599,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "99.9%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.1%",
  },
  {
    caseId: "syn_100pct_unrounded_pos_7600",
    category: "rounding_100pct_threshold_exact_unrounded",
    rawLogit: 7.6,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: false,
    expectedLabel: "FAKE",
    expectedPrimaryText: "99.9%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.1%",
  },
  {
    caseId: "syn_100pct_api_round6_pos_7600",
    category: "rounding_100pct_threshold_api_round6_interaction",
    rawLogit: 7.6,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.1%",
  },
  {
    caseId: "syn_100pct_above_pos_7601",
    category: "rounding_100pct_threshold",
    rawLogit: 7.601,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: false,
    expectedLabel: "FAKE",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_100pct_above_neg_7601",
    category: "rounding_100pct_threshold",
    rawLogit: -7.601,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: false,
    expectedLabel: "REAL",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_extreme_neg_landscape_like",
    category: "extreme_negative_logit",
    rawLogit: -8.939857,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_extreme_pos_15",
    category: "extreme_positive_logit_api_1_0",
    rawLogit: 15.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_extreme_neg_15",
    category: "extreme_negative_logit_api_0_0",
    rawLogit: -15.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_extreme_pos_50",
    category: "extreme_positive_logit",
    rawLogit: 50.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_extreme_neg_50",
    category: "extreme_negative_logit",
    rawLogit: -50.0,
    threshold: 0.5,
    thresholdIsCustom: false,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "100.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "0.0%",
  },
  {
    caseId: "syn_custom_thresh_070_real_non_max",
    category: "custom_threshold_non_max",
    rawLogit: Math.log(0.6 / 0.4),
    threshold: 0.7,
    thresholdIsCustom: true,
    simulateApiRound6: true,
    expectedLabel: "REAL",
    expectedPrimaryText: "40.0%",
    expectedSecondaryLabel: "AI-generated score",
    expectedSecondaryText: "60.0%",
  },
  {
    caseId: "syn_custom_thresh_030_fake_non_max",
    category: "custom_threshold_non_max",
    rawLogit: Math.log(0.4 / 0.6),
    threshold: 0.3,
    thresholdIsCustom: true,
    simulateApiRound6: true,
    expectedLabel: "FAKE",
    expectedPrimaryText: "40.0%",
    expectedSecondaryLabel: "Real score",
    expectedSecondaryText: "60.0%",
  },
];

const auditRows: Array<Record<string, string>> = [];

describe("H6 Frontend Utility Parity Audit (Actual derivePredictionDisplay & formatPercent)", () => {
  it.each(SYNTHETIC_BOUNDARY_CASES)(
    "$caseId ($category, z=$rawLogit, thr=$threshold, round6=$simulateApiRound6)",
    (tc) => {
      const exactAi = stableSigmoid(tc.rawLogit);
      const exactReal = 1.0 - exactAi;
      const label: "REAL" | "FAKE" = exactAi >= tc.threshold ? "FAKE" : "REAL";
      expect(label).toBe(tc.expectedLabel);

      const apiAi = tc.simulateApiRound6 ? round6(exactAi) : exactAi;
      const apiReal = tc.simulateApiRound6 ? round6(exactReal) : exactReal;

      const payload: PredictionPayload = {
        label,
        display_label: label === "FAKE" ? "Likely AI-generated" : "Likely real",
        raw_logit: tc.simulateApiRound6 ? round6(tc.rawLogit) : tc.rawLogit,
        ai_score: apiAi,
        real_score: apiReal,
        threshold: tc.threshold,
        threshold_is_custom: tc.thresholdIsCustom,
        calibrated: false,
      };

      const derived = derivePredictionDisplay(payload);

      const expectedDisplayPrimary = formatDisplayPercent(derived.primaryScore, 1);
      const expectedDisplaySecondary = formatDisplayPercent(derived.secondaryScore, 1);

      expect(derived.predictedLabel).toBe(tc.expectedLabel);
      // Verify exact raw 1-decimal percentage rounding behavior (proving 100.0% crossover at |z| >= ~7.6004)
      expect(formatPercent(derived.primaryScore, 1)).toBe(tc.expectedPrimaryText);
      // Verify presentation-layer extreme-score rule (>99.9% / <0.1% for scores outside [0.001, 0.999])
      expect(derived.primaryPercentText).toBe(expectedDisplayPrimary);
      expect(derived.primaryCaption).toBe("Predicted class score");
      expect(derived.primaryCaption.toLowerCase()).not.toContain("accuracy");
      expect(derived.primaryCaption.toLowerCase()).not.toContain("calibrated");
      expect(derived.secondaryLabel).toBe(tc.expectedSecondaryLabel);
      expect(derived.secondaryPercentText).toBe(expectedDisplaySecondary);

      // Verify full component rendering matches utility output without recalculating backend label
      const { unmount } = render(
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

      const renderedPrimary = screen.getByTestId("primary-score-value").textContent?.trim() ?? "";
      const renderedCaption = screen.getByTestId("primary-score-caption").textContent?.trim() ?? "";
      const renderedLabel = screen.getByTestId("classification-label").textContent?.trim() ?? "";
      const renderedSecondaryLabel =
        screen.getByTestId("secondary-score-label").textContent?.trim() ?? "";
      const renderedSecondaryVal =
        screen.getByTestId("secondary-score-value").textContent?.trim() ?? "";

      expect(renderedPrimary).toBe(expectedDisplayPrimary);
      expect(renderedCaption).toBe("Predicted class score");
      expect(renderedLabel).toBe(payload.display_label);
      expect(renderedSecondaryLabel).toBe(tc.expectedSecondaryLabel);
      expect(renderedSecondaryVal).toBe(expectedDisplaySecondary);
      expect(screen.getByTestId("active-calibration-status")).toHaveTextContent(/Uncalibrated/i);

      auditRows.push({
        case_id: tc.caseId,
        case_origin: "SYNTHETIC_UTILITY_BOUNDARY",
        category: tc.category,
        raw_logit: String(payload.raw_logit),
        simulate_api_round6: String(tc.simulateApiRound6),
        threshold: tc.threshold.toFixed(2),
        backend_label: payload.label,
        ai_score: String(payload.ai_score),
        real_score: String(payload.real_score),
        derived_label: derived.predictedLabel,
        derived_primary_percent: derived.primaryPercentText,
        derived_secondary_label: derived.secondaryLabel,
        derived_secondary_percent: derived.secondaryPercentText,
        rendered_primary_percent: renderedPrimary,
        rendered_caption: renderedCaption,
        status: "PASS",
      });

      unmount();
    },
  );

  afterAll(() => {
    const outCsv = process.env.CIFAKER_H6_FRONTEND_CSV;
    if (!outCsv || auditRows.length === 0) return;
    fs.mkdirSync(path.dirname(outCsv), { recursive: true });
    const headers = Object.keys(auditRows[0]);
    const lines = [
      headers.join(","),
      ...auditRows.map((row) =>
        headers
          .map((h) => {
            const v = row[h] ?? "";
            return v.includes(",") || v.includes('"') ? `"${v.replaceAll('"', '""')}"` : v;
          })
          .join(","),
      ),
    ];
    fs.writeFileSync(outCsv, `${lines.join("\n")}\n`, "utf-8");
  });
});
