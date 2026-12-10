import type { InferenceMode, PredictionPayload, SavedAnalysisSummary } from "@/types/api";
import { formatDisplayPercent } from "@/utils/format";

export interface PredictionDisplayModel {
  predictedLabel: "REAL" | "FAKE";
  displayLabel: string;
  primaryScore: number;
  primaryPercentText: string;
  primaryCaption: "Predicted class score";
  secondaryLabel: "AI-generated score" | "Real score";
  secondaryScore: number;
  secondaryPercentText: string;
  realPercent: number;
  aiPercent: number;
  realPercentText: string;
  aiPercentText: string;
  threshold: number;
  thresholdPercent: number;
  thresholdIsCustom: boolean;
  inferenceMode: InferenceMode;
  temperature: number;
  calibrated: boolean;
  isExtremeScore: boolean;
}

/**
 * Derive Analysis Result and Compare presentation values strictly from the backend-returned
 * `prediction.label`, `ai_score`, `real_score`, `inference_mode`, `temperature`, and `threshold`.
 *
 * Never recalculates the predicted label on the frontend and never uses
 * `Math.max(ai_score, real_score)` because custom thresholds can legitimately
 * select a class whose score is below 0.50.
 */
export function derivePredictionDisplay(prediction: PredictionPayload): PredictionDisplayModel {
  const isFake = prediction.label === "FAKE";
  const realScore = Math.min(1, Math.max(0, prediction.real_score));
  const aiScore = Math.min(1, Math.max(0, prediction.ai_score));
  const primaryScore = isFake ? aiScore : realScore;
  const secondaryScore = isFake ? realScore : aiScore;
  const threshold = Math.min(1, Math.max(0, prediction.threshold));
  const inferenceMode: InferenceMode =
    prediction.inference_mode ?? (prediction.calibrated ? "calibrated" : "raw");
  const temperature = prediction.temperature ?? 1.0;

  return {
    predictedLabel: prediction.label,
    displayLabel:
      prediction.display_label || (isFake ? "Likely AI-generated" : "Likely real"),
    primaryScore,
    primaryPercentText: formatDisplayPercent(primaryScore, 1),
    primaryCaption: "Predicted class score",
    secondaryLabel: isFake ? "Real score" : "AI-generated score",
    secondaryScore,
    secondaryPercentText: formatDisplayPercent(secondaryScore, 1),
    realPercent: realScore * 100,
    aiPercent: aiScore * 100,
    realPercentText: formatDisplayPercent(realScore, 1),
    aiPercentText: formatDisplayPercent(aiScore, 1),
    threshold,
    thresholdPercent: threshold * 100,
    thresholdIsCustom: prediction.threshold_is_custom,
    inferenceMode,
    temperature,
    calibrated: Boolean(prediction.calibrated),
    isExtremeScore: primaryScore > 0.999,
  };
}

export interface SavedSummaryDisplayModel {
  shortLabel: string;
  predictedPercentText: string;
  aiPercentText: string;
  modeLabel: string;
}

/**
 * Consistent Saved History score derivation: displays the predicted class score
 * beside the predicted label, while keeping the raw AI score explicitly distinct.
 */
export function deriveSavedSummaryDisplay(item: SavedAnalysisSummary): SavedSummaryDisplayModel | null {
  if (!item.primary_label) return null;
  const isFake = item.primary_label.toUpperCase() === "FAKE";
  const aiScore = item.primary_ai_score;
  const realScore =
    item.primary_real_score !== undefined && item.primary_real_score !== null
      ? item.primary_real_score
      : aiScore !== null
        ? Math.min(1, Math.max(0, 1 - aiScore))
        : null;

  const predictedScore =
    item.primary_predicted_class_score !== undefined && item.primary_predicted_class_score !== null
      ? item.primary_predicted_class_score
      : isFake
        ? aiScore
        : realScore;

  const temp = item.primary_temperature ?? 1.0;
  const isCal = item.primary_inference_mode === "calibrated" || Boolean(item.primary_calibrated);

  return {
    shortLabel: isFake ? "Likely AI" : "Likely real",
    predictedPercentText: predictedScore !== null ? formatDisplayPercent(predictedScore, 1) : "—",
    aiPercentText: aiScore !== null ? formatDisplayPercent(aiScore, 1) : "—",
    modeLabel: isCal ? `Cal T=${temp.toFixed(2)}` : "Raw",
  };
}
