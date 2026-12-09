import type { PredictionPayload } from "@/types/api";
import { formatPercent } from "@/utils/format";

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
}

/**
 * Derive Analysis Result presentation values strictly from the backend-returned
 * `prediction.label`, `ai_score`, `real_score`, and `threshold`.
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

  return {
    predictedLabel: prediction.label,
    displayLabel:
      prediction.display_label || (isFake ? "Likely AI-generated" : "Likely real"),
    primaryScore,
    primaryPercentText: formatPercent(primaryScore, 1),
    primaryCaption: "Predicted class score",
    secondaryLabel: isFake ? "Real score" : "AI-generated score",
    secondaryScore,
    secondaryPercentText: formatPercent(secondaryScore, 1),
    realPercent: realScore * 100,
    aiPercent: aiScore * 100,
    realPercentText: formatPercent(realScore, 1),
    aiPercentText: formatPercent(aiScore, 1),
    threshold,
    thresholdPercent: threshold * 100,
    thresholdIsCustom: prediction.threshold_is_custom,
  };
}
