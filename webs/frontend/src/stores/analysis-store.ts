import { create } from "zustand";
import type {
  CompareResponse,
  InferenceMode,
  PredictResponse,
  RobustnessResponse,
  SelectedImageAsset,
} from "@/types/api";

export const DEFAULT_RESEARCH_MODEL_ID = "resnet50-scratch-b00-seed42";

export interface PredictionSnapshot {
  result: PredictResponse;
  imageSelectionKey: string;
  modelId: string;
  threshold: number;
  inferenceMode: InferenceMode;
}

export interface ComparisonSnapshot {
  result: CompareResponse;
  imageSelectionKey: string;
  threshold: number;
  inferenceMode: InferenceMode;
  compareRawVsCalibrated: boolean;
}

export interface RobustnessSnapshot {
  result: RobustnessResponse;
  imageSelectionKey: string;
  modelId: string;
  threshold: number;
}

interface AnalysisSessionState {
  /** Active original image preserved across Analyze, Compare, and Robustness (never written to localStorage). */
  selectedImage: SelectedImageAsset | null;
  selectedModelId: string;
  inferenceMode: InferenceMode;
  threshold: number;
  thresholdIsCustom: boolean;
  theme: "dark" | "light";
  infoModalOpen: boolean;

  lastPrediction: PredictionSnapshot | null;
  lastComparison: ComparisonSnapshot | null;
  lastRobustness: RobustnessSnapshot | null;

  setSelectedImage: (asset: SelectedImageAsset | null) => void;
  setSelectedModelId: (modelId: string, defaultThreshold?: number) => void;
  setInferenceMode: (mode: InferenceMode) => void;
  setThreshold: (threshold: number, defaultThreshold?: number) => void;
  resetThreshold: (defaultThreshold: number) => void;
  setLastPrediction: (snapshot: PredictionSnapshot | null) => void;
  setLastComparison: (snapshot: ComparisonSnapshot | null) => void;
  setLastRobustness: (snapshot: RobustnessSnapshot | null) => void;
  toggleTheme: () => void;
  setInfoModalOpen: (open: boolean) => void;
}

export const useAnalysisStore = create<AnalysisSessionState>((set, get) => ({
  selectedImage: null,
  selectedModelId: DEFAULT_RESEARCH_MODEL_ID,
  inferenceMode: "raw",
  threshold: 0.5,
  thresholdIsCustom: false,
  theme: "dark",
  infoModalOpen: false,

  lastPrediction: null,
  lastComparison: null,
  lastRobustness: null,

  setSelectedImage: (asset) => {
    const prev = get().selectedImage;
    if (prev && prev.previewUrl !== asset?.previewUrl && prev.previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(prev.previewUrl);
    }
    set({ selectedImage: asset });
  },

  setSelectedModelId: (modelId, defaultThreshold) => {
    const state = get();
    if (defaultThreshold !== undefined && !state.thresholdIsCustom) {
      set({ selectedModelId: modelId, threshold: defaultThreshold });
    } else {
      set({ selectedModelId: modelId });
    }
  },

  setInferenceMode: (mode) => set({ inferenceMode: mode }),

  setThreshold: (threshold, defaultThreshold = 0.5) => {
    const clamped = Math.min(1, Math.max(0, Number(threshold.toFixed(2))));
    set({
      threshold: clamped,
      thresholdIsCustom: Math.abs(clamped - defaultThreshold) > 1e-6,
    });
  },

  resetThreshold: (defaultThreshold) => {
    set({ threshold: defaultThreshold, thresholdIsCustom: false });
  },

  setLastPrediction: (snapshot) => set({ lastPrediction: snapshot }),
  setLastComparison: (snapshot) => set({ lastComparison: snapshot }),
  setLastRobustness: (snapshot) => set({ lastRobustness: snapshot }),

  toggleTheme: () => {
    const next = get().theme === "dark" ? "light" : "dark";
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", next);
      document.documentElement.classList.toggle("dark", next === "dark");
    }
    set({ theme: next });
  },

  setInfoModalOpen: (open) => set({ infoModalOpen: open }),
}));
