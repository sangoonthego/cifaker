import React from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "@/components/layout/AppShell";
import { AnalyzePage } from "@/features/analyze/AnalyzePage";
import { ComparePage } from "@/features/compare/ComparePage";
import { RobustnessPage } from "@/features/robustness/RobustnessPage";
import { ResearchPage } from "@/features/research/ResearchPage";

export const AppRouter: React.FC = () => {
  return (
    <AppShell>
      <Routes>
        <Route path="/" element={<Navigate to="/analyze" replace />} />
        <Route path="/analyze" element={<AnalyzePage />} />
        <Route path="/compare" element={<ComparePage />} />
        <Route path="/robustness" element={<RobustnessPage />} />
        <Route path="/research" element={<ResearchPage />} />
        <Route path="*" element={<Navigate to="/analyze" replace />} />
      </Routes>
    </AppShell>
  );
};
