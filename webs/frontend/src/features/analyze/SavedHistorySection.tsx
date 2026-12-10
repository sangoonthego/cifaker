import React, { useState } from "react";
import { ChevronDown, Clock, Trash2 } from "lucide-react";
import { useDeleteAnalysisMutation, useSavedAnalysesQuery } from "@/hooks/use-api";
import { deriveSavedSummaryDisplay } from "@/utils/prediction-display";

export const SavedHistorySection: React.FC = () => {
  const [expanded, setExpanded] = useState(false);
  const { data, isLoading } = useSavedAnalysesQuery(12);
  const deleteMutation = useDeleteAnalysisMutation();

  const items = data?.items ?? [];

  return (
    <section
      aria-label="Saved analysis history"
      className="surface-panel mt-8 p-5 sm:p-6"
      data-testid="saved-history-section"
    >
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="flex w-full cursor-pointer items-center justify-between gap-3 text-left"
      >
        <div className="flex items-center gap-2.5">
          <Clock className="h-4 w-4 text-[var(--text-secondary)]" />
          <span className="text-[15px] font-medium text-[var(--text-primary)]">
            Saved analyses
          </span>
          <span className="surface-chip px-2 py-0.5 font-mono-tech text-[11.5px] text-[var(--text-secondary)]">
            {data?.total ?? 0}
          </span>
        </div>

        <div className="flex items-center gap-2 text-[12.5px] text-[var(--text-muted)]">
          <span className="hidden sm:inline">Local single-user history · metadata only</span>
          <ChevronDown
            className={[
              "h-4 w-4 transition-transform duration-150",
              expanded ? "rotate-180" : "",
            ].join(" ")}
          />
        </div>
      </button>

      {expanded ? (
        <div className="mt-4 border-t border-[var(--border-subtle)] pt-4">
          {isLoading ? (
            <p className="text-[13px] text-[var(--text-muted)]">Loading saved analyses…</p>
          ) : items.length === 0 ? (
            <p className="text-[13px] text-[var(--text-muted)]">
              No saved real-model analyses yet. Genuine predictions from installed checkpoints are
              recorded automatically with model provenance; opt-in demo outputs are never persisted.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-[13px]">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] text-[11.5px] uppercase tracking-wider text-[var(--text-muted)]">
                    <th className="py-2 pr-4 font-medium">Image</th>
                    <th className="py-2 pr-4 font-medium">Workflow</th>
                    <th className="py-2 pr-4 font-medium">Model</th>
                    <th className="py-2 pr-4 font-medium">Mode</th>
                    <th className="py-2 pr-4 font-medium">Outcome</th>
                    <th className="py-2 pr-4 font-medium">Timestamp</th>
                    <th className="py-2 text-right font-medium">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {items.map((item) => {
                    const outcome = deriveSavedSummaryDisplay(item);
                    return (
                      <tr key={item.analysis_id} className="text-[var(--text-body)]">
                        <td className="py-2.5 pr-4 font-mono-tech">
                          <span
                            className="inline-block max-w-[200px] truncate align-bottom sm:max-w-[260px]"
                            title={item.filename}
                          >
                            {item.filename}
                          </span>{" "}
                          <span className="text-[11.5px] text-[var(--text-muted)]">
                            ({item.width}×{item.height} {item.image_format})
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 capitalize text-[var(--text-secondary)]">
                          {item.workflow_type}
                        </td>
                        <td className="py-2.5 pr-4 font-mono-tech text-[12px]">
                          {item.primary_model_id ?? "—"}
                        </td>
                        <td className="py-2.5 pr-4 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                          {outcome ? outcome.modeLabel : "—"}
                        </td>
                        <td className="py-2.5 pr-4 font-mono-tech">
                          {outcome ? (
                            <span title={`Predicted class score: ${outcome.predictedPercentText} · AI score: ${outcome.aiPercentText}`}>
                              <span className="text-[var(--text-primary)]">
                                {outcome.shortLabel} ({outcome.predictedPercentText})
                              </span>
                              <span className="ml-1.5 text-[11px] text-[var(--text-muted)]">
                                · AI {outcome.aiPercentText}
                              </span>
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="py-2.5 pr-4 font-mono-tech text-[12px] text-[var(--text-muted)]">
                          {new Date(item.created_at).toLocaleString()}
                        </td>
                        <td className="py-2.5 text-right">
                          <button
                            type="button"
                            onClick={() => deleteMutation.mutate(item.analysis_id)}
                            disabled={deleteMutation.isPending}
                            aria-label={`Delete saved analysis for ${item.filename}`}
                            className="btn-secondary-charcoal inline-flex cursor-pointer items-center gap-1 px-2.5 py-1 text-[12px]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            Delete
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : null}
    </section>
  );
};
