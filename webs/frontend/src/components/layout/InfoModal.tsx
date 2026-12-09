import React, { useEffect } from "react";
import { X, ShieldAlert, Cpu, Database } from "lucide-react";
import { useAnalysisStore } from "@/stores/analysis-store";
import { useHealthQuery } from "@/hooks/use-api";

export const InfoModal: React.FC = () => {
  const open = useAnalysisStore((s) => s.infoModalOpen);
  const setOpen = useAnalysisStore((s) => s.setInfoModalOpen);
  const { data: health } = useHealthQuery();

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, setOpen]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="info-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-[2px]"
      onClick={() => setOpen(false)}
    >
      <div
        className="surface-panel animate-fade-in w-full max-w-[540px] p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-[var(--border-subtle)] pb-4">
          <div>
            <h2
              id="info-modal-title"
              className="font-serif-editorial text-[26px] leading-tight text-[var(--text-primary)]"
            >
              About Cifaker / ProofLens
            </h2>
            <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
              AI-generated image detection research workspace on <code className="font-mono-tech">genimage-120k-v1</code>.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setOpen(false)}
            aria-label="Close information dialog"
            className="btn-secondary-charcoal flex h-8 w-8 cursor-pointer items-center justify-center"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-[13.5px] leading-relaxed text-[var(--text-body)]">
          <div className="grid grid-cols-2 gap-3">
            <div className="surface-chip p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                <Cpu className="h-3.5 w-3.5" />
                Runtime Status
              </div>
              <div className="font-mono-tech mt-1 text-[13px] text-[var(--text-primary)]">
                {health ? `${health.device.toUpperCase()} · ${health.available_models}/${health.registered_models} models ready` : "Connecting…"}
              </div>
            </div>
            <div className="surface-chip p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                <Database className="h-3.5 w-3.5" />
                Privacy Policy
              </div>
              <div className="mt-1 text-[13px] text-[var(--text-primary)]">
                Metadata only · Raw images not stored
              </div>
            </div>
          </div>

          <p>
            Cifaker sends exact, unmodified image bytes to the FastAPI inference engine so preprocessing
            matches the verified research protocol (224×224 bilinear antialiased resize, ImageNet normalization,
            single binary logit).
          </p>

          <div className="surface-chip flex items-start gap-2.5 p-3 text-[12.5px] text-[var(--text-secondary)]">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
            <span>
              Outputs are uncalibrated model scores, not definitive proof of authenticity or origin.
              Baseline ResNet50 B00 exhibits known sensitivity to JPEG re-encoding and resolution scaling.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
