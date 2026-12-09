import React from "react";
import { FlaskConical } from "lucide-react";
import { AmbientBackground } from "@/components/layout/AmbientBackground";
import { AppHeader } from "@/components/layout/AppHeader";
import { InfoModal } from "@/components/layout/InfoModal";
import { useHealthQuery } from "@/hooks/use-api";

interface AppShellProps {
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const { data: health } = useHealthQuery();
  const githubUrl = health?.github_repo_url || "https://github.com/sangoonthego/cifaker";

  return (
    <div className="relative min-h-screen w-full overflow-x-hidden">
      <AmbientBackground />
      <AppHeader githubUrl={githubUrl} />

      {health?.demo_mode ? (
        <div
          role="status"
          className="relative z-20 mx-auto max-w-[1320px] px-5 sm:px-8 lg:px-10 pt-2"
        >
          <div className="surface-chip flex items-center justify-between gap-3 px-4 py-2 text-[12.5px] text-[var(--text-body)]">
            <span className="flex items-center gap-2">
              <FlaskConical className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
              <strong className="font-medium text-[var(--text-primary)]">
                Opt-in Demo Fixture Mode active:
              </strong>{" "}
              Models without local checkpoints return deterministic synthetic scores and are not saved
              as research results.
            </span>
          </div>
        </div>
      ) : null}

      <main className="relative z-10 mx-auto w-full max-w-[1320px] px-5 pt-4 pb-16 sm:px-8 lg:px-10">
        {children}
      </main>

      <InfoModal />
    </div>
  );
};
