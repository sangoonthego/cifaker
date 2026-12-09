import React from "react";
import { NavLink } from "react-router-dom";
import { Contrast, Github, Info } from "lucide-react";
import { useAnalysisStore } from "@/stores/analysis-store";

const NAV_ITEMS = [
  { to: "/analyze", label: "Analyze" },
  { to: "/compare", label: "Compare" },
  { to: "/robustness", label: "Robustness" },
  { to: "/research", label: "Research" },
] as const;

interface AppHeaderProps {
  githubUrl: string;
}

export const AppHeader: React.FC<AppHeaderProps> = ({ githubUrl }) => {
  const theme = useAnalysisStore((s) => s.theme);
  const toggleTheme = useAnalysisStore((s) => s.toggleTheme);
  const setInfoModalOpen = useAnalysisStore((s) => s.setInfoModalOpen);

  return (
    <header className="relative z-20 w-full border-b border-transparent">
      <div className="mx-auto flex h-[68px] max-w-[1320px] items-center justify-between gap-4 px-5 sm:px-8 lg:px-10">
        {/* Left: Brand Lockup */}
        <NavLink
          to="/analyze"
          className="group flex shrink-0 items-center gap-2.5 text-[var(--text-primary)] no-underline"
          aria-label="Cifaker ProofLens home"
        >
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
            className="text-[var(--text-primary)] transition-transform duration-150 group-hover:scale-[1.03]"
          >
            <path
              d="M12 3L3 7.8L12 12.6L21 7.8L12 3Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
            <path
              d="M3 12.2L12 17L21 12.2"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M3 16.5L12 21.3L21 16.5"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeOpacity="0.65"
            />
          </svg>
          <span className="font-serif-editorial text-[24px] leading-none tracking-[-0.01em] text-[var(--text-primary)]">
            Cifaker
          </span>
          <span
            aria-hidden="true"
            className="mx-0.5 h-4 w-px bg-[var(--border)]"
          />
          <span className="font-serif-editorial italic text-[16px] leading-none text-[var(--text-secondary)]">
            ProofLens
          </span>
        </NavLink>

        {/* Center: Primary Navigation */}
        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1.5">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                [
                  "rounded-full px-4 py-1.5 text-[14px] font-medium transition-all duration-150 no-underline",
                  isActive
                    ? "bg-[var(--surface-elevated)] text-[var(--text-primary)] border border-[var(--border)] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                    : "text-[var(--text-secondary)] border border-transparent hover:text-[var(--text-primary)] hover:bg-[var(--surface)]/60",
                ].join(" ")
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        {/* Right: Utility Actions */}
        <div className="flex shrink-0 items-center gap-2">
          <a
            href={githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Open Cifaker GitHub repository"
            title="GitHub repository"
            className="flex h-8 w-8 items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--surface)]/80 text-[var(--text-secondary)] transition-colors duration-150 hover:border-[var(--border-highlight)] hover:text-[var(--text-primary)]"
          >
            <Github className="h-[15px] w-[15px]" />
          </a>

          <button
            type="button"
            onClick={() => setInfoModalOpen(true)}
            aria-label="About Cifaker and ProofLens"
            title="Project & model information"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--surface)]/80 text-[var(--text-secondary)] transition-colors duration-150 hover:border-[var(--border-highlight)] hover:text-[var(--text-primary)]"
          >
            <Info className="h-[15px] w-[15px]" />
          </button>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} monochrome theme`}
            aria-pressed={theme === "light"}
            title={theme === "dark" ? "Switch to monochrome light theme" : "Switch to charcoal dark theme"}
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--surface)]/80 text-[var(--text-secondary)] transition-colors duration-150 hover:border-[var(--border-highlight)] hover:text-[var(--text-primary)]"
          >
            <Contrast className="h-[15px] w-[15px]" />
          </button>
        </div>
      </div>

      {/* Compact Mobile Navigation Strip */}
      <nav
        aria-label="Mobile navigation"
        className="mx-auto flex max-w-[1320px] items-center justify-center gap-1 px-4 pb-3 md:hidden"
      >
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            className={({ isActive }) =>
              [
                "rounded-full px-3 py-1 text-[13px] font-medium transition-colors no-underline",
                isActive
                  ? "bg-[var(--surface-elevated)] text-[var(--text-primary)] border border-[var(--border)]"
                  : "text-[var(--text-secondary)] border border-transparent hover:text-[var(--text-primary)]",
              ].join(" ")
            }
          >
            {item.label}
          </NavLink>
        ))}
      </nav>
    </header>
  );
};
