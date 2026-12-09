import React from "react";

/**
 * Restrained luminous monochrome orbital arc sweeping behind the workspace,
 * reproducing the atmospheric lighting of the Cifaker visual reference without
 * colored gradients, heavy animation libraries, or pointer interception.
 */
export const AmbientBackground: React.FC = () => {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden select-none"
    >
      <svg
        className="h-full w-full"
        viewBox="0 0 1440 900"
        preserveAspectRatio="xMidYMin slice"
        fill="none"
      >
        <defs>
          <radialGradient id="cifaker-ambient-halo" cx="50%" cy="18%" r="62%">
            <stop offset="0%" stopColor="white" stopOpacity="0.065" />
            <stop offset="48%" stopColor="white" stopOpacity="0.022" />
            <stop offset="100%" stopColor="white" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="cifaker-arc-stroke" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="white" stopOpacity="0.03" />
            <stop offset="22%" stopColor="white" stopOpacity="0.24" />
            <stop offset="52%" stopColor="white" stopOpacity="0.34" />
            <stop offset="80%" stopColor="white" stopOpacity="0.22" />
            <stop offset="100%" stopColor="white" stopOpacity="0.04" />
          </linearGradient>
          <filter id="cifaker-arc-blur" x="-15%" y="-15%" width="130%" height="130%">
            <feGaussianBlur stdDeviation="16" />
          </filter>
        </defs>

        {/* Soft overhead neutral atmospheric vignette */}
        <rect x="0" y="0" width="1440" height="900" fill="url(#cifaker-ambient-halo)" />

        {/* Soft glowing outer mist along the large circular arc */}
        <circle
          cx="720"
          cy="780"
          r="765"
          stroke="var(--arc-glow)"
          strokeWidth="26"
          filter="url(#cifaker-arc-blur)"
        />

        {/* Crisp luminous hairline monochrome orbital arc */}
        <circle
          cx="720"
          cy="780"
          r="765"
          stroke="url(#cifaker-arc-stroke)"
          strokeWidth="1.25"
        />

        {/* Subtle inner secondary atmospheric horizon */}
        <circle
          cx="720"
          cy="820"
          r="670"
          stroke="var(--arc-stroke)"
          strokeOpacity="0.22"
          strokeWidth="0.75"
        />
      </svg>
    </div>
  );
};
