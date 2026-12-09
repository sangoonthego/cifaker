# Cifaker — Design System ("Refined Monochrome Intelligence")

## 1. Visual Philosophy

Cifaker uses a restrained neutral charcoal workspace inspired by minimal scientific tools and monochrome editorial design. The uploaded image and demonstration photography provide the sole source of color; all chrome, controls, indicators, and charts remain strictly achromatic (zero gold, amber, blue, or purple brand accents).

## 2. Foundation Tokens (`src/styles/tokens.css`)

| Token | Default Dark Value | Optional Light Monochrome Value | Usage |
|---|---|---|---|
| `--background-deep` | `#0d0d0d` | `#ececeb` | Deep canvas edge |
| `--background` | `#141414` | `#f4f4f3` | Primary canvas glow |
| `--surface` | `#1c1c1c` | `#ffffff` | Base panel fill |
| `--surface-elevated` | `#242424` | `#f3f3f2` | Active nav pill, secondary buttons |
| `--surface-hover` | `#2d2d2d` | `#e9e9e7` | Control hover state |
| `--border` | `#333333` | `#d6d6d4` | Panel & pill outlines |
| `--border-highlight` | `#505050` | `#a8a8a4` | Hover & notice borders |
| `--border-active` | `#c4c4c4` | `#262626` | Selected model card & focus ring |
| `--text-primary` | `#f2f2f2` | `#141414` | Headings, score numerals, selected titles |
| `--text-body` | `#d4d4d4` | `#2e2e2e` | Primary body copy |
| `--text-secondary` | `#a3a3a3` | `#595959` | Subtitles, inactive navigation |
| `--text-muted` | `#858585` | `#737373` | Captions, disclaimers, technical labels |

## 3. Typography (Self-Hosted Offline Font Bundles)

- **Editorial Serif:** `Instrument Serif` (400 regular & italic via `@fontsource/instrument-serif`) for the `Cifaker` / *`ProofLens`* wordmark, main `Look beyond the pixels.` headline (44–54px), and classification verdicts (`Likely AI-generated` / `Likely real`).
- **UI Sans:** `Geist` (`@fontsource/geist`) for navigation, controls, panel headers, and readable body prose.
- **Technical Mono:** `Geist Mono` (`@fontsource/geist-mono`, `tabular-nums`) for dimensions, bytes, model IDs, seeds, thresholds, and latency values.

## 4. Materiality & Ambient Lighting

- **Panels (`.surface-panel`):** Subtle vertical charcoal gradient (`#242424 -> #191919`), `16px` radius, `1px` hairline border, subtle top inset highlight (`rgba(255, 255, 255, 0.055)`), and soft shadow.
- **Primary Action (`.btn-primary-luminous`):** Reserved strictly for the primary CTA (`Analyze image`), using a bright neutral gradient (`#ffffff -> #dcdcdc`) with dark `#141414` ink.
- **Ambient Orbital Arc (`AmbientBackground.tsx`):** Non-interactive pure SVG monochrome arc with soft radial halo behind the workspace, respecting `prefers-reduced-motion`.

## 5. Accessibility

- Semantic landmarks (`header`, `nav`, `main`, `section`), keyboard-focusable controls with visible monochrome focus outlines, `role="radiogroup"` / `role="radio"` with `aria-checked`, `role="meter"` for AI score visualization, `aria-live="polite"` result announcements, and explicit text labels alongside visual selection states.
