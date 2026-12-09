# Cifaker / ProofLens — Validation Report

Date: 2026-12-09  
Environment: Windows (Python 3.11.15, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, Node v26.13.0, npm 11.20.0, Chrome headless via Playwright)

---

## 1. Automated Command Validation Summary

| Scope | Command | Status | Summary |
|---|---|---|---|
| Backend DB Migration | `alembic upgrade head` | **PASS** | Applied `0001_initial_schema` to SQLite cleanly |
| Backend Bytecode | `python -m compileall -q app scripts` | **PASS** | Exit code 0 |
| Backend Lint | `ruff check app scripts tests` | **PASS** | `All checks passed!` |
| Backend Format | `ruff format --check app scripts tests` | **PASS** | `48 files already formatted` |
| Backend Unit & API Suite (Fixture Checkpoints) | `python -m pytest -v` | **PASS** | `8 passed in 18.29s` (0 failed) |
| Checkpoint Audit (Default Local Repo) | `python scripts/audit_checkpoints.py` | **PASS** | Honestly reported `0/6` checkpoints installed locally (fallback `manifest.example.json`) |
| Model Validation (Default Local Repo) | `python scripts/validate_models.py` | **PASS** | Honestly reported `validated_count: 0`, `SKIPPED_UNAVAILABLE` for all 6 entries |
| Frontend Typecheck | `npm run typecheck` | **PASS** | `tsc --noEmit` — 0 errors |
| Frontend Lint | `npm run lint` | **PASS** | `eslint src tests e2e` — 0 errors, 0 warnings |
| Frontend Unit Suite | `npm run test` | **PASS** | Vitest `1 passed` (0 warnings; verified unmodified file bytes, stale invalidation, availability, cross-route state) |
| Frontend Production Build | `npm run build` | **PASS** | Vite built `dist/` cleanly with bundled Instrument Serif, Geist, and Geist Mono fonts |
| End-to-End Suite (Fixture Checkpoint Backend) | `npm run test:e2e` | **PASS** | Playwright `1 passed (8.1s)` across Analyze, Compare, Robustness, Research, and SQLite persistence |
| Multi-Viewport Visual Capture | `node e2e/visual-capture.mjs` | **PASS** | 9 screenshots captured; `horizontalOverflow=false` across all 5 viewports |
| Real Trained-Checkpoint Parity | `python scripts/verify_prediction_parity.py ...` | **NOT RUN (BLOCKED)** | Trained ResNet50 B00 `best_model.pt` files live externally on Google Drive and are not present in this local checkout |

---

## 2. Visual Verification Artifacts (`webs/docs/screenshots/`)

- `analyze-empty-1440x900.png` — Empty dropzone + sample gallery + honest `No image selected` state
- `analyze-desktop-1440x900.png` — Primary desktop reference layout (4:3 preview, staggered two-column hierarchy, luminous CTA, result bar)
- `analyze-desktop-1536x960.png` — High-DPI laptop viewport verification
- `analyze-desktop-1920x1080.png` — Full HD desktop verification
- `analyze-tablet-834x1194.png` — Responsive tablet layout verification (`horizontalOverflow=false`)
- `analyze-mobile-390x844.png` — Mobile single-column layout (`Input -> Model -> Analyze -> Result`, zero horizontal overflow, single-line metrics)
- `compare-1440x900.png` — Multi-model comparison with honest unavailable states for unregistered architectures
- `robustness-1440x900.png` — Side-by-side Original vs. M2 JPEG Q75 comparison with sensitivity bar chart
- `research-1440x900.png` — Verified M1.3/M2 Dev-only benchmarks and locked Seen/Unseen Test disclosures

---

## 3. Fixture vs. Real Trained Checkpoint Separation

- All automated pytest and Playwright E2E checks used **deterministic synthetic fixture weights** (`webs/runtime/cache/e2e_fixture/`, gitignored) formatted in the exact verified `best_model.pt` and plain `state_dict` schemas.
- **No trained research checkpoints exist in this local checkout.** Real trained-checkpoint parity (`verify_prediction_parity.py`) must be executed once `resnet50/b00/seed_{42,123,2026}/best_model.pt` are downloaded from Google Drive and registered in `webs/model_artifacts/manifest.json`.
