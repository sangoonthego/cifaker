# Cifaker / ProofLens — System Architecture

## 1. Change Boundary & Modular Monolith Design

All application code, configuration, tests, runtime SQLite storage, and documentation live strictly inside `webs/`. Paths outside `webs/` (`src/prooflens/`, `notebooks/`, `configs/`, `reports/`, `README.md`, `pyproject.toml`) remain read-only.

```mermaid
flowchart LR
    UI["React + Vite + TypeScript\n(Zustand session + TanStack Query)"] -->|"Multipart original bytes\n(never canvas-reencoded)"| API["FastAPI /api/v1\n(Validation & Pydantic schemas)"]
    API --> SVC["Services\n(Prediction, Comparison,\nRobustness, Analysis, Research)"]
    SVC --> ML["InferenceEngine\n(Bounded concurrency + LRU ModelCache\n+ Verified Adapters + M2 Operators)"]
    ML --> REG["ModelRegistry\n(manifest.json + SHA-256\n+ Trusted artifacts root)"]
    SVC --> REPO["AnalysisRepository\n(SQLAlchemy 2 + Alembic)"]
    REPO --> DB["SQLite\n(runtime/database/cifaker.db\nPostgreSQL-portable schema)"]
```

## 2. Frontend Architecture (`webs/frontend/src/`)

- **Client Session State (`stores/analysis-store.ts`):** Lightweight Zustand store retaining the original `File` object, object preview URL (revoked cleanly on replace), selected model ID, decision threshold, theme preference, and per-workflow snapshots across `/analyze`, `/compare`, and `/robustness`. Raw images are **never** written to `localStorage`.
- **Server State (`hooks/use-api.ts`):** TanStack Query handles `/health`, `/api/v1/models`, `/api/v1/analyses`, `/api/v1/research/*`, and inference mutations (`predict`, `compare`, `robustness`, `delete`).
- **Stale-Result & Concurrency Safety:** `AnalyzePage` tracks an `AbortController` and monotonically increasing request counter so changing the image, model, or threshold immediately cancels in-flight requests and prevents outdated responses from overwriting the active session.

## 3. Backend Architecture (`webs/backend/app/`)

- **`core/`:** Environment settings (`CIFAKER_` prefix), structured logging (zero raw-image logging), and typed domain exceptions mapped to safe public error JSON (never exposing internal paths or tracebacks).
- **`ml/`:**
  - `preprocessing.py`: Independent file-size, dimension, pixel-budget decompression-bomb guard, Pillow content format verification, SHA-256 of exact original bytes, and verified ResNet50 bilinear antialiased transform.
  - `transformations.py`: Exact M2 `INTERVENTION_PROTOCOL` operators (Pillow JPEG `subsampling=0, optimize=False, progressive=False` at Q95/Q75/Q50; Bilinear `round()` downscaling at 0.75×/0.50×/0.25×; optional explicitly labeled experimental combined mode).
  - `registry.py` & `loader.py`: Trusted-root path containment, SHA-256 verification, support for plain `state_dict`, `best_model.pt`, and `last_checkpoint.pt` layouts, `weights_only=True` preference, strict head shape validation, and bounded LRU model cache with per-model locks.
  - `inference_engine.py`: Worker-thread offloading via `anyio.to_thread.run_sync`, `BoundedSemaphore`, `model.eval()`, `torch.inference_mode()`, accurate CUDA sync timing, and strictly opt-in `CIFAKER_DEMO_MODE`.
- **`db/` & `repositories/`:** SQLAlchemy 2 entities (`AnalysisSession`, `PredictionResult`, `TransformationResult`) with cascading foreign keys, Alembic migration `0001_initial_schema`, and metadata-only privacy defaults.

## 4. Security & Privacy Posture

- Binds to `127.0.0.1` by default for trusted single-user research use.
- Strict CORS allowlist (`CIFAKER_CORS_ORIGINS`).
- API callers pass only registered `model_id` identifiers—never filesystem paths.
- Uploaded image bytes are processed in memory and discarded after inference unless explicitly configured otherwise.
