# Cifaker / ProofLens — Full-Stack Research Application (`webs/`)

**Cifaker** is the full-stack research web application for the **ProofLens** AI-generated image detection project (`genimage-120k-v1`). It connects a monochrome React/TypeScript workspace to a layered FastAPI + PyTorch inference engine with SQLite result provenance persistence.

> **Important Scientific Notice:** Predictions are uncalibrated model scores, not proof of image origin. Independent Seen-Test and Unseen-Test splits remain strictly locked and are never accessed by this application.

---

## Architecture Overview

- **Frontend (`webs/frontend/`):** React 19, Vite, TypeScript (strict), React Router, Tailwind CSS v4, CSS custom-property design tokens, TanStack Query, Zustand, Lucide React, Recharts, bundled `@fontsource/instrument-serif`, `@fontsource/geist`, and `@fontsource/geist-mono`.
- **Backend (`webs/backend/`):** Python 3.11, FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2, Alembic migrations, SQLite (PostgreSQL-portable schema), PyTorch, torchvision, Pillow, NumPy.
- **Model Artifacts (`webs/model_artifacts/`):** Centralized manifest registry (`manifest.json`, gitignored) and trusted read-only artifact root. Raw checkpoint binaries are never committed to Git.
- **Runtime (`webs/runtime/`):** Local SQLite database (`runtime/database/cifaker.db`) and temporary caches (gitignored). Uploaded raw image bytes are **not** persisted by default.

---

## Quick Start

### 1. Backend Setup (FastAPI + PyTorch)

#### Windows PowerShell
```powershell
cd webs/backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
Copy-Item .env.example .env
alembic upgrade head
```

#### Linux / macOS
```bash
cd webs/backend
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
cp .env.example .env
alembic upgrade head
```

### 2. Register Trained Model Checkpoints

Trained checkpoints live outside Git (for example, on the ProofLens Google Drive workspace). To enable real inference locally:

1. Copy `webs/model_artifacts/manifest.example.json` to `webs/model_artifacts/manifest.json`.
2. Export a clean weights-only artifact from a trusted checkpoint without modifying the original file:
   ```powershell
   cd webs/backend
   .\.venv\Scripts\python.exe scripts/export_inference_weights.py `
     --input D:\path\to\resnet50_seed42\best_model.pt `
     --output ..\model_artifacts\resnet50\b00\seed_42\best_model.pt `
     --architecture resnet50
   ```
3. Audit artifacts and copy the verified `sha256` into `manifest.json`:
   ```powershell
   .\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
   .\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
   ```

> **Opt-in Demo Mode:** If trained checkpoints are not installed locally, the default server mode reports unavailable checkpoints honestly and disables inference. To preview the UI with clearly labeled synthetic fixture outputs (never persisted to SQLite), start the backend with `CIFAKER_DEMO_MODE=true`.

### 3. Run the Backend API (Localhost Single-User Default)

```powershell
cd webs/backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Frontend Setup & Development Server

```powershell
cd webs/frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173` (Vite proxies `/api` and `/health` automatically to `http://127.0.0.1:8000`).

---

## Validation Commands

### Backend
```powershell
cd webs/backend
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe -m compileall app scripts
.\.venv\Scripts\ruff.exe check app scripts tests
.\.venv\Scripts\ruff.exe format --check app scripts tests
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/audit_checkpoints.py
.\.venv\Scripts\python.exe scripts/validate_models.py
```

### Frontend
```powershell
cd webs/frontend
npm run typecheck
npm run lint
npm run test
npm run build
npm run test:e2e
```

---

## Documentation Index

- [Architecture](docs/architecture.md)
- [Design System](docs/design-system.md)
- [API Contract](docs/api-contract.md)
- [Model Integration Guide](docs/model-integration.md)
- [Validation Report](docs/validation-report.md)
