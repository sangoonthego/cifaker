# Model Artifacts Registry (`webs/model_artifacts/`)

Trained model checkpoints are **never committed to Git**. Place exported inference checkpoints locally under `webs/model_artifacts/` or point `CIFAKER_ARTIFACTS_ROOT` in `webs/backend/.env` to a trusted read-only directory on your machine (for example, a synced copy of the Google Drive research checkpoints).

## Registering a Trained Checkpoint

1. Copy `manifest.example.json` to `manifest.json` (gitignored).
2. If starting from a full resumable training checkpoint (`last_checkpoint.pt`), export a clean weights-only inference file without modifying the original research artifact:
   ```powershell
   cd webs/backend
   .\.venv\Scripts\python.exe scripts/export_inference_weights.py --input D:\path\to\best_model.pt --output ..\model_artifacts\resnet50\b00\seed_42\best_model.pt --architecture resnet50
   ```
3. Audit artifacts and compute SHA-256 checksums:
   ```powershell
   .\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
   ```
4. Update `checkpoint_path` and `checkpoint_sha256` in `manifest.json`, then validate:
   ```powershell
   .\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
   ```
