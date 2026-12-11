# Cifaker / ProofLens — Model Integration Guide

## 1. Unified Binary Classification Contract

All four ProofLens CNN architectures implement `BaseModelAdapter` (`webs/backend/app/ml/adapters/`) adhering to the repository contract in `src/prooflens/models/factory.py`:

- **Label Convention:** `0 = REAL`, `1 = FAKE`.
- **Forward Output:** Single raw binary logit of shape `(batch_size, 1)` (never apply sigmoid inside `forward()`).
- **Postprocessing:** `ai_score = sigmoid(logit)` applied exactly once; `real_score = 1.0 - ai_score`; `label = "FAKE" if ai_score >= threshold else "REAL"`.
- **Execution Safety:** `model.eval()`, `torch.inference_mode()`, lazy loading with bounded LRU `ModelCache`, per-model initialization locks, and never silently substituting random or ImageNet weights.

## 2. Architecture Contracts & Current Status

| Architecture | Adapter Class | Classifier Head | Verified Preprocessing | Current Local Status |
|---|---|---|---|---|
| `resnet50` | `ResNet50Adapter` | `fc: Linear(2048, 1)` (`23,510,081` params) | Verified from `SCRATCH_B00` `config.json` & B00 notebooks: RGB -> `Resize((224,224), BILINEAR, antialias=True)` -> `ToTensor()` -> ImageNet `Normalize` | Active default is `resnet50-scratch-b00-seed42` (`SCRATCH_B00`, trained from scratch, epoch `11/16`, raw uncalibrated `T=1.0`); six historical pretrained/ablated Seed 42 checkpoints (`B00`, `B10`, `B01`, `B11`, `B11-FT`, `B11-LS-FT`) remain installed for comparison and instant rollback. |
| `mobilenetv3_large` | `MobileNetV3LargeAdapter` | `classifier.3: Linear(1280, 1)` | Default 224×224 (`verified: false` until trained) | Adapter ready; awaiting trained research checkpoint & config. |
| `densenet121` | `DenseNet121Adapter` | `classifier: Linear(1024, 1)` | Default 224×224 (`verified: false` until trained) | Adapter ready; awaiting trained research checkpoint & config. |
| `convnext_tiny` | `ConvNeXtTinyAdapter` | `classifier.2: Linear(768, 1)` | Default 224×224 (`verified: false` until trained) | Adapter ready; awaiting trained research checkpoint & config. |

## 3. Supported Checkpoint Serialization Formats

The loader (`app/ml/loader.py`) inspects and supports all three verified ProofLens formats:
1. **Plain `state_dict`** *(recommended for production serving; loads strictly with `weights_only=True`)*.
2. **`best_model.pt` checkpoint dictionary** (`identity`, `epoch`, `dev_macro_f1`, `model_state_dict`, `decision_threshold`).
3. **Full resumable training checkpoint (`last_checkpoint.pt` / `previous_checkpoint.pt`)** — automatically selects `best_model_state_dict` over `model_state_dict` when present.

## 4. Onboarding a New Trained Model (No Frontend Code Changes Needed)

1. Export clean weights-only inference tensors without modifying your original research checkpoint:
   ```powershell
   cd webs/backend
   .\.venv\Scripts\python.exe scripts/export_inference_weights.py `
     --input D:\drive_copy\models\Resnet50\genimage-120k-v1\baseline\seed_42\best_model.pt `
     --output ..\model_artifacts\resnet50\b00\seed_42\best_model.pt `
     --architecture resnet50
   ```
2. Add or update the model entry in `webs/model_artifacts/manifest.json` with its relative `checkpoint_path`, `checkpoint_sha256`, `experiment_id`, `seed`, `checkpoint_epoch`, `decision_threshold`, and verified `preprocessing` spec.
3. Audit and validate:
   ```powershell
   .\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
   .\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
   ```
4. Verify numerical parity against archived Dev predictions (never locked test splits):
   ```powershell
   .\.venv\Scripts\python.exe scripts/verify_prediction_parity.py `
     --model-id resnet50-b00-seed42 `
     --reference-json path\to\dev_reference_predictions.json `
     --tolerance 1e-4
   ```
5. Restart Uvicorn — the new model automatically appears in `/api/v1/models` and the frontend Model Selector, Compare, and Robustness pages.
