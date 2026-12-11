# Model Artifacts Registry (`webs/model_artifacts/`)

Trained model binaries (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.bin`) are **strictly ignored by Git** via `webs/.gitignore`. Lightweight JSON metadata (`config.json`, `metrics.json`, `checkpoint_receipt.json`, `training_summary.json`, and portable `manifest.json`) remain trackable for research reproducibility.

## Scalable Artifact Directory Convention

```text
webs/model_artifacts/
├── detector/
│   └── <architecture>/          # resnet50, mobilenetv3-large, densenet121, convnext-tiny
│       └── <experiment_id>/     # SCRATCH_B00, B00, B10, B01, B11, B11-FT, B11-LS-FT
│           └── seed_<seed>/     # seed_42, seed_123, seed_2026
│               ├── best_model.pt (or <experiment_id>.pt)
│               ├── config.json
│               ├── metrics.json
│               ├── generalization_metrics.json
│               ├── training_history.csv
│               ├── checkpoint_receipt.json
│               └── training_summary.json
├── manifest.json
├── manifest.example.json
└── README.md
```

## Registered Seed 42 ResNet50 Models

Default ResNet50 model: `resnet50-scratch-b00-seed42` (`SCRATCH_B00`, trained from scratch with `weights=None`, Seed 42, best epoch `11/16`, Raw uncalibrated mode `T=1.0`, threshold `0.50`, SHA-256 `50359944ec03c84313627cfe0e114f5b7ac7e502826c8b7354c85ea9463d2e90`). All six historical pretrained/ablated configurations (`B00`, `B10`, `B01`, `B11`, `B11-FT`, `B11-LS-FT`) remain installed locally and selectable for comparison or instant rollback by changing `default_model_id` in `manifest.json`.

## Validating Registered Artifacts

```powershell
cd webs/backend
.\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
.\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
```
