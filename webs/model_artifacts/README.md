# Model Artifacts Registry (`webs/model_artifacts/`)

Trained model binaries (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.bin`) are **strictly ignored by Git** via `webs/.gitignore`. Lightweight JSON metadata (`config.json`, `metrics.json`, `checkpoint_receipt.json`, `training_summary.json`, and portable `manifest.json`) remain trackable for research reproducibility.

## Scalable Artifact Directory Convention

```text
webs/model_artifacts/
├── detector/
│   └── <architecture>/          # resnet50, mobilenetv3-large, densenet121, convnext-tiny
│       └── <experiment_id>/     # B00, B10, B01, B11
│           └── seed_<seed>/     # seed_42, seed_123, seed_2026
│               ├── best_model.pt
│               ├── config.json
│               ├── metrics.json
│               ├── checkpoint_receipt.json
│               └── training_summary.json
├── manifest.json
├── manifest.example.json
└── README.md
```

## Validating Registered Artifacts

```powershell
cd webs/backend
.\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
.\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
```
