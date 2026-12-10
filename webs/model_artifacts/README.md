# Model Artifacts Registry (`webs/model_artifacts/`)

Trained model binaries (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.bin`) are **strictly ignored by Git** via `webs/.gitignore`. Lightweight JSON metadata (`config.json`, `metrics.json`, `checkpoint_receipt.json`, `training_summary.json`, and portable `manifest.json`) remain trackable for research reproducibility.

## Scalable Artifact Directory Convention

```text
webs/model_artifacts/
├── detector/
│   └── <architecture>/          # resnet50, mobilenetv3-large, densenet121, convnext-tiny
│       └── <experiment_id>/     # B00, B10, B01, B11, B11-FT, B11-LS-FT
│           └── seed_<seed>/     # seed_42, seed_123, seed_2026
│               ├── best_model.pt (or <experiment_id>.pt)
│               ├── config.json
│               ├── metrics.json
│               ├── checkpoint_receipt.json
│               └── training_summary.json
├── manifest.json
├── manifest.example.json
└── README.md
```

## Registered Seed 42 ResNet50 Models

Default demonstration model: `resnet50-b11-ls-ft-seed42` (Raw mode `T=1.0`, threshold `0.50`, CPU FP32). All six configurations (`B00`, `B10`, `B01`, `B11`, `B11-FT`, `B11-LS-FT`) also carry verified Dev-fitted frozen temperatures from `seed42_evaluation_freeze.json` for optional calibrated inference.

## Validating Registered Artifacts

```powershell
cd webs/backend
.\.venv\Scripts\python.exe scripts/audit_checkpoints.py --manifest ..\model_artifacts\manifest.json
.\.venv\Scripts\python.exe scripts/validate_models.py --manifest ..\model_artifacts\manifest.json
```
