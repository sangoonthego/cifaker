"""Verified research overview and benchmark service sourced from audited repository notebooks.

All numeric values below are strictly verified from executed development-split outputs in:
- notebooks/resnet-50/01_resnet50_baseline.ipynb
- notebooks/resnet-50/03_resnet50_multiseed.ipynb
- notebooks/resnet-50/04_resnet50_shortcut_analysis.ipynb

Seen-test and Unseen-test splits remain LOCKED and are never fabricated or unlocked.
"""

from __future__ import annotations

from app.core.config import Settings
from app.ml.registry import ModelRegistry
from app.schemas import ResearchBenchmarksResponse, ResearchOverviewResponse


class ResearchService:
    """Serves verified dataset, experiment, and development-split benchmark provenance."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self._settings = settings
        self._registry = registry

    def get_overview(self) -> ResearchOverviewResponse:
        models = self._registry.list_models()
        by_arch: dict[str, list[str]] = {}
        available_by_arch: dict[str, int] = {}
        for m in models:
            by_arch.setdefault(m.architecture, []).append(m.model_id)
            if m.is_available_for_real_inference:
                available_by_arch[m.architecture] = available_by_arch.get(m.architecture, 0) + 1

        return ResearchOverviewResponse(
            project_name="ProofLens",
            application_name="Cifaker",
            repository_url=self._settings.github_repo_url,
            dataset={
                "release_id": "genimage-120k-v1",
                "source_repository": "nebula/GenImage-arrow",
                "source_revision": "3f4b9f921a673be09a93b335ed728cea0c6ecf33",
                "sampling_plan_id": "plan_5f4143bb761cac8c",
                "total_images": 120000,
                "real_images": 60000,
                "fake_images": 60000,
                "splits": {
                    "train": {"total": 80000, "real": 40000, "fake": 40000, "status": "ACTIVE"},
                    "dev": {
                        "total": 10000,
                        "real": 5000,
                        "fake": 5000,
                        "status": "ACTIVE_DEV_ONLY",
                    },
                    "seen_test": {"total": 10000, "real": 5000, "fake": 5000, "status": "LOCKED"},
                    "unseen_test": {
                        "total": 20000,
                        "real": 10000,
                        "fake": 10000,
                        "status": "LOCKED",
                    },
                },
                "seen_generators": ["adm", "biggan", "glide", "sdv4", "sdv5", "vqdm"],
                "unseen_generators": ["midjourney", "wukong"],
                "label_convention": {"0": "REAL", "1": "FAKE"},
                "quality_status": "ACCEPTED_WITH_LIMITATIONS",
            },
            architectures=[
                {
                    "architecture": "resnet50",
                    "display_name": "ResNet50",
                    "classifier_head": "Linear(2048, 1)",
                    "parameters": 23510081,
                    "input_size": [224, 224],
                    "research_status": "M1_M2_DEV_VERIFIED",
                    "local_available_checkpoints": available_by_arch.get("resnet50", 0),
                    "registered_variants": by_arch.get("resnet50", []),
                    "notes": "Baseline B00 trained across seeds 42, 123, 2026 on Colab GPU; external checkpoints live on Drive workspace.",
                },
                {
                    "architecture": "mobilenetv3_large",
                    "display_name": "MobileNetV3-Large",
                    "classifier_head": "Linear(1280, 1)",
                    "parameters": None,
                    "input_size": [224, 224],
                    "research_status": "NOT_TRAINED_YET",
                    "local_available_checkpoints": available_by_arch.get("mobilenetv3_large", 0),
                    "registered_variants": by_arch.get("mobilenetv3_large", []),
                    "notes": "Adapter adheres to src/prooflens/models/factory.py contract; awaiting trained checkpoints.",
                },
                {
                    "architecture": "densenet121",
                    "display_name": "DenseNet121",
                    "classifier_head": "Linear(1024, 1)",
                    "parameters": None,
                    "input_size": [224, 224],
                    "research_status": "NOT_TRAINED_YET",
                    "local_available_checkpoints": available_by_arch.get("densenet121", 0),
                    "registered_variants": by_arch.get("densenet121", []),
                    "notes": "Adapter adheres to src/prooflens/models/factory.py contract; awaiting trained checkpoints.",
                },
                {
                    "architecture": "convnext_tiny",
                    "display_name": "ConvNeXt-Tiny",
                    "classifier_head": "Linear(768, 1)",
                    "parameters": None,
                    "input_size": [224, 224],
                    "research_status": "NOT_TRAINED_YET",
                    "local_available_checkpoints": available_by_arch.get("convnext_tiny", 0),
                    "registered_variants": by_arch.get("convnext_tiny", []),
                    "notes": "Adapter adheres to src/prooflens/models/factory.py contract; awaiting trained checkpoints.",
                },
            ],
            experiments=[
                {
                    "experiment_id": "B00",
                    "name": "Baseline (No Augmentation)",
                    "jpeg_augmentation": False,
                    "resolution_augmentation": False,
                    "seeds": [42, 123, 2026],
                    "status": "COMPLETED_DEV_EVALUATED",
                    "architecture": "ResNet50",
                    "selected_epochs": {"42": 22, "123": 12, "2026": 11},
                },
                {
                    "experiment_id": "B10",
                    "name": "JPEG Augmentation Only",
                    "jpeg_augmentation": True,
                    "resolution_augmentation": False,
                    "seeds": [42, 123, 2026],
                    "status": "PLANNED_PENDING_PREFLIGHT",
                    "architecture": "ResNet50",
                    "selected_epochs": {},
                },
                {
                    "experiment_id": "B01",
                    "name": "Resolution Augmentation Only",
                    "jpeg_augmentation": False,
                    "resolution_augmentation": True,
                    "seeds": [42, 123, 2026],
                    "status": "PLANNED_PENDING_PREFLIGHT",
                    "architecture": "ResNet50",
                    "selected_epochs": {},
                },
                {
                    "experiment_id": "B11",
                    "name": "Combined JPEG + Resolution Augmentation",
                    "jpeg_augmentation": True,
                    "resolution_augmentation": True,
                    "seeds": [42, 123, 2026],
                    "status": "PLANNED_PENDING_PREFLIGHT",
                    "architecture": "ResNet50",
                    "selected_epochs": {},
                },
            ],
            methodology=[
                "Original encoded bytes are preserved in immutable TAR shards and never silently re-encoded before model preprocessing.",
                "All four CNN architectures follow a unified single binary logit contract trained with BCEWithLogitsLoss (REAL = 0, FAKE = 1).",
                "ResNet50 B00 uses direct 224×224 bilinear antialiased resize with ImageNet normalization and frozen 0.50 decision threshold.",
                "M2 shortcut analysis applies deterministic Pillow JPEG re-encoding (subsampling=0, optimize=False, progressive=False) and bilinear native downsampling on Dev copies.",
                "Independent Seen Test (10,000) and Unseen Test (20,000) splits remain strictly locked until M5 final evaluation.",
            ],
            limitations=[
                "Severe JPEG/PNG class-format confounding exists in genimage-120k-v1 Train+Dev (45,000 REAL = JPEG vs. 0 FAKE = JPEG; format-only classifier achieves 100.00% Dev Macro F1).",
                "Frozen ResNet50 B00 exhibits sharp Dev Macro F1 degradation under JPEG re-encoding (-38.92 pp at Q50) and native downsampling (-48.92 pp at 0.25×).",
                "All reported metrics are Development-split diagnostics only and must NOT be interpreted as real-world deployment accuracy or unseen-generator generalization.",
                "Model scores are raw sigmoid outputs (uncalibrated; calibrated=false) and are not guaranteed real-world probabilities.",
                "M2 identified 316 Dev images in perceptual dHash<=4 candidate pairs (manual review pending; max exclusion sensitivity 0.5473 pp).",
            ],
            provenance_sources=[
                {
                    "artifact": "notebooks/resnet-50/01_resnet50_baseline.ipynb",
                    "scope": "ResNet50 B00 Seed 42 training, preprocessing, and checkpoint format contract",
                    "status": "VERIFIED_IN_REPO",
                },
                {
                    "artifact": "notebooks/resnet-50/03_resnet50_multiseed.ipynb",
                    "scope": "M1.3 ResNet50 B00 multi-seed (42, 123, 2026) Dev metrics (10,000 images)",
                    "status": "VERIFIED_IN_REPO",
                },
                {
                    "artifact": "notebooks/resnet-50/04_resnet50_shortcut_analysis.ipynb",
                    "scope": "M2 intervention protocol, JPEG/resolution sensitivity, and M3 factorial design",
                    "status": "VERIFIED_IN_REPO",
                },
            ],
        )

    def get_benchmarks(self) -> ResearchBenchmarksResponse:
        return ResearchBenchmarksResponse(
            dataset_release="genimage-120k-v1",
            evidence_scope="DEVELOPMENT_SPLIT_ONLY (10,000 images; 5,000 REAL / 5,000 FAKE; threshold = 0.50)",
            test_sets_status={
                "seen_test": "LOCKED — NOT EVALUATED (reserved for M5)",
                "unseen_test": "LOCKED — NOT EVALUATED (reserved for M5)",
            },
            resnet50_b00_multiseed_dev=[
                {
                    "model_id": "resnet50-b00-seed42",
                    "seed": 42,
                    "selected_epoch": 22,
                    "completed_epochs": 27,
                    "split": "dev",
                    "accuracy": 0.9951,
                    "macro_f1": 0.9951,
                    "auroc": 0.999826,
                    "average_precision": 0.999824,
                    "loss": 0.016309,
                    "fp": 30,
                    "fn": 19,
                    "total_errors": 49,
                    "calibrated": False,
                    "provenance": "notebooks/resnet-50/03_resnet50_multiseed.ipynb (Cell 6)",
                },
                {
                    "model_id": "resnet50-b00-seed123",
                    "seed": 123,
                    "selected_epoch": 12,
                    "completed_epochs": 17,
                    "split": "dev",
                    "accuracy": 0.9948,
                    "macro_f1": 0.9948,
                    "auroc": 0.999849,
                    "average_precision": 0.999848,
                    "loss": 0.015711,
                    "fp": 33,
                    "fn": 19,
                    "total_errors": 52,
                    "calibrated": False,
                    "provenance": "notebooks/resnet-50/03_resnet50_multiseed.ipynb (Cell 6)",
                },
                {
                    "model_id": "resnet50-b00-seed2026",
                    "seed": 2026,
                    "selected_epoch": 11,
                    "completed_epochs": 16,
                    "split": "dev",
                    "accuracy": 0.9944,
                    "macro_f1": 0.9944,
                    "auroc": 0.999881,
                    "average_precision": 0.999882,
                    "loss": 0.014923,
                    "fp": 36,
                    "fn": 20,
                    "total_errors": 56,
                    "calibrated": False,
                    "provenance": "notebooks/resnet-50/03_resnet50_multiseed.ipynb (Cell 6)",
                },
            ],
            resnet50_b00_dev_summary={
                "split": "dev",
                "seeds": [42, 123, 2026],
                "threshold": 0.5,
                "macro_f1_mean": 0.994767,
                "auroc_mean": 0.999852,
                "fpr_mean": 0.0066,
                "fnr_mean": 0.003867,
                "provenance": "notebooks/resnet-50/04_resnet50_shortcut_analysis.ipynb (Cell 8)",
            },
            m2_intervention_dev=[
                {
                    "condition_id": "C00",
                    "condition": "Clean",
                    "family": "clean",
                    "macro_f1_mean": 0.994767,
                    "delta_macro_f1_pp": 0.0,
                    "ci_95_low_pp": 0.0,
                    "ci_95_high_pp": 0.0,
                    "auroc_mean": 0.999852,
                    "fpr_mean": 0.0066,
                    "fnr_mean": 0.003867,
                },
                {
                    "condition_id": "J01",
                    "condition": "JPEG Q95",
                    "family": "jpeg",
                    "macro_f1_mean": 0.935882,
                    "delta_macro_f1_pp": -5.888417,
                    "ci_95_low_pp": -6.213127,
                    "ci_95_high_pp": -5.547744,
                    "auroc_mean": 0.990903,
                    "fpr_mean": 0.0054,
                    "fnr_mean": 0.122267,
                },
                {
                    "condition_id": "J02",
                    "condition": "JPEG Q75",
                    "family": "jpeg",
                    "macro_f1_mean": 0.738186,
                    "delta_macro_f1_pp": -25.658088,
                    "ci_95_low_pp": -26.203072,
                    "ci_95_high_pp": -25.146069,
                    "auroc_mean": 0.890844,
                    "fpr_mean": 0.0036,
                    "fnr_mean": 0.488467,
                },
                {
                    "condition_id": "J03",
                    "condition": "JPEG Q50",
                    "family": "jpeg",
                    "macro_f1_mean": 0.605586,
                    "delta_macro_f1_pp": -38.918108,
                    "ci_95_low_pp": -39.592155,
                    "ci_95_high_pp": -38.241639,
                    "auroc_mean": 0.79495,
                    "fpr_mean": 0.0022,
                    "fnr_mean": 0.691333,
                },
                {
                    "condition_id": "R01",
                    "condition": "Resolution 0.75×",
                    "family": "resolution",
                    "macro_f1_mean": 0.979432,
                    "delta_macro_f1_pp": -1.533502,
                    "ci_95_low_pp": -1.733714,
                    "ci_95_high_pp": -1.350025,
                    "auroc_mean": 0.998258,
                    "fpr_mean": 0.0296,
                    "fnr_mean": 0.011533,
                },
                {
                    "condition_id": "R02",
                    "condition": "Resolution 0.50×",
                    "family": "resolution",
                    "macro_f1_mean": 0.905446,
                    "delta_macro_f1_pp": -8.93203,
                    "ci_95_low_pp": -9.366742,
                    "ci_95_high_pp": -8.517914,
                    "auroc_mean": 0.96825,
                    "fpr_mean": 0.107,
                    "fnr_mean": 0.082067,
                },
                {
                    "condition_id": "R03",
                    "condition": "Resolution 0.25×",
                    "family": "resolution",
                    "macro_f1_mean": 0.505585,
                    "delta_macro_f1_pp": -48.918144,
                    "ci_95_low_pp": -49.719457,
                    "ci_95_high_pp": -48.178078,
                    "auroc_mean": 0.605457,
                    "fpr_mean": 0.6414,
                    "fnr_mean": 0.3208,
                },
            ],
            m2_metadata_predictability_dev=[
                {
                    "baseline": "Format-only metadata classifier",
                    "macro_f1": 1.0,
                    "note": "Reflects 100% JPEG (REAL) vs. PNG (FAKE) class-format confounding in Train+Dev.",
                },
                {
                    "baseline": "Numerical metadata classifier",
                    "macro_f1": 0.9975,
                    "note": "Image dimensions and file-size statistics alone separate classes on Dev.",
                },
                {
                    "baseline": "Square-aspect-only classifier",
                    "macro_f1": 0.982294,
                    "note": "Most AI-generated samples share square dimensions compared to natural photos.",
                },
            ],
            other_architectures_status=[
                {
                    "architecture": "MobileNetV3-Large",
                    "dev_metrics": None,
                    "seen_test_metrics": None,
                    "unseen_test_metrics": None,
                    "status": "UNAVAILABLE — No trained checkpoints or evaluation artifacts in repository.",
                },
                {
                    "architecture": "DenseNet121",
                    "dev_metrics": None,
                    "seen_test_metrics": None,
                    "unseen_test_metrics": None,
                    "status": "UNAVAILABLE — No trained checkpoints or evaluation artifacts in repository.",
                },
                {
                    "architecture": "ConvNeXt-Tiny",
                    "dev_metrics": None,
                    "seen_test_metrics": None,
                    "unseen_test_metrics": None,
                    "status": "UNAVAILABLE — No trained checkpoints or evaluation artifacts in repository.",
                },
            ],
            scientific_cautions=[
                "Dev was also used for B00 checkpoint epoch selection; high clean Dev Macro F1 (99.48%) is affected by dataset format/resolution shortcuts.",
                "Seen Test and Unseen Test metrics are deliberately omitted because both splits are locked.",
                "B10, B01, and B11 augmentation ablation models have not been trained yet (status: PENDING_PREFLIGHT).",
            ],
        )
