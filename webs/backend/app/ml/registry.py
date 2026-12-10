"""Centralized model registry with safe artifact path resolution and integrity checks.

Never permits arbitrary filesystem paths supplied by API callers and never substitutes
random or ImageNet-only weights when trained research checkpoints are absent.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import (
    InvalidCheckpointError,
    MissingCheckpointError,
    UnknownModelError,
)
from app.core.logging import get_logger
from app.ml.adapters import ADAPTER_MAP, PreprocessSpec, get_adapter

logger = get_logger(__name__)


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class ModelRegistryEntry:
    """Resolved model entry combining static manifest metadata and verified disk availability."""

    model_id: str
    display_name: str
    architecture: str
    short_description: str
    experiment_id: str
    seed: int | None
    checkpoint_epoch: int | None
    checkpoint_rel_path: str | None
    checkpoint_resolved_path: Path | None
    config_rel_path: str | None
    metrics_rel_path: str | None
    expected_sha256: str | None
    actual_sha256: str | None
    file_size_bytes: int | None
    dataset_release: str
    preprocessing: PreprocessSpec
    label_mapping: dict[str, str]
    decision_threshold: float
    output_type: str
    calibrated: bool
    default_for_architecture: bool
    availability: str  # "available", "not_installed", "invalid_artifact", "unavailable"
    availability_reason: str | None
    contract_verified: bool
    training_strategy: str = ""
    is_default: bool = False
    calibration_available: bool = False
    frozen_temperature: float | None = None
    calibration_source: str | None = None
    research_metadata: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_available_for_real_inference(self) -> bool:
        return self.availability == "available" and self.checkpoint_resolved_path is not None


class ModelRegistry:
    """Loads and validates configured model entries from a trusted manifest."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._entries: dict[str, ModelRegistryEntry] = {}
        self._manifest_source: str = "unloaded"
        self._default_model_id: str | None = None
        self.reload()

    @property
    def manifest_source(self) -> str:
        return self._manifest_source

    @property
    def default_model_id(self) -> str | None:
        return self._default_model_id

    def reload(self) -> None:
        """Load manifest entries and audit each artifact's availability safely."""
        self._entries.clear()
        self._default_model_id = None
        manifest_path = self._settings.resolved_manifest_path
        fallback_path = self._settings.resolved_fallback_manifest_path

        if manifest_path.is_file():
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._manifest_source = manifest_path.name
            is_example_fallback = False
        elif fallback_path.is_file():
            raw = json.loads(fallback_path.read_text(encoding="utf-8"))
            self._manifest_source = f"{fallback_path.name} (fallback; no manifest.json configured)"
            is_example_fallback = True
        else:
            raw = {"models": []}
            self._manifest_source = "empty"
            is_example_fallback = True

        artifacts_root = self._settings.resolved_artifacts_root
        manifest_default = raw.get("default_model_id")
        if isinstance(manifest_default, str) and manifest_default.strip():
            self._default_model_id = manifest_default.strip()

        for item in raw.get("models", []):
            entry = self._build_entry(item, artifacts_root, is_example_fallback)
            self._entries[entry.model_id] = entry
            if self._default_model_id is None and entry.is_default:
                self._default_model_id = entry.model_id

        if self._default_model_id is None and self._entries:
            # Backward-compatible fallback only when manifest specifies no default at all
            arch_defaults = [e.model_id for e in self._entries.values() if e.default_for_architecture]
            self._default_model_id = arch_defaults[0] if arch_defaults else next(iter(self._entries))

        logger.info(
            "Model registry loaded %d entries from %s (%d available for real inference, default=%s, demo_mode=%s)",
            len(self._entries),
            self._manifest_source,
            sum(1 for e in self._entries.values() if e.is_available_for_real_inference),
            self._default_model_id,
            self._settings.demo_mode,
        )

    def _build_entry(
        self,
        item: dict[str, Any],
        artifacts_root: Path,
        is_example_fallback: bool,
    ) -> ModelRegistryEntry:
        model_id = str(item["model_id"]).strip()
        architecture = str(item["architecture"]).strip().lower()
        if architecture not in ADAPTER_MAP:
            return ModelRegistryEntry(
                model_id=model_id,
                display_name=str(item.get("display_name", model_id)),
                architecture=architecture,
                short_description=str(item.get("short_description", "")),
                experiment_id=str(item.get("experiment_id", "B00")),
                seed=item.get("seed"),
                checkpoint_epoch=item.get("checkpoint_epoch"),
                checkpoint_rel_path=item.get("checkpoint_path"),
                checkpoint_resolved_path=None,
                config_rel_path=None,
                metrics_rel_path=None,
                expected_sha256=item.get("checkpoint_sha256"),
                actual_sha256=None,
                file_size_bytes=None,
                dataset_release=str(item.get("dataset_release", "genimage-120k-v1")),
                preprocessing=PreprocessSpec(verified=False),
                label_mapping=dict(item.get("label_mapping", {"0": "REAL", "1": "FAKE"})),
                decision_threshold=float(item.get("decision_threshold", 0.5)),
                output_type=str(item.get("output_type", "binary_logit")),
                calibrated=bool(item.get("calibrated", False)),
                default_for_architecture=bool(item.get("default_for_architecture", False)),
                availability="invalid_artifact",
                availability_reason=f"Unsupported architecture '{architecture}'.",
                contract_verified=False,
                notes=str(item.get("notes", "")),
            )

        adapter = get_adapter(architecture)
        default_prep = adapter.default_preprocessing()
        prep_raw = item.get("preprocessing") or {}
        input_size_raw = item.get("input_size") or list(default_prep.input_size)
        preprocessing = PreprocessSpec(
            input_size=(int(input_size_raw[0]), int(input_size_raw[1])),
            mode=str(prep_raw.get("mode", default_prep.mode)),
            resize_strategy=str(prep_raw.get("resize_strategy", default_prep.resize_strategy)),
            interpolation=str(prep_raw.get("interpolation", default_prep.interpolation)),
            antialias=bool(prep_raw.get("antialias", default_prep.antialias)),
            mean=tuple(float(x) for x in prep_raw.get("mean", default_prep.mean)),  # type: ignore[arg-type]
            std=tuple(float(x) for x in prep_raw.get("std", default_prep.std)),  # type: ignore[arg-type]
            verified=bool(prep_raw.get("verified", default_prep.verified)),
        )

        raw_ckpt = item.get("checkpoint_path")
        expected_sha = item.get("checkpoint_sha256")
        resolved_path: Path | None = None
        actual_sha: str | None = None
        file_size: int | None = None
        availability = "not_installed"
        reason: str | None = None

        if not raw_ckpt:
            availability = "not_installed"
            reason = (
                "No trained checkpoint registered for this architecture yet. "
                "Register a verified checkpoint in webs/model_artifacts/manifest.json."
            )
        else:
            candidate = Path(str(raw_ckpt))
            if not candidate.is_absolute():
                candidate = (artifacts_root / candidate).resolve()
            else:
                candidate = candidate.resolve()

            # Restrict artifact reads to trusted artifacts root to prevent path traversal
            root_resolved = artifacts_root.resolve()
            if not candidate.is_relative_to(root_resolved):
                availability = "invalid_artifact"
                reason = "Configured checkpoint path lies outside trusted CIFAKER_ARTIFACTS_ROOT."
            elif not candidate.is_file():
                availability = "not_installed"
                if is_example_fallback:
                    reason = (
                        "Checkpoint artifact not installed locally. Copy manifest.example.json to "
                        "manifest.json and place the verified checkpoint under CIFAKER_ARTIFACTS_ROOT."
                    )
                else:
                    reason = (
                        "Registered checkpoint file is not present under CIFAKER_ARTIFACTS_ROOT."
                    )
            else:
                resolved_path = candidate
                file_size = candidate.stat().st_size
                if file_size == 0:
                    availability = "invalid_artifact"
                    reason = "Checkpoint file is empty (0 bytes)."
                else:
                    actual_sha = compute_sha256(candidate)
                    if expected_sha and actual_sha.lower() != str(expected_sha).strip().lower():
                        availability = "invalid_artifact"
                        reason = "Checkpoint SHA-256 checksum does not match manifest."
                    else:
                        availability = "available"
                        reason = None

        def _resolve_optional_metadata_rel_path(raw_meta_path: Any) -> str | None:
            if not raw_meta_path:
                return None
            rel_str = str(raw_meta_path).strip().replace("\\", "/")
            cand = Path(rel_str)
            resolved = (
                (artifacts_root / cand).resolve() if not cand.is_absolute() else cand.resolve()
            )
            if not resolved.is_relative_to(artifacts_root.resolve()) or not resolved.is_file():
                return None
            return rel_str

        config_rel_path = _resolve_optional_metadata_rel_path(item.get("config_path"))
        metrics_rel_path = _resolve_optional_metadata_rel_path(item.get("metrics_path"))

        raw_temp = item.get("frozen_temperature")
        frozen_temp: float | None = None
        if raw_temp is not None:
            try:
                parsed_temp = float(raw_temp)
                if math.isfinite(parsed_temp) and parsed_temp > 0.0:
                    frozen_temp = parsed_temp
            except (TypeError, ValueError):
                frozen_temp = None

        calibration_available = bool(
            item.get("calibration_available", frozen_temp is not None)
            and frozen_temp is not None
        )
        calibration_source = (
            str(item["calibration_source"]) if item.get("calibration_source") else None
        )
        research_meta = (
            dict(item["research_metadata"])
            if isinstance(item.get("research_metadata"), dict)
            else {}
        )

        return ModelRegistryEntry(
            model_id=model_id,
            display_name=str(item.get("display_name", adapter.display_name)),
            architecture=architecture,
            short_description=str(item.get("short_description", adapter.short_description)),
            experiment_id=str(item.get("experiment_id", "B00")),
            seed=int(item["seed"]) if item.get("seed") is not None else None,
            checkpoint_epoch=(
                int(item["checkpoint_epoch"]) if item.get("checkpoint_epoch") is not None else None
            ),
            checkpoint_rel_path=str(raw_ckpt) if raw_ckpt else None,
            checkpoint_resolved_path=resolved_path,
            config_rel_path=config_rel_path,
            metrics_rel_path=metrics_rel_path,
            expected_sha256=str(expected_sha) if expected_sha else None,
            actual_sha256=actual_sha,
            file_size_bytes=file_size,
            dataset_release=str(item.get("dataset_release", "genimage-120k-v1")),
            preprocessing=preprocessing,
            label_mapping=dict(item.get("label_mapping", {"0": "REAL", "1": "FAKE"})),
            decision_threshold=float(item.get("decision_threshold", 0.5)),
            output_type=str(item.get("output_type", "binary_logit")),
            calibrated=bool(item.get("calibrated", False)),
            default_for_architecture=bool(item.get("default_for_architecture", False)),
            availability=availability,
            availability_reason=reason,
            contract_verified=bool(adapter.contract_verified and preprocessing.verified),
            training_strategy=str(item.get("training_strategy", "")),
            is_default=bool(item.get("is_default", False)),
            calibration_available=calibration_available,
            frozen_temperature=frozen_temp,
            calibration_source=calibration_source,
            research_metadata=research_meta,
            notes=str(item.get("notes", adapter.integration_notes)),
        )

    def resolve_model_id(self, requested_model_id: str | None) -> str:
        """Return requested model_id or the configured default without silently substituting B00."""
        if requested_model_id and requested_model_id.strip():
            return requested_model_id.strip()
        if self._default_model_id:
            return self._default_model_id
        raise UnknownModelError("No default model is configured in the model registry.")

    def list_models(self) -> list[ModelRegistryEntry]:
        return list(self._entries.values())

    def get_model(self, model_id: str) -> ModelRegistryEntry:
        entry = self._entries.get(model_id)
        if entry is None:
            raise UnknownModelError(f"Model '{model_id}' is not registered.")
        return entry

    def ensure_runnable(self, model_id: str, *, allow_demo: bool = False) -> ModelRegistryEntry:
        """Resolve model entry and verify it can be executed safely."""
        entry = self.get_model(model_id)
        if allow_demo and self._settings.demo_mode:
            return entry
        if entry.availability == "not_installed":
            raise MissingCheckpointError(
                entry.availability_reason
                or f"Checkpoint for model '{model_id}' is not installed locally."
            )
        if entry.availability != "available" or entry.checkpoint_resolved_path is None:
            raise InvalidCheckpointError(
                entry.availability_reason
                or f"Checkpoint artifact for model '{model_id}' is invalid or unavailable."
            )
        return entry
