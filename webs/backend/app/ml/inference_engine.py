"""Inference execution engine with bounded concurrency, accurate timings, and opt-in demo mode."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass

import anyio
import torch
from PIL import Image

from app.core.config import Settings
from app.core.exceptions import (
    InferenceExecutionError,
    InvalidParameterError,
)
from app.ml.adapters import get_adapter
from app.ml.loader import ModelCache
from app.ml.preprocessing import preprocess_image
from app.ml.registry import ModelRegistry, ModelRegistryEntry


@dataclass(frozen=True)
class InferenceExecutionResult:
    """Measured inference result with full execution breakdown and provenance."""

    entry: ModelRegistryEntry
    raw_logit: float | None
    ai_score: float
    real_score: float
    predicted_class_score: float
    label: str
    threshold: float
    threshold_is_custom: bool
    device: str
    input_size: tuple[int, int]
    model_load_time_ms: float
    preprocess_time_ms: float
    inference_time_ms: float
    total_time_ms: float
    cache_hit: bool
    is_demo: bool
    inference_mode: str = "raw"
    temperature: float = 1.0
    calibrated: bool = False
    raw_ai_score: float | None = None
    raw_real_score: float | None = None
    threshold_space: str = "raw_probability"


class InferenceEngine:
    """Thread-safe inference engine supporting CPU baseline, CUDA when available, and bounded load."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._cache = ModelCache(capacity=settings.model_cache_capacity)
        self._semaphore = threading.BoundedSemaphore(value=settings.max_concurrent_inferences)
        self._device = self._resolve_device(settings.device)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def cache(self) -> ModelCache:
        return self._cache

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @staticmethod
    def _resolve_device(configured: str) -> torch.device:
        norm = configured.strip().lower()
        if norm == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if norm.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(norm)

    def _validate_threshold(
        self,
        entry: ModelRegistryEntry,
        threshold_override: float | None,
    ) -> tuple[float, bool]:
        if threshold_override is None:
            return entry.decision_threshold, False
        if not math.isfinite(threshold_override) or not (0.0 <= threshold_override <= 1.0):
            raise InvalidParameterError("Decision threshold must be a finite number in [0.0, 1.0].")
        is_custom = abs(threshold_override - entry.decision_threshold) > 1e-9
        return float(threshold_override), is_custom

    def _resolve_inference_mode(
        self,
        entry: ModelRegistryEntry,
        inference_mode: str | None,
    ) -> tuple[str, float, bool, str]:
        mode = (inference_mode or "raw").strip().lower()
        if mode not in {"raw", "calibrated"}:
            raise InvalidParameterError(
                f"Unsupported inference_mode '{inference_mode}'. Expected 'raw' or 'calibrated'."
            )
        if mode == "raw":
            return "raw", 1.0, False, "raw_probability"
        if (
            not entry.calibration_available
            or entry.frozen_temperature is None
            or not math.isfinite(entry.frozen_temperature)
            or entry.frozen_temperature <= 0.0
        ):
            raise InvalidParameterError(
                f"Calibrated mode is unavailable for model '{entry.model_id}': "
                "no verified positive frozen temperature is registered."
            )
        return "calibrated", float(entry.frozen_temperature), True, "calibrated_probability"

    def predict_sync(
        self,
        rgb_image: Image.Image,
        image_sha256: str,
        model_id: str | None = None,
        threshold_override: float | None = None,
        inference_mode: str = "raw",
    ) -> InferenceExecutionResult:
        """Execute synchronous inference under bounded concurrency (call off the event loop)."""
        t_total_start = time.perf_counter()
        resolved_model_id = self._registry.resolve_model_id(model_id)
        entry = self._registry.ensure_runnable(
            resolved_model_id, allow_demo=self._settings.demo_mode
        )
        threshold, is_custom = self._validate_threshold(entry, threshold_override)
        mode, temperature, is_calibrated, threshold_space = self._resolve_inference_mode(
            entry, inference_mode
        )

        # Opt-in DEMO MODE: ONLY when explicitly enabled AND model has no real checkpoint!
        # Never activates silently when a real checkpoint exists or fails!
        if self._settings.demo_mode and not entry.is_available_for_real_inference:
            return self._run_demo_fixture(
                rgb_image=rgb_image,
                image_sha256=image_sha256,
                entry=entry,
                threshold=threshold,
                threshold_is_custom=is_custom,
                t_total_start=t_total_start,
                inference_mode=mode,
                temperature=temperature,
                calibrated=is_calibrated,
                threshold_space=threshold_space,
            )

        with self._semaphore:
            handle, cache_hit, load_ms = self._cache.get_or_load(entry, self._device)
            adapter = get_adapter(entry.architecture)

            t_prep_start = time.perf_counter()
            tensor = preprocess_image(rgb_image, entry.preprocessing)
            tensor = tensor.to(self._device, non_blocking=False)
            prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

            try:
                if self._device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self._device)
                t_inf_start = time.perf_counter()
                with torch.inference_mode():
                    logits = handle.model(tensor)
                if self._device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self._device)
                inf_ms = (time.perf_counter() - t_inf_start) * 1000.0
                converted = adapter.convert_logits(
                    logits.detach().cpu(),
                    threshold=threshold,
                    temperature=temperature,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    self._cache.clear()
                    raise InferenceExecutionError(
                        "Device ran out of memory during inference."
                    ) from exc
                raise InferenceExecutionError(
                    f"Forward inference failed for model '{entry.model_id}'."
                ) from exc
            except Exception as exc:
                raise InferenceExecutionError(
                    f"Unexpected inference failure for model '{entry.model_id}'."
                ) from exc

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return InferenceExecutionResult(
            entry=entry,
            raw_logit=converted.raw_logit,
            ai_score=converted.ai_score,
            real_score=converted.real_score,
            predicted_class_score=converted.predicted_class_score,
            label=converted.label,
            threshold=threshold,
            threshold_is_custom=is_custom,
            device=str(self._device),
            input_size=entry.preprocessing.input_size,
            model_load_time_ms=round(load_ms, 2),
            preprocess_time_ms=round(prep_ms, 2),
            inference_time_ms=round(inf_ms, 2),
            total_time_ms=round(total_ms, 2),
            cache_hit=cache_hit,
            is_demo=False,
            inference_mode=mode,
            temperature=temperature,
            calibrated=is_calibrated,
            raw_ai_score=converted.raw_ai_score,
            raw_real_score=converted.raw_real_score,
            threshold_space=threshold_space,
        )

    async def predict(
        self,
        rgb_image: Image.Image,
        image_sha256: str,
        model_id: str | None = None,
        threshold_override: float | None = None,
        inference_mode: str = "raw",
    ) -> InferenceExecutionResult:
        """Async wrapper offloading PyTorch execution to a worker thread."""
        return await anyio.to_thread.run_sync(
            lambda: self.predict_sync(
                rgb_image=rgb_image,
                image_sha256=image_sha256,
                model_id=model_id,
                threshold_override=threshold_override,
                inference_mode=inference_mode,
            )
        )

    def _run_demo_fixture(
        self,
        *,
        rgb_image: Image.Image,
        image_sha256: str,
        entry: ModelRegistryEntry,
        threshold: float,
        threshold_is_custom: bool,
        t_total_start: float,
        inference_mode: str = "raw",
        temperature: float = 1.0,
        calibrated: bool = False,
        threshold_space: str = "raw_probability",
    ) -> InferenceExecutionResult:
        """Deterministic opt-in fixture inference (clearly flagged is_demo=True)."""
        t_prep_start = time.perf_counter()
        # Still run real preprocessing to validate tensor shape end-to-end!
        tensor = preprocess_image(rgb_image, entry.preprocessing)
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        t_inf_start = time.perf_counter()
        # Deterministic score derived from tensor statistics + image/model identity
        digest = hashlib.sha256(
            f"demo|{entry.model_id}|{image_sha256}|{tensor.mean().item():.4f}".encode()
        ).digest()
        unit = int.from_bytes(digest[:4], "big") / float(2**32 - 1)
        # Span realistic logit range [-3.2, 3.2] deterministically
        raw_logit = (unit * 6.4) - 3.2
        raw_ai = 1.0 / (1.0 + math.exp(-raw_logit))
        raw_real = 1.0 - raw_ai
        ai_score = 1.0 / (1.0 + math.exp(-(raw_logit / temperature)))
        real_score = 1.0 - ai_score
        label = "FAKE" if ai_score >= threshold else "REAL"
        predicted_class_score = ai_score if label == "FAKE" else real_score
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return InferenceExecutionResult(
            entry=entry,
            raw_logit=round(raw_logit, 6),
            ai_score=ai_score,
            real_score=real_score,
            predicted_class_score=predicted_class_score,
            label=label,
            threshold=threshold,
            threshold_is_custom=threshold_is_custom,
            device="demo-fixture",
            input_size=entry.preprocessing.input_size,
            model_load_time_ms=0.0,
            preprocess_time_ms=round(prep_ms, 2),
            inference_time_ms=round(inf_ms, 2),
            total_time_ms=round(total_ms, 2),
            cache_hit=True,
            is_demo=True,
            inference_mode=inference_mode,
            temperature=temperature,
            calibrated=calibrated,
            raw_ai_score=raw_ai,
            raw_real_score=raw_real,
            threshold_space=threshold_space,
        )
