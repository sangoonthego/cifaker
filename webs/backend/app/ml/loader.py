"""Safe PyTorch checkpoint inspection, loading, and bounded LRU model cache.

Supports the three verified ProofLens serialization layouts:
1. Plain PyTorch `state_dict` (preferred weights-only export via `export_inference_weights.py`)
2. `best_model.pt` dictionary (`model_state_dict`, `epoch`, `decision_threshold`, `identity`, ...)
3. Full resumable training checkpoint (`best_model_state_dict` / `model_state_dict`, optimizer/scaler)
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.core.exceptions import InvalidCheckpointError, ModelInitializationError
from app.core.logging import get_logger
from app.ml.adapters import get_adapter
from app.ml.registry import ModelRegistryEntry

logger = get_logger(__name__)


@dataclass(frozen=True)
class CheckpointInspection:
    """Audit summary of a checkpoint file's serialization structure."""

    format_kind: (
        str  # "plain_state_dict", "best_model_checkpoint", "resumable_checkpoint", "unknown"
    )
    top_level_keys: list[str]
    weights_key: str | None
    num_tensors: int
    loaded_with_weights_only: bool
    checkpoint_epoch: int | None
    decision_threshold: float | None
    head_shape: tuple[int, ...] | None


def _is_tensor_state_dict(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and len(obj) > 0
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items())
    )


def load_trusted_checkpoint_payload(
    path: Path,
    device: torch.device,
) -> tuple[Any, bool]:
    """Load a trusted checkpoint preferring `weights_only=True` before legacy fallback."""
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
        return payload, True
    except Exception as first_exc:
        # Legacy ProofLens checkpoints (`best_model.pt` / `last_checkpoint.pt`) may contain
        # plain Python metadata or RNG state that requires weights_only=False.
        # Only executed for trusted checkpoints inside CIFAKER_ARTIFACTS_ROOT.
        try:
            payload = torch.load(path, map_location=device, weights_only=False)
            return payload, False
        except Exception as second_exc:
            raise InvalidCheckpointError(
                f"Failed to deserialize checkpoint file: {type(second_exc).__name__}"
            ) from first_exc


def extract_state_dict(
    payload: Any,
    prefer_best: bool = True,
) -> tuple[dict[str, torch.Tensor], str, str | None]:
    """Identify serialization layout and extract the model `state_dict` safely."""
    if _is_tensor_state_dict(payload):
        return payload, "plain_state_dict", None

    if not isinstance(payload, dict):
        raise InvalidCheckpointError(
            f"Unsupported checkpoint payload type '{type(payload).__name__}'."
        )

    if prefer_best and _is_tensor_state_dict(payload.get("best_model_state_dict")):
        return payload["best_model_state_dict"], "resumable_checkpoint", "best_model_state_dict"

    if _is_tensor_state_dict(payload.get("model_state_dict")):
        kind = (
            "resumable_checkpoint"
            if "optimizer_state_dict" in payload or "scaler_state_dict" in payload
            else "best_model_checkpoint"
        )
        return payload["model_state_dict"], kind, "model_state_dict"

    if _is_tensor_state_dict(payload.get("state_dict")):
        return payload["state_dict"], "nested_state_dict", "state_dict"

    raise InvalidCheckpointError(
        "Checkpoint dictionary does not contain a recognized tensor state_dict "
        "('model_state_dict', 'best_model_state_dict', or 'state_dict')."
    )


def inspect_checkpoint_file(path: Path, architecture: str | None = None) -> CheckpointInspection:
    """Inspect checkpoint serialization structure and verify head tensor shape if known."""
    payload, weights_only = load_trusted_checkpoint_payload(path, torch.device("cpu"))
    state_dict, format_kind, weights_key = extract_state_dict(payload, prefer_best=True)

    top_keys = sorted(str(k) for k in payload) if isinstance(payload, dict) else []
    epoch_val = None
    thresh_val = None
    if isinstance(payload, dict) and format_kind != "plain_state_dict":
        raw_ep = payload.get("best_epoch") if "best_epoch" in payload else payload.get("epoch")
        if isinstance(raw_ep, int):
            epoch_val = raw_ep
        raw_th = payload.get("decision_threshold")
        if isinstance(raw_th, (int, float)):
            thresh_val = float(raw_th)

    head_shape: tuple[int, ...] | None = None
    if architecture:
        adapter = get_adapter(architecture)
        cleaned = adapter._strip_module_prefix(state_dict)
        head_t = cleaned.get(adapter.expected_head_weight_key)
        if head_t is not None:
            head_shape = tuple(head_t.shape)

    return CheckpointInspection(
        format_kind=format_kind,
        top_level_keys=top_keys[:20],
        weights_key=weights_key,
        num_tensors=len(state_dict),
        loaded_with_weights_only=weights_only,
        checkpoint_epoch=epoch_val,
        decision_threshold=thresh_val,
        head_shape=head_shape,
    )


@dataclass
class CachedModelHandle:
    """Loaded PyTorch model kept in bounded LRU memory cache."""

    model_id: str
    architecture: str
    model: nn.Module
    device: torch.device
    loaded_at: float
    checkpoint_format: str
    weights_only_loaded: bool


class ModelCache:
    """Thread-safe bounded LRU cache with per-model initialization locks."""

    def __init__(self, capacity: int = 2) -> None:
        self._capacity = max(1, capacity)
        self._cache: OrderedDict[str, CachedModelHandle] = OrderedDict()
        self._global_lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    def cached_model_ids(self) -> list[str]:
        with self._global_lock:
            return list(self._cache.keys())

    def clear(self) -> None:
        with self._global_lock:
            self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_model_lock(self, model_id: str) -> threading.Lock:
        with self._global_lock:
            lock = self._model_locks.get(model_id)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_id] = lock
            return lock

    def get_or_load(
        self,
        entry: ModelRegistryEntry,
        device: torch.device,
    ) -> tuple[CachedModelHandle, bool, float]:
        """Return `(handle, cache_hit, load_time_ms)` with safe concurrent initialization."""
        with self._global_lock:
            existing = self._cache.get(entry.model_id)
            if existing is not None and existing.device == device:
                self._cache.move_to_end(entry.model_id)
                return existing, True, 0.0

        init_lock = self._get_model_lock(entry.model_id)
        with init_lock:
            with self._global_lock:
                existing = self._cache.get(entry.model_id)
                if existing is not None and existing.device == device:
                    self._cache.move_to_end(entry.model_id)
                    return existing, True, 0.0

            if entry.checkpoint_resolved_path is None:
                raise InvalidCheckpointError(
                    f"Model '{entry.model_id}' has no resolved checkpoint path."
                )

            t0 = time.perf_counter()
            try:
                adapter = get_adapter(entry.architecture)
                payload, weights_only = load_trusted_checkpoint_payload(
                    entry.checkpoint_resolved_path, device
                )
                state_dict, fmt_kind, _ = extract_state_dict(payload, prefer_best=True)
                net = adapter.build_model()
                adapter.load_weights(net, state_dict)
                net.to(device)
                net.eval()
            except InvalidCheckpointError:
                raise
            except ValueError as exc:
                raise InvalidCheckpointError(
                    f"Checkpoint for '{entry.model_id}' failed strict architecture validation: {exc}"
                ) from exc
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    self.clear()
                    raise ModelInitializationError(
                        "Insufficient memory while loading model onto execution device."
                    ) from exc
                raise ModelInitializationError(
                    f"Model initialization failed for '{entry.model_id}'."
                ) from exc
            except Exception as exc:
                raise ModelInitializationError(
                    f"Unexpected error initializing model '{entry.model_id}'."
                ) from exc

            load_ms = (time.perf_counter() - t0) * 1000.0
            handle = CachedModelHandle(
                model_id=entry.model_id,
                architecture=entry.architecture,
                model=net,
                device=device,
                loaded_at=time.time(),
                checkpoint_format=fmt_kind,
                weights_only_loaded=weights_only,
            )

            with self._global_lock:
                self._cache[entry.model_id] = handle
                self._cache.move_to_end(entry.model_id)
                while len(self._cache) > self._capacity:
                    evicted_id, evicted_handle = self._cache.popitem(last=False)
                    del evicted_handle
                    logger.info("Evicted model '%s' from bounded LRU cache", evicted_id)
                    if device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

            return handle, False, load_ms
