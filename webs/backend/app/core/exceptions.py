"""Typed domain exceptions mapped cleanly to safe public API errors."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base application exception with stable public code and HTTP status."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class UnsupportedImageError(AppError):
    status_code = 415
    error_code = "UNSUPPORTED_IMAGE"


class CorruptImageError(AppError):
    status_code = 400
    error_code = "CORRUPT_IMAGE"


class ImageTooLargeError(AppError):
    status_code = 413
    error_code = "IMAGE_TOO_LARGE"


class InvalidParameterError(AppError):
    status_code = 422
    error_code = "INVALID_PARAMETER"


class UnknownModelError(AppError):
    status_code = 404
    error_code = "UNKNOWN_MODEL"


class MissingCheckpointError(AppError):
    status_code = 503
    error_code = "MISSING_CHECKPOINT"


class InvalidCheckpointError(AppError):
    status_code = 503
    error_code = "INVALID_CHECKPOINT"


class ModelInitializationError(AppError):
    status_code = 503
    error_code = "MODEL_INIT_FAILURE"


class InferenceExecutionError(AppError):
    status_code = 500
    error_code = "INFERENCE_FAILURE"


class StoragePersistenceError(AppError):
    status_code = 500
    error_code = "STORAGE_FAILURE"


class ResourceNotFoundError(AppError):
    status_code = 404
    error_code = "NOT_FOUND"
