"""Single-image inference endpoint (`POST /api/v1/predict`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import AppRuntimeState, get_db, get_runtime
from app.core.exceptions import ImageTooLargeError
from app.schemas import PredictResponse

router = APIRouter(tags=["predictions"])


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded bytes incrementally with a hard upper bound before decoding."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 512 * 1024
    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                max_mb = max_bytes / (1024 * 1024)
                raise ImageTooLargeError(
                    f"Uploaded image exceeds maximum allowed size ({max_mb:.1f} MiB)."
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


@router.post("/predict", response_model=PredictResponse)
async def predict_image(
    image: UploadFile = File(..., description="Original uploaded image file bytes"),
    model_id: str | None = Form(
        default=None,
        description="Registered model identifier; defaults to configured default research model.",
    ),
    threshold: float | None = Form(
        default=None, description="Optional decision threshold override in [0.0, 1.0]"
    ),
    inference_mode: str = Form(
        default="raw",
        description="Inference probability mode: 'raw' (default, T=1.0) or 'calibrated' (frozen Dev temperature).",
    ),
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> PredictResponse:
    raw_bytes = await _read_upload_bounded(image, runtime.settings.max_image_bytes)
    return await runtime.prediction_service.predict(
        raw_bytes=raw_bytes,
        filename=image.filename,
        model_id=model_id.strip() if model_id else None,
        threshold=threshold,
        inference_mode=inference_mode,
        db=db,
    )
