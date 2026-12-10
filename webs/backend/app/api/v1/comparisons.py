"""Multi-model comparison endpoint (`POST /api/v1/compare`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import AppRuntimeState, get_db, get_runtime
from app.api.v1.predictions import _read_upload_bounded
from app.schemas import CompareResponse

router = APIRouter(tags=["comparisons"])


@router.post("/compare", response_model=CompareResponse)
async def compare_models(
    image: UploadFile = File(..., description="Original uploaded image file bytes"),
    model_ids: str | None = Form(
        default=None,
        description="Optional comma-separated model IDs to compare; defaults to one per architecture.",
    ),
    threshold: float | None = Form(default=None, description="Optional shared decision threshold."),
    inference_mode: str = Form(
        default="raw",
        description="Inference probability mode: 'raw' (default) or 'calibrated'.",
    ),
    compare_raw_vs_calibrated: bool = Form(
        default=False,
        description="When true, evaluates both raw and frozen-calibrated modes for each selected model.",
    ),
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> CompareResponse:
    raw_bytes = await _read_upload_bounded(image, runtime.settings.max_image_bytes)
    parsed_ids = [m.strip() for m in model_ids.split(",") if m.strip()] if model_ids else None
    return await runtime.comparison_service.compare(
        raw_bytes=raw_bytes,
        filename=image.filename,
        model_ids=parsed_ids,
        threshold=threshold,
        inference_mode=inference_mode,
        compare_raw_vs_calibrated=compare_raw_vs_calibrated,
        db=db,
    )
