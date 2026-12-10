"""Controlled robustness sensitivity endpoint (`POST /api/v1/robustness`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import AppRuntimeState, get_db, get_runtime
from app.api.v1.predictions import _read_upload_bounded
from app.schemas import RobustnessResponse

router = APIRouter(tags=["robustness"])


@router.post("/robustness", response_model=RobustnessResponse)
async def run_robustness(
    image: UploadFile = File(..., description="Original uploaded image file bytes"),
    model_id: str | None = Form(
        default=None,
        description="Registered model identifier; defaults to configured default research model.",
    ),
    presets: str | None = Form(
        default=None,
        description="Optional comma-separated M2 presets (jpeg_q95,jpeg_q75,jpeg_q50,res_075,res_050,res_025).",
    ),
    jpeg_quality: int | None = Form(
        default=None, description="Explicit JPEG quality (95, 75, 50)."
    ),
    resolution_scale: float | None = Form(
        default=None, description="Explicit native resolution scale (0.75, 0.50, 0.25)."
    ),
    threshold: float | None = Form(default=None, description="Optional decision threshold."),
    inference_mode: str = Form(
        default="raw",
        description="Inference probability mode: 'raw' (default) or 'calibrated'.",
    ),
    include_previews: bool = Form(
        default=True, description="Include base64 PNG previews of transformed copies."
    ),
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> RobustnessResponse:
    raw_bytes = await _read_upload_bounded(image, runtime.settings.max_image_bytes)
    parsed_presets = [p.strip() for p in presets.split(",") if p.strip()] if presets else None
    return await runtime.robustness_service.evaluate(
        raw_bytes=raw_bytes,
        filename=image.filename,
        model_id=model_id.strip() if model_id else None,
        presets=parsed_presets,
        jpeg_quality=jpeg_quality,
        resolution_scale=resolution_scale,
        threshold=threshold,
        inference_mode=inference_mode,
        include_previews=include_previews,
        db=db,
    )
