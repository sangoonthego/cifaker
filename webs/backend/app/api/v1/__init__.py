"""Versioned API v1 router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import analyses, comparisons, models, predictions, research, robustness

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(models.router)
api_v1_router.include_router(predictions.router)
api_v1_router.include_router(comparisons.router)
api_v1_router.include_router(robustness.router)
api_v1_router.include_router(analyses.router)
api_v1_router.include_router(research.router)
