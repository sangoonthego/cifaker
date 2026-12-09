"""Verified research overview and development benchmark endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppRuntimeState, get_runtime
from app.schemas import ResearchBenchmarksResponse, ResearchOverviewResponse

router = APIRouter(prefix="/research", tags=["research"])


@router.get("/overview", response_model=ResearchOverviewResponse)
def research_overview(
    runtime: AppRuntimeState = Depends(get_runtime),
) -> ResearchOverviewResponse:
    return runtime.research_service.get_overview()


@router.get("/benchmarks", response_model=ResearchBenchmarksResponse)
def research_benchmarks(
    runtime: AppRuntimeState = Depends(get_runtime),
) -> ResearchBenchmarksResponse:
    return runtime.research_service.get_benchmarks()
