"""Saved analysis history endpoints (`GET/DELETE /api/v1/analyses`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import AppRuntimeState, get_db, get_runtime
from app.schemas import (
    DeleteAnalysisResponse,
    SavedAnalysisDetail,
    SavedAnalysisListResponse,
)

router = APIRouter(prefix="/analyses", tags=["analyses"])


@router.get("", response_model=SavedAnalysisListResponse)
def list_analyses(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    workflow_type: str | None = Query(default=None),
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> SavedAnalysisListResponse:
    return runtime.analysis_service.list_analyses(
        db,
        limit=limit,
        offset=offset,
        workflow_type=workflow_type,
    )


@router.get("/{analysis_id}", response_model=SavedAnalysisDetail)
def get_analysis(
    analysis_id: str,
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> SavedAnalysisDetail:
    return runtime.analysis_service.get_analysis(db, analysis_id)


@router.delete("/{analysis_id}", response_model=DeleteAnalysisResponse)
def delete_analysis(
    analysis_id: str,
    runtime: AppRuntimeState = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> DeleteAnalysisResponse:
    return runtime.analysis_service.delete_analysis(db, analysis_id)
