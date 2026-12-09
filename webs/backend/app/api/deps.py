"""Shared FastAPI dependency providers backed by application lifespan state."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass

from fastapi import Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ml.inference_engine import InferenceEngine
from app.ml.registry import ModelRegistry
from app.services.analysis_service import AnalysisService
from app.services.comparison_service import ComparisonService
from app.services.prediction_service import PredictionService
from app.services.research_service import ResearchService
from app.services.robustness_service import RobustnessService


@dataclass
class AppRuntimeState:
    """Shared long-lived runtime container attached to `app.state.runtime`."""

    settings: Settings
    db_engine: Engine
    session_factory: sessionmaker[Session]
    registry: ModelRegistry
    inference_engine: InferenceEngine
    prediction_service: PredictionService
    comparison_service: ComparisonService
    robustness_service: RobustnessService
    analysis_service: AnalysisService
    research_service: ResearchService


def get_runtime(request: Request) -> AppRuntimeState:
    runtime: AppRuntimeState = request.app.state.runtime
    return runtime


def get_db(request: Request) -> Generator[Session, None, None]:
    runtime = get_runtime(request)
    db = runtime.session_factory()
    try:
        yield db
    finally:
        db.close()
