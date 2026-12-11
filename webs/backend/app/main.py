"""FastAPI application factory, lifecycle management, health check, and error handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.deps import AppRuntimeState
from app.api.v1 import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger
from app.db.session import create_db_engine, create_session_factory, init_db_schema
from app.ml.inference_engine import InferenceEngine
from app.ml.registry import ModelRegistry
from app.schemas import ErrorResponse, HealthResponse
from app.services.analysis_service import AnalysisService
from app.services.comparison_service import ComparisonService
from app.services.prediction_service import PredictionService
from app.services.research_service import ResearchService
from app.services.robustness_service import RobustnessService

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_engine = create_db_engine(cfg.resolved_database_url)
        init_db_schema(db_engine)
        session_factory = create_session_factory(db_engine)
        registry = ModelRegistry(cfg)
        inference_engine = InferenceEngine(cfg, registry)

        app.state.runtime = AppRuntimeState(
            settings=cfg,
            db_engine=db_engine,
            session_factory=session_factory,
            registry=registry,
            inference_engine=inference_engine,
            prediction_service=PredictionService(cfg, inference_engine),
            comparison_service=ComparisonService(cfg, inference_engine),
            robustness_service=RobustnessService(cfg, inference_engine),
            analysis_service=AnalysisService(),
            research_service=ResearchService(cfg, registry),
        )
        logger.info(
            "Started %s on device=%s (demo_mode=%s)",
            cfg.app_name,
            inference_engine.device,
            cfg.demo_mode,
        )
        default_id = registry.default_model_id
        if default_id:
            try:
                default_entry = registry.get_model(default_id)
                digest_prefix = (
                    default_entry.actual_sha256 or default_entry.expected_sha256 or "none"
                )[:16]
                logger.info(
                    "Active default model=%s experiment=%s seed=%s epoch=%s availability=%s sha256=%s device=%s",
                    default_entry.model_id,
                    default_entry.experiment_id,
                    default_entry.seed,
                    default_entry.checkpoint_epoch,
                    default_entry.availability,
                    digest_prefix,
                    inference_engine.device,
                )
            except Exception:
                logger.warning("Configured default model '%s' is not in registry.", default_id)
        try:
            yield
        finally:
            inference_engine.cache.clear()
            db_engine.dispose()
            logger.info("Shutdown complete; cleared model cache and closed DB engine.")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="ProofLens / Cifaker AI-Generated Image Detection Research API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        # Never expose internal stack traces or filesystem paths in public API responses
        logger.exception("Unhandled exception: %s", type(exc).__name__)
        body = ErrorResponse(
            error_code="INTERNAL_ERROR",
            message="An unexpected server error occurred while processing the request.",
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check(request: Request) -> HealthResponse:
        runtime: AppRuntimeState = request.app.state.runtime
        db_ok = True
        try:
            with runtime.db_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            db_ok = False

        entries = runtime.registry.list_models()
        available = sum(1 for e in entries if e.is_available_for_real_inference)
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            app_name=runtime.settings.app_name,
            app_version=runtime.settings.app_version,
            device=str(runtime.inference_engine.device),
            cuda_available=torch.cuda.is_available(),
            demo_mode=runtime.settings.demo_mode,
            database_ready=db_ok,
            registered_models=len(entries),
            available_models=available,
            cached_models=runtime.inference_engine.cache.cached_model_ids(),
            github_repo_url=runtime.settings.github_repo_url,
        )

    app.include_router(api_v1_router)
    return app


app = create_app()
