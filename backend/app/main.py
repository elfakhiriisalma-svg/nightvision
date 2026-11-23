"""Application factory.

Run locally:  uvicorn app.main:create_app --factory --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1 import jobs, system
from app.core.config import Settings
from app.core.errors import register_error_handlers
from app.db.session import create_db_engine, init_db, make_session_factory
from app.services.detection_service import DetectionService, DetectorFactory, default_detector_factory
from app.services.enhancers.registry import build_registry
from app.services.job_service import JobService

LOGGER = logging.getLogger("nightvision")


def create_app(settings: Settings | None = None, detector_factory: DetectorFactory | None = None) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(settings.resolved_database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    registry = build_registry(settings)
    detection = DetectionService(
        detector_factory or default_detector_factory(settings.device, settings.detection_score_threshold),
        enabled=settings.detection_enabled,
    )
    job_service = JobService(settings, session_factory, registry, detection)
    recovered = job_service.recover_interrupted_jobs()
    if recovered:
        LOGGER.warning("marked %d interrupted job(s) as failed", recovered)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        LOGGER.info("NightVision API %s started (data_dir=%s)", __version__, settings.data_dir)
        yield
        job_service.shutdown()
        engine.dispose()

    app = FastAPI(title="NightVision API", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.registry = registry
    app.state.job_service = job_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(system.router, prefix="/api/v1")
    app.include_router(jobs.router, prefix="/api/v1")
    return app

