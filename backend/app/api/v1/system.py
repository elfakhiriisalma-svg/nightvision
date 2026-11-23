"""Health, methods and metrics endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app import __version__
from app.api.deps import get_db, get_job_service, get_registry, get_settings
from app.core.config import Settings
from app.schemas.jobs import HealthOut, MethodOut, ParamSpecOut
from app.schemas.metrics import BenchmarkResponse, JobsSummary
from app.services.benchmark_service import load_benchmark
from app.services.enhancers.registry import EnhancerRegistry
from app.services.job_service import JobService

router = APIRouter()


@router.get("/health", response_model=HealthOut, tags=["system"])
def health(
    registry: Annotated[EnhancerRegistry, Depends(get_registry)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthOut:
    return HealthOut(
        status="ok",
        version=__version__,
        detection_enabled=settings.detection_enabled,
        available_methods=[e.id for e in registry.all() if e.availability()[0]],
    )


@router.get("/methods", response_model=list[MethodOut], tags=["methods"])
def list_methods(registry: Annotated[EnhancerRegistry, Depends(get_registry)]) -> list[MethodOut]:
    methods = []
    for enhancer in registry.all():
        available, reason = enhancer.availability()
        methods.append(
            MethodOut(
                id=enhancer.id,
                label=enhancer.label,
                family=enhancer.family,
                description=enhancer.description,
                available=available,
                unavailable_reason=reason,
                params=[
                    ParamSpecOut(
                        name=p.name, label=p.label, type=p.type, default=p.default,
                        minimum=p.minimum, maximum=p.maximum, step=p.step, description=p.description,
                    )
                    for p in enhancer.params
                ],
            )
        )
    return methods


@router.get("/metrics/benchmark", response_model=BenchmarkResponse, tags=["metrics"])
def benchmark(settings: Annotated[Settings, Depends(get_settings)]) -> BenchmarkResponse:
    report = load_benchmark(settings.benchmark_path)
    return BenchmarkResponse(available=report is not None, report=report)


@router.get("/metrics/summary", response_model=JobsSummary, tags=["metrics"])
def summary(service: Annotated[JobService, Depends(get_job_service)], db: Annotated[Session, Depends(get_db)]) -> JobsSummary:
    return JobsSummary(**service.summary(db))
