"""Job endpoints: create, list, read, download images, delete."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Path, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_job_service, get_settings
from app.core.config import Settings
from app.core.errors import InvalidParamsError, UploadTooLargeError
from app.db.models import Job
from app.schemas.jobs import JobList, JobOut
from app.services.job_service import JobService

router = APIRouter(prefix="/jobs", tags=["jobs"])
JobId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


def to_out(job: Job) -> JobOut:
    out = JobOut.model_validate(job)
    out.original_url = f"/api/v1/jobs/{job.id}/images/original"
    out.enhanced_url = f"/api/v1/jobs/{job.id}/images/enhanced" if job.enhanced_file else None
    return out


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read the upload in chunks and stop as soon as the size limit is exceeded."""
    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise UploadTooLargeError(f"File too large; the limit is {limit // (1024 * 1024)} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    file: Annotated[UploadFile, File(description="JPEG, PNG, WebP or BMP image")],
    method: Annotated[str, Form()],
    service: Annotated[JobService, Depends(get_job_service)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    params: Annotated[str, Form(description="JSON object of method parameters")] = "{}",
    run_detection: Annotated[bool, Form()] = False,
) -> JobOut:
    try:
        parsed = json.loads(params or "{}")
    except json.JSONDecodeError as exc:
        raise InvalidParamsError("'params' must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise InvalidParamsError("'params' must be a JSON object.")

    data = await _read_limited(file, settings.max_upload_bytes)
    # Decoding and enhancement are CPU-bound: run them outside the event loop.
    from starlette.concurrency import run_in_threadpool  # noqa: PLC0415

    job = await run_in_threadpool(service.create_job, db, data, file.filename, method, parsed, run_detection)
    return to_out(job)


@router.get("", response_model=JobList)
def list_jobs(
    service: Annotated[JobService, Depends(get_job_service)],
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    method: str | None = None,
    status_filter: Annotated[Literal["pending", "running", "done", "failed"] | None, Query(alias="status")] = None,
) -> JobList:
    items, total = service.list(db, limit, offset, method, status_filter)
    return JobList(items=[to_out(j) for j in items], total=total, limit=limit, offset=offset)


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: JobId, service: Annotated[JobService, Depends(get_job_service)], db: Annotated[Session, Depends(get_db)]) -> JobOut:
    return to_out(service.get(db, job_id))


@router.get("/{job_id}/images/{kind}")
def get_image(
    job_id: JobId,
    kind: Literal["original", "enhanced"],
    service: Annotated[JobService, Depends(get_job_service)],
    db: Annotated[Session, Depends(get_db)],
) -> FileResponse:
    path = service.image_path(db, job_id, kind)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(job_id: JobId, service: Annotated[JobService, Depends(get_job_service)], db: Annotated[Session, Depends(get_db)]) -> Response:
    service.delete(db, job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
