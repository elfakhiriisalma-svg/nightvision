"""Job lifecycle: create (validate + persist), process (enhance + detect), delete, query."""

from __future__ import annotations

import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nightvision_ml.metrics import brightness_stats
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import ImageNotReadyError, JobBusyError, JobNotFoundError
from app.db.models import Job, JobStatus
from app.db.session import session_scope
from app.services.detection_service import DetectionService
from app.services.enhancers.registry import EnhancerRegistry
from app.services.image_io import decode_image, encode_png, read_png

LOGGER = logging.getLogger(__name__)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


def sanitize_display_name(name: str | None) -> str:
    """Display-only name: no path components, no unusual characters, bounded length."""
    base = (name or "image").replace("\\", "/").split("/")[-1]
    cleaned = _SAFE_NAME.sub("_", base).strip(" .") or "image"
    return cleaned[:120]


class JobService:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        registry: EnhancerRegistry,
        detection: DetectionService,
    ) -> None:
        self._settings = settings
        self._sessions = session_factory
        self._registry = registry
        self._detection = detection
        # One worker: enhancement is CPU/GPU-bound and the diffusion model is shared.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nv-job")
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        settings.results_dir.mkdir(parents=True, exist_ok=True)

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs left pending/running by a previous process as failed; returns how many."""
        with session_scope(self._sessions) as db:
            stuck = db.scalars(select(Job).where(Job.status.in_([JobStatus.PENDING.value, JobStatus.RUNNING.value]))).all()
            for job in stuck:
                job.status = JobStatus.FAILED.value
                job.error = "Interrupted by a server restart. Submit the image again."
                job.finished_at = datetime.now(timezone.utc)
            return len(stuck)

    # ------------------------------------------------------------------ create
    def create_job(
        self, db: Session, data: bytes, filename: str | None, method: str, params: dict[str, Any], run_detection: bool
    ) -> Job:
        enhancer = self._registry.get_usable(method)
        clean_params = enhancer.validate_params(params)
        image = decode_image(data, self._settings.max_image_pixels, self._settings.max_side)

        job_id = uuid.uuid4().hex
        original_file = f"{job_id}_original.png"
        (self._settings.uploads_dir / original_file).write_bytes(encode_png(image))

        job = Job(
            id=job_id,
            method=method,
            params=clean_params,
            run_detection=run_detection,
            original_name=sanitize_display_name(filename),
            height=int(image.shape[0]),
            width=int(image.shape[1]),
            original_file=original_file,
            status=JobStatus.PENDING.value,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        if self._settings.job_execution == "inline":
            self.process(job_id)
            db.refresh(job)
        else:
            self._executor.submit(self.process, job_id)
        return job

    # ----------------------------------------------------------------- process
    def process(self, job_id: str) -> None:
        """Run a job to completion. Never raises: failures are stored on the job."""
        try:
            with session_scope(self._sessions) as db:
                job = db.get(Job, job_id)
                if job is None:
                    LOGGER.warning("job %s vanished before processing", job_id)
                    return
                job.status = JobStatus.RUNNING.value
                job.started_at = datetime.now(timezone.utc)
                db.commit()

                started = time.perf_counter()
                try:
                    self._run(job)
                    job.status = JobStatus.DONE.value
                except Exception as exc:
                    LOGGER.exception("job %s failed", job_id)
                    job.status = JobStatus.FAILED.value
                    job.error = (str(exc) or exc.__class__.__name__)[:1000]
                job.duration_ms = round((time.perf_counter() - started) * 1000, 1)
                job.finished_at = datetime.now(timezone.utc)
        except Exception:  # database failure etc.: nothing more we can persist
            LOGGER.exception("could not persist outcome of job %s", job_id)

    def _run(self, job: Job) -> None:
        enhancer = self._registry.get_usable(job.method)
        original = read_png(self._settings.uploads_dir / job.original_file)
        result = enhancer.enhance(original, job.params)
        if result.image.shape != original.shape:
            raise RuntimeError("enhancer returned an image of a different size")

        enhanced_file = f"{job.id}_enhanced.png"
        (self._settings.results_dir / enhanced_file).write_bytes(encode_png(result.image))
        job.enhanced_file = enhanced_file
        job.stats_before = brightness_stats(original)
        job.stats_after = brightness_stats(result.image)
        job.method_info = result.info
        if job.run_detection:
            job.detection = self._detection.analyse(original, result.image)

    # ------------------------------------------------------------------- query
    def get(self, db: Session, job_id: str) -> Job:
        job = db.get(Job, job_id)
        if job is None:
            raise JobNotFoundError("Job not found.")
        return job

    def list(self, db: Session, limit: int, offset: int, method: str | None, status: str | None) -> tuple[list[Job], int]:
        query = select(Job)
        count = select(func.count()).select_from(Job)
        if method:
            query, count = query.where(Job.method == method), count.where(Job.method == method)
        if status:
            query, count = query.where(Job.status == status), count.where(Job.status == status)
        items = db.scalars(query.order_by(Job.created_at.desc()).limit(limit).offset(offset)).all()
        return list(items), int(db.scalar(count) or 0)

    def image_path(self, db: Session, job_id: str, kind: str) -> Path:
        job = self.get(db, job_id)
        if kind == "original":
            return self._settings.uploads_dir / job.original_file
        if not job.enhanced_file:
            raise ImageNotReadyError("The enhanced image is not available (job not finished or failed).")
        return self._settings.results_dir / job.enhanced_file

    def delete(self, db: Session, job_id: str) -> None:
        job = self.get(db, job_id)
        if job.status in (JobStatus.PENDING.value, JobStatus.RUNNING.value):
            raise JobBusyError("This job is still being processed. Wait until it finishes before deleting it.")
        for directory, name in ((self._settings.uploads_dir, job.original_file), (self._settings.results_dir, job.enhanced_file)):
            if name:
                (directory / name).unlink(missing_ok=True)
        db.delete(job)
        db.commit()

    def summary(self, db: Session) -> dict[str, Any]:
        rows = db.execute(
            select(Job.method, func.count(), func.avg(Job.duration_ms)).where(Job.status == JobStatus.DONE.value).group_by(Job.method)
        ).all()
        by_status = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
        gains = []
        for before, after in db.execute(
            select(Job.stats_before, Job.stats_after).where(Job.status == JobStatus.DONE.value, Job.stats_after.is_not(None))
        ):
            gains.append(after["mean_luminance"] - before["mean_luminance"])
        return {
            "total_jobs": sum(by_status.values()),
            "by_status": by_status,
            "by_method": [
                {"method": m, "count": int(c), "mean_duration_ms": round(float(d), 1) if d is not None else None}
                for m, c, d in rows
            ],
            "mean_luminance_gain": round(sum(gains) / len(gains), 4) if gains else None,
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
