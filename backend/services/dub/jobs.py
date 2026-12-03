"""The dub job runner: a persistent, serial, resumable queue of staged jobs.

A job is an ordered list of stage names (``steps``). The single worker runs one
job at a time, so only one dub stage ever holds a heavy model, and a second
project's jobs wait behind the first. Each finished stage is appended to
``done_steps``; each stage also skips work whose artifacts are still valid, so
a job that was interrupted by a crash or quit resumes from its finished units.

Stages register themselves with :func:`stage`. Progress is published on the
dub event stream and written to the job row (throttled), so a client that
missed events can poll ``GET /dub/jobs/{id}``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from ...database import DubJob, DubProject, get_db
from ..task_queue import create_background_task
from . import events

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running")
RESUMABLE_STATUSES = ("interrupted", "failed", "cancelled")
PROGRESS_WRITE_INTERVAL = 1.0


class JobCancelled(Exception):
    """Raised at a unit boundary after the user cancelled the job."""


class StageError(Exception):
    """A stage failed in a way the user can act on.

    ``code`` is stable for clients; ``action`` names the fix the UI offers,
    e.g. ``{"kind": "install_model", "model": "uvr-mdx-net-voc-ft"}``.
    """

    def __init__(self, message: str, code: str = "stage_failed", action: dict | None = None):
        super().__init__(message)
        self.code = code
        self.action = action


@dataclass(frozen=True)
class Stage:
    name: str
    label: str
    fn: Callable[["JobContext"], Awaitable[None]]


_STAGES: dict[str, Stage] = {}


def stage(name: str, label: str):
    """Register an async stage function under ``name``."""

    def decorator(fn: Callable[["JobContext"], Awaitable[None]]):
        _STAGES[name] = Stage(name=name, label=label, fn=fn)
        return fn

    return decorator


def split_step(step: str) -> tuple[str, str | None]:
    """``"generate@es"`` -> ``("generate", "es")``: a step can carry its own language."""
    name, _, language = step.partition("@")
    return name, language or None


def stage_label(step: str | None) -> str | None:
    if step is None:
        return None
    name, language = split_step(step)
    registered = _STAGES.get(name)
    label = registered.label if registered else name
    return f"{label} ({language})" if language else label


def registered_stages() -> list[str]:
    return list(_STAGES)


class JobContext:
    """What a stage gets: the job, a DB session, progress and cancellation."""

    def __init__(self, job: DubJob, db: Session, step_index: int):
        self.job_id = job.id
        self.project_id = job.project_id
        self.kind = job.kind
        self.language = split_step(job.steps[step_index])[1] or job.language
        self.params = dict(job.params or {})
        self.steps = list(job.steps or [])
        self.step_index = step_index
        self.db = db
        self._last_write = 0.0

    @property
    def stage(self) -> str:
        return self.steps[self.step_index]

    def project(self) -> DubProject:
        project = self.db.get(DubProject, self.project_id)
        if project is None:
            raise StageError("The project was deleted.", code="project_deleted")
        return project

    def job(self) -> DubJob:
        job = self.db.get(DubJob, self.job_id)
        assert job is not None
        return job

    def check_cancel(self) -> None:
        if self.job_id in _cancel_requested:
            raise JobCancelled()

    async def progress(self, fraction: float, message: str | None = None, *, force: bool = False) -> None:
        """Report progress within the current stage (0..1) and yield to the loop."""
        fraction = min(max(fraction, 0.0), 1.0)
        overall = (self.step_index + fraction) / max(len(self.steps), 1)
        job = self.job()
        job.progress = round(overall, 4)
        if message is not None:
            job.message = message
        now = time.monotonic()
        if force or now - self._last_write >= PROGRESS_WRITE_INTERVAL or fraction >= 1.0:
            self._last_write = now
            self.db.commit()
        _publish(job)
        await asyncio.sleep(0)
        self.check_cancel()


_queue: asyncio.Queue[str] | None = None
_loop: asyncio.AbstractEventLoop | None = None
_worker: asyncio.Task | None = None
_cancel_requested: set[str] = set()
_running_job_id: str | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def job_payload(job: DubJob) -> dict:
    return {
        "id": job.id,
        "project_id": job.project_id,
        "kind": job.kind,
        "language": job.language,
        "status": job.status,
        "stage": job.stage,
        "stage_label": stage_label(job.stage),
        "progress": job.progress or 0.0,
        "message": job.message,
        "error": job.error,
        "error_code": job.error_code,
        "steps": list(job.steps or []),
        "done_steps": list(job.done_steps or []),
        "params": dict(job.params or {}),
        "result": job.result,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


def _publish(job: DubJob) -> None:
    payload = job_payload(job)
    for key in ("created_at", "started_at", "finished_at"):
        value = payload[key]
        payload[key] = value.isoformat() if value else None
    events.publish("job", {"job_id": job.id, **payload})


def submit(
    db: Session,
    project_id: str,
    kind: str,
    steps: list[str],
    *,
    language: str | None = None,
    params: dict | None = None,
) -> DubJob:
    """Create a queued job and hand it to the worker."""
    job = add_job(db, project_id, kind, steps, language=language, params=params)
    db.commit()
    db.refresh(job)
    enqueue(job)
    return job


def add_job(
    db: Session,
    project_id: str,
    kind: str,
    steps: list[str],
    *,
    language: str | None = None,
    params: dict | None = None,
) -> DubJob:
    """Add a queued job to the session without committing, so it lands in the caller's transaction.

    Call :func:`enqueue` after the commit.
    """
    unknown = [s for s in steps if split_step(s)[0] not in _STAGES]
    if unknown:
        raise ValueError(f"Unknown dub stage(s): {', '.join(unknown)}")
    job = DubJob(
        project_id=project_id,
        kind=kind,
        language=language,
        status="queued",
        steps=list(steps),
        done_steps=[],
        params=params or {},
        progress=0.0,
    )
    db.add(job)
    db.flush()
    return job


def enqueue(job: DubJob) -> None:
    """Hand a committed job to the worker."""
    _enqueue(job.id)
    _publish(job)


def _enqueue(job_id: str) -> None:
    if _queue is None or _loop is None:
        raise RuntimeError("The dub job queue isn't running")
    try:
        on_worker_loop = asyncio.get_running_loop() is _loop
    except RuntimeError:
        on_worker_loop = False
    if on_worker_loop:
        _queue.put_nowait(job_id)
    else:
        # asyncio queues aren't thread-safe; a request handled in a worker thread hands over this way.
        _loop.call_soon_threadsafe(_queue.put_nowait, job_id)


def cancel(db: Session, job_id: str) -> DubJob | None:
    """Cancel a queued job now, or a running one at its next unit boundary."""
    job = db.get(DubJob, job_id)
    if job is None:
        return None
    if job.status == "queued":
        job.status = "cancelled"
        job.finished_at = _now()
        db.commit()
        _publish(job)
    elif job.status == "running":
        _cancel_requested.add(job_id)
        job.message = "Cancelling…"
        db.commit()
        _publish(job)
    return job


def resume(db: Session, job_id: str) -> DubJob | None:
    """Queue an interrupted, failed or cancelled job again from its finished steps."""
    job = db.get(DubJob, job_id)
    if job is None:
        return None
    if job.status not in RESUMABLE_STATUSES:
        return job
    job.status = "queued"
    job.error = None
    job.error_code = None
    job.finished_at = None
    job.message = "Resuming…"
    if job.result and "action" in job.result:
        job.result = {key: value for key, value in job.result.items() if key != "action"}
    db.commit()
    _enqueue(job.id)
    _publish(job)
    return job


def active_jobs(db: Session, project_id: str | None = None) -> list[DubJob]:
    query = db.query(DubJob).filter(DubJob.status.in_(ACTIVE_STATUSES))
    if project_id is not None:
        query = query.filter(DubJob.project_id == project_id)
    return query.order_by(DubJob.created_at).all()


def latest_jobs(db: Session, project_id: str, limit: int = 20) -> list[DubJob]:
    return (
        db.query(DubJob)
        .filter(DubJob.project_id == project_id)
        .order_by(DubJob.created_at.desc())
        .limit(limit)
        .all()
    )


def running_job_id() -> str | None:
    return _running_job_id


async def _run_job(job_id: str) -> None:
    global _running_job_id
    db = next(get_db())
    try:
        job = db.get(DubJob, job_id)
        if job is None or job.status != "queued":
            return
        _running_job_id = job_id
        job.status = "running"
        job.started_at = job.started_at or _now()
        db.commit()
        _publish(job)

        steps = list(job.steps or [])
        for index, name in enumerate(steps):
            job = db.get(DubJob, job_id)
            if name in (job.done_steps or []):
                continue
            ctx = JobContext(job, db, index)
            ctx.check_cancel()
            job.stage = name
            job.message = stage_label(name)
            db.commit()
            await ctx.progress(0.0, stage_label(name), force=True)
            await _STAGES[split_step(name)[0]].fn(ctx)
            db.expire_all()
            job = db.get(DubJob, job_id)
            job.done_steps = [*(job.done_steps or []), name]
            db.commit()

        job = db.get(DubJob, job_id)
        job.status = "done"
        job.progress = 1.0
        job.stage = None
        job.message = None
        job.finished_at = _now()
        db.commit()
        _publish(job)
    except JobCancelled:
        db.rollback()
        job = db.get(DubJob, job_id)
        if job is not None:
            job.status = "cancelled"
            job.message = "Cancelled"
            job.finished_at = _now()
            db.commit()
            _publish(job)
    except asyncio.CancelledError:
        db.rollback()
        raise
    except Exception as exc:  # noqa: BLE001 - every failure becomes a job error
        db.rollback()
        if not isinstance(exc, StageError):
            traceback.print_exc()
        job = db.get(DubJob, job_id)
        if job is not None:
            job.status = "failed"
            job.error = str(exc) or exc.__class__.__name__
            job.error_code = getattr(exc, "code", "stage_failed")
            if getattr(exc, "action", None):
                job.result = {**(job.result or {}), "action": exc.action}
            job.finished_at = _now()
            db.commit()
            _publish(job)
    finally:
        _cancel_requested.discard(job_id)
        _running_job_id = None
        db.close()


async def _worker_loop() -> None:
    assert _queue is not None
    while True:
        job_id = await _queue.get()
        try:
            await _run_job(job_id)
        except Exception:  # noqa: BLE001 - keep the worker alive
            traceback.print_exc()
        finally:
            _queue.task_done()


def recover_interrupted(db: Session) -> int:
    """Mark jobs a previous process left queued or running as interrupted."""
    rows = db.query(DubJob).filter(DubJob.status.in_(ACTIVE_STATUSES)).all()
    for job in rows:
        job.status = "interrupted"
        job.message = "Voicebox closed before this finished. Resume to continue."
    db.commit()
    return len(rows)


def init(force: bool = False) -> None:
    """Start the worker. Call once from app startup, inside the running loop."""
    global _queue, _worker, _loop
    if _worker is not None and not _worker.done() and not force:
        return
    if _worker is not None:
        _worker.cancel()
    _queue = asyncio.Queue()
    _loop = asyncio.get_running_loop()
    _cancel_requested.clear()
    db = next(get_db())
    try:
        count = recover_interrupted(db)
        if count:
            logger.info("Marked %d dub job(s) as interrupted", count)
    finally:
        db.close()
    _worker = create_background_task(_worker_loop())


async def wait_idle() -> None:
    """Wait until every queued job has run (tests)."""
    if _queue is not None:
        await _queue.join()
