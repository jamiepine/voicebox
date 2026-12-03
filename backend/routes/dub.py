"""Dubbing API: projects, lines, media, jobs and the progress stream.

Independent implementation; mirrors VoiceStudio behaviour only.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from ..database import DubJob, get_db
from ..services.dub import events, jobs, pipeline, projects  # noqa: F401 - pipeline registers stages
from ..services.dub.projects import ProjectError
from ..services.dub.schemas import DubJobResponse, DubLinesPatch, DubProjectCreate, DubProjectPatch
from ..utils import media

router = APIRouter(prefix="/dub", tags=["dub"])

UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024


def _raise(exc: ProjectError):
    raise HTTPException(status_code=exc.status, detail={"message": str(exc), "code": exc.code})


def _project_or_404(db: Session, project_id: str):
    try:
        return projects.get_project(db, project_id)
    except ProjectError as exc:
        _raise(exc)


@router.get("/capabilities")
async def capabilities():
    """What dubbing can do on this machine right now."""
    return {"ffmpeg": media.available(), "stages": jobs.registered_stages()}


@router.post("/projects")
async def create_project(request: Request, db: Session = Depends(get_db)):
    """Create a project from a local ``path`` (JSON body) or an upload (multipart).

    Multipart sends the file as ``file`` and the same JSON fields as a
    ``payload`` form field. Creating a project starts analysis.
    """
    content_type = request.headers.get("content-type", "")
    upload_path: Path | None = None
    upload_name: str | None = None
    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            raw = form.get("payload") or "{}"
            body = DubProjectCreate.model_validate(json.loads(str(raw)))
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Send the media as 'file'.")
            upload_name = Path(upload.filename or "upload").name
            suffix = Path(upload_name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
                    tmp.write(chunk)
                upload_path = Path(tmp.name)
        else:
            body = DubProjectCreate.model_validate(await request.json())
    except (ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        project, job = projects.create_project(db, body, upload_name=upload_name, upload_path=upload_path)
    except ProjectError as exc:
        _raise(exc)
    finally:
        if upload_path is not None and upload_path.exists():
            upload_path.unlink(missing_ok=True)
    return {"project": projects.project_payload(db, project, detail=True), "job": jobs.job_payload(job)}


@router.get("/projects")
async def list_projects(db: Session = Depends(get_db)):
    from ..database import DubProject

    rows = db.query(DubProject).order_by(DubProject.updated_at.desc()).all()
    return {"projects": [projects.project_payload(db, p) for p in rows]}


@router.get("/projects/{project_id}")
async def get_project(project_id: str, db: Session = Depends(get_db)):
    return projects.project_payload(db, _project_or_404(db, project_id), detail=True)


@router.patch("/projects/{project_id}")
async def update_project(project_id: str, patch: DubProjectPatch, db: Session = Depends(get_db)):
    project = _project_or_404(db, project_id)
    try:
        projects.update_project(db, project, patch)
    except (ProjectError, ValidationError) as exc:
        if isinstance(exc, ProjectError):
            _raise(exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return projects.project_payload(db, project, detail=True)


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str, db: Session = Depends(get_db)):
    project = _project_or_404(db, project_id)
    try:
        projects.delete_project(db, project)
    except ProjectError as exc:
        _raise(exc)
    return {"deleted": project_id}


@router.get("/projects/{project_id}/lines")
async def get_lines(project_id: str, lang: str | None = None, db: Session = Depends(get_db)):
    project = _project_or_404(db, project_id)
    return {"language": lang, "lines": projects.lines_payload(db, project, lang)}


@router.patch("/projects/{project_id}/lines")
async def patch_lines(project_id: str, body: DubLinesPatch, db: Session = Depends(get_db)):
    project = _project_or_404(db, project_id)
    try:
        return projects.patch_lines(db, project, body)
    except ProjectError as exc:
        db.rollback()
        _raise(exc)


@router.get("/projects/{project_id}/media/{kind}")
async def get_media(project_id: str, kind: str, db: Session = Depends(get_db)):
    """Project media for the player. Supports HTTP range requests."""
    project = _project_or_404(db, project_id)
    path = projects.media_file(project, kind)
    if path is None:
        raise HTTPException(status_code=404, detail=f"No {kind} media for this project")
    return FileResponse(
        path,
        media_type=projects.media_type(path),
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/projects/{project_id}/jobs", response_model=list[DubJobResponse])
async def list_jobs(project_id: str, db: Session = Depends(get_db)):
    _project_or_404(db, project_id)
    return [jobs.job_payload(j) for j in jobs.latest_jobs(db, project_id, limit=50)]


def _job_or_404(db: Session, job_id: str) -> DubJob:
    job = db.get(DubJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/jobs/{job_id}", response_model=DubJobResponse)
async def get_job(job_id: str, db: Session = Depends(get_db)):
    return jobs.job_payload(_job_or_404(db, job_id))


@router.post("/jobs/{job_id}/cancel", response_model=DubJobResponse)
async def cancel_job(job_id: str, db: Session = Depends(get_db)):
    _job_or_404(db, job_id)
    return jobs.job_payload(jobs.cancel(db, job_id))


@router.post("/jobs/{job_id}/resume", response_model=DubJobResponse)
async def resume_job(job_id: str, db: Session = Depends(get_db)):
    job = _job_or_404(db, job_id)
    if job.status not in jobs.RESUMABLE_STATUSES:
        raise HTTPException(status_code=409, detail=f"A {job.status} job can't be resumed")
    return jobs.job_payload(jobs.resume(db, job_id))


@router.get("/events")
async def dub_events(request: Request):
    """SSE stream of dub job progress (event ``job``)."""

    async def stream():
        queue = events.subscribe()
        try:
            yield {"event": "ready", "data": "{}"}
            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield {"event": "ping", "data": "{}"}
                    continue
                kind = event.pop("kind", "message")
                yield {"event": kind, "data": json.dumps(event, default=str)}
        finally:
            events.unsubscribe(queue)

    return EventSourceResponse(stream())
