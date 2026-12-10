"""Dubbing API: projects, lines, media, jobs and the progress stream.

Independent implementation; mirrors VoiceStudio behaviour only.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from .. import config
from ..database import DubJob, DubProject, get_db, session as db_session
from ..services.dub import events, jobs, pipeline, projects, translate
from ..services.dub.projects import ProjectError
from ..services.dub.schemas import (
    MAX_SUBTITLE_BYTES,
    DubJobResponse,
    DubLinesPatch,
    DubProjectCreate,
    DubProjectPatch,
    ExportRequest,
    GenerateRequest,
    PasteRequest,
    SaveVoiceRequest,
    ShortenRequest,
    SpeakerPatch,
    SubtitleImport,
    TranslateRequest,
)
from ..utils import media

router = APIRouter(prefix="/dub", tags=["dub"])

UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024
# Uploads are for remote clients; the desktop app sends a local path and copies nothing.
MAX_UPLOAD_BYTES = 8 * 1024**3


def _raise(exc: ProjectError):
    raise HTTPException(status_code=exc.status, detail={"message": str(exc), "code": exc.code})


def _project_or_404(db: Session, project_id: str):
    try:
        return projects.get_project(db, project_id)
    except ProjectError as exc:
        _raise(exc)


def _whisper_status() -> dict:
    from ..backends import PARAKEET_MODEL_SIZE, get_stt_backend
    from ..services.dub.transcribe import WHISPER_PREFERENCE

    try:
        stt = get_stt_backend()
        downloaded = [size for size in (*WHISPER_PREFERENCE, PARAKEET_MODEL_SIZE) if stt._is_model_cached(size)]
    except Exception:
        downloaded = []
    # Auto picks Whisper only: Parakeet runs when it is chosen for the project.
    whisper = [size for size in downloaded if size in WHISPER_PREFERENCE]
    return {"ready": bool(whisper), "downloaded": downloaded, "default": whisper[0] if whisper else None}


@router.get("/capabilities")
async def capabilities():
    """What dubbing can do on this machine right now."""
    from ..services.dub import models as dub_models

    return {
        "ffmpeg": media.available(),
        "speech_recognition": await asyncio.to_thread(_whisper_status),
        "speaker_detection": {"ready": False, "available": False},
        "llm": await asyncio.to_thread(translate.llm_status),
        "separation": await asyncio.to_thread(dub_models.status, dub_models.SEPARATOR_STANDARD),
        "models": await asyncio.to_thread(lambda: [dub_models.status(name) for name in dub_models.DUB_MODELS]),
        "stages": jobs.registered_stages(),
    }


@router.get("/models")
async def list_dub_models():
    from ..services.dub import models as dub_models

    return {"models": await asyncio.to_thread(lambda: [dub_models.status(name) for name in dub_models.DUB_MODELS])}


@router.post("/models/{name}/install")
async def install_dub_model(name: str):
    """Start downloading a dubbing model; follow it on /tasks or /dub/models."""
    from ..services.dub import models as dub_models
    from ..services.task_queue import create_background_task

    if name not in dub_models.DUB_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown dubbing model '{name}'")
    if dub_models.is_installing(name) or await asyncio.to_thread(dub_models.is_installed, name):
        return await asyncio.to_thread(dub_models.status, name)

    async def _install():
        with contextlib.suppress(Exception):
            await dub_models.install(name)

    create_background_task(_install())
    status = await asyncio.to_thread(dub_models.status, name)
    status["installing"] = True
    return status


@router.delete("/models/{name}")
async def remove_dub_model(name: str):
    from ..services.dub import models as dub_models

    if name not in dub_models.DUB_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown dubbing model '{name}'")
    await asyncio.to_thread(dub_models.remove, name)
    return await asyncio.to_thread(dub_models.status, name)


def _inline_refs(schema: dict) -> dict:
    """The schema with every ``$defs`` reference inlined, so it resolves inside the OpenAPI document."""
    defs = schema.pop("$defs", {})

    def expand(node):
        if isinstance(node, dict):
            ref = node.get("$ref", "")
            if ref.startswith("#/$defs/"):
                return expand({**defs[ref.split("/")[-1]], **{k: v for k, v in node.items() if k != "$ref"}})
            return {key: expand(value) for key, value in node.items()}
        if isinstance(node, list):
            return [expand(item) for item in node]
        return node

    return expand(schema)


_CREATE_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {"schema": _inline_refs(DubProjectCreate.model_json_schema())},
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file", "payload"],
                    "properties": {
                        "file": {"type": "string", "format": "binary", "description": "The video, audio or subtitles"},
                        "payload": {"type": "string", "description": "DubProjectCreate as JSON, without `path`"},
                    },
                }
            },
        },
    }
}


async def _save_upload(request: Request) -> tuple[DubProjectCreate, str, Path]:
    """Read a multipart create request into a temp file, capped and type-checked before writing."""
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Uploads are limited to {MAX_UPLOAD_BYTES // 1024**3} GB. "
                            "On this computer, send a local path instead.")
    form = await request.form()
    body = DubProjectCreate.model_validate(json.loads(str(form.get("payload") or "{}")))
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="Send the media as 'file'.")
    name = Path(upload.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in media.VIDEO_EXTS | media.AUDIO_EXTS | media.SUBTITLE_EXTS:
        raise HTTPException(status_code=400, detail={"message": f"Voicebox can't dub {suffix or 'this'} files.",
                                                     "code": "unsupported"})
    limit = MAX_SUBTITLE_BYTES if suffix in media.SUBTITLE_EXTS else MAX_UPLOAD_BYTES
    # The handler owns the temp path from the start, so a cancelled request can always remove it.
    fd, tmp_name = tempfile.mkstemp(suffix=suffix, dir=config.get_data_dir())
    os.close(fd)
    path = Path(tmp_name)
    stop = threading.Event()

    def copy() -> None:
        total = 0
        try:
            with open(path, "wb") as out:
                while chunk := upload.file.read(UPLOAD_CHUNK_SIZE):
                    if stop.is_set():
                        raise asyncio.CancelledError
                    total += len(chunk)
                    if total > limit:
                        raise HTTPException(status_code=413, detail=f"This file is larger than {limit // 1024**2} MB.")
                    out.write(chunk)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        if stop.is_set():
            path.unlink(missing_ok=True)

    try:
        await asyncio.to_thread(copy)
    except BaseException:
        # On cancellation the copy thread may still hold the file; it removes it when it sees ``stop``.
        stop.set()
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    return body, name, path


def _create_in_worker(body: DubProjectCreate, upload_name: str | None, upload_path: Path | None) -> tuple[dict, DubJob]:
    """Run the blocking create (it may copy media) with its own session, off the event loop."""
    db = db_session.SessionLocal()
    try:
        project, job = projects.create_project(db, body, upload_name=upload_name, upload_path=upload_path)
        return projects.project_payload(db, project, detail=True), job
    finally:
        db.close()


async def create_and_enqueue(body: DubProjectCreate, upload_name: str | None = None,
                             upload_path: Path | None = None) -> tuple[dict, DubJob]:
    """Create a project off the loop, then hand its analyze job to the worker."""
    payload, job = await asyncio.to_thread(_create_in_worker, body, upload_name, upload_path)
    jobs.enqueue(job)
    return payload, job


@router.post("/projects", openapi_extra=_CREATE_OPENAPI)
async def create_project(request: Request):
    """Create a project from a local ``path`` (JSON body) or an upload (multipart).

    Multipart sends the file as ``file`` and the same JSON fields as a
    ``payload`` form field. Creating a project starts analysis.
    """
    content_type = request.headers.get("content-type", "")
    upload_path: Path | None = None
    upload_name: str | None = None
    try:
        if content_type.startswith("multipart/form-data"):
            body, upload_name, upload_path = await _save_upload(request)
        else:
            body = DubProjectCreate.model_validate(await request.json())
    except (ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        payload, job = await create_and_enqueue(body, upload_name, upload_path)
    except ProjectError as exc:
        _raise(exc)
    finally:
        if upload_path is not None and upload_path.exists():
            upload_path.unlink(missing_ok=True)
    return {"project": payload, "job": jobs.job_payload(job)}


@router.get("/projects")
async def list_projects(db: Session = Depends(get_db)):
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
async def get_lines(project_id: str, lang: str | None = None, only_issues: bool = False,
                    format: str = "json", db: Session = Depends(get_db)):  # noqa: A002
    """Lines with their translation, take and fit state. ``format=srt`` or ``vtt`` renders subtitles."""
    project = _project_or_404(db, project_id)
    if format in ("srt", "vtt"):
        from fastapi.responses import Response

        from ..services.dub.export import render_text
        from ..utils.transcript import SUBTITLE_MEDIA_TYPES

        try:
            body = render_text(db, project, lang, format, "target" if lang else "source")
        except ProjectError as exc:
            _raise(exc)
        return Response(body, media_type=SUBTITLE_MEDIA_TYPES[format])
    return {"language": lang, "lines": projects.lines_payload(db, project, lang, only_issues=only_issues)}


@router.patch("/projects/{project_id}/lines")
async def patch_lines(project_id: str, body: DubLinesPatch, db: Session = Depends(get_db)):
    project = _project_or_404(db, project_id)
    try:
        return projects.patch_lines(db, project, body)
    except ProjectError as exc:
        db.rollback()
        _raise(exc)


@router.post("/projects/{project_id}/subtitles")
async def import_subtitles(project_id: str, body: SubtitleImport, db: Session = Depends(get_db)):
    """Import an SRT or VTT. Source subtitles replace the lines (skipping transcription)."""
    project = _project_or_404(db, project_id)
    try:
        if body.role == "source":
            result = projects.import_source_subtitles(db, project, body.text, force=body.force, preview=body.preview)
            return {"role": "source", **result}
        language = _target_language(project, body.language)
        result = await _paste(project.id, language, body.text, preview=body.preview, origin="srt")
        return {"role": "target", **result}
    except ProjectError as exc:
        db.rollback()
        _raise(exc)


def _paste_in_worker(project_id: str, language: str, text: str, preview: bool, origin: str) -> dict:
    db = db_session.SessionLocal()
    try:
        project = db.get(DubProject, project_id)
        if preview:
            return translate.plan_paste(db, project, language, text)
        return translate.apply_paste(db, project, language, text, origin=origin)
    finally:
        db.close()


async def _paste(project_id: str, language: str, text: str, *, preview: bool, origin: str = "paste") -> dict:
    """Match pasted text or subtitles onto the lines off the event loop, with its own session."""
    return await asyncio.to_thread(_paste_in_worker, project_id, language, text, preview, origin)


def _target_language(project, language: str | None) -> str:
    if not language or language not in (project.target_languages or []):
        raise ProjectError("Pick one of the project's target languages.", code="language_required")
    return language


@router.post("/projects/{project_id}/translate", response_model=DubJobResponse)
async def translate_lines(project_id: str, body: TranslateRequest, db: Session = Depends(get_db)):
    """Translate untranslated lines (or ``line_ids``) with the LLM. Returns the job."""
    project = _project_or_404(db, project_id)
    try:
        language = _target_language(project, body.language)
    except ProjectError as exc:
        _raise(exc)
    if body.glossary is not None:
        project.glossary = [entry.model_dump() for entry in body.glossary]
        db.commit()
    params = {"line_ids": body.line_ids, "overwrite": body.overwrite}
    return jobs.job_payload(jobs.submit(db, project.id, "translate", ["translate"], language=language, params=params))


@router.post("/projects/{project_id}/shorten", response_model=DubJobResponse)
async def shorten_lines(project_id: str, body: ShortenRequest, db: Session = Depends(get_db)):
    """Ask the LLM for shorter versions; they arrive as each row's ``suggestion``."""
    project = _project_or_404(db, project_id)
    try:
        language = _target_language(project, body.language)
    except ProjectError as exc:
        _raise(exc)
    params = {"line_ids": body.line_ids}
    return jobs.job_payload(jobs.submit(db, project.id, "shorten", ["shorten"], language=language, params=params))


@router.post("/projects/{project_id}/paste")
async def paste_translation(project_id: str, body: PasteRequest, db: Session = Depends(get_db)):
    """Map pasted text, SRT or VTT onto the lines. ``preview`` shows before/after without saving."""
    project = _project_or_404(db, project_id)
    try:
        language = _target_language(project, body.language)
    except ProjectError as exc:
        _raise(exc)
    return await _paste(project.id, language, body.text, preview=body.preview)


@router.post("/projects/{project_id}/generate", response_model=DubJobResponse)
async def generate_dub(project_id: str, body: GenerateRequest, db: Session = Depends(get_db)):
    """Voice stale lines (or ``line_ids``), fit them and refresh the mix. Returns the job."""

    project = _project_or_404(db, project_id)
    try:
        language = _target_language(project, body.language)
    except ProjectError as exc:
        _raise(exc)
    params = {"scope": body.scope, "line_ids": body.line_ids}
    return jobs.job_payload(jobs.submit(db, project.id, "generate", pipeline.generate_steps(), language=language,
                                        params=params))


@router.get("/projects/{project_id}/plan")
async def plan_dub(project_id: str, lang: str, db: Session = Depends(get_db)):
    """Dry run of Generate: which lines would be voiced, which reused, and open issues."""
    from ..services.dub import generate

    project = _project_or_404(db, project_id)
    try:
        language = _target_language(project, lang)
    except ProjectError as exc:
        _raise(exc)
    to_make = generate.lines_to_generate(db, project, language, "stale")
    summary = projects.language_summary(db, project, language)
    return {
        "language": language,
        "generate": len(to_make),
        "line_ids": [line.id for line in to_make],
        "reuse": summary["takes"]["ready"],
        "issues": summary["issues"],
    }


@router.post("/projects/{project_id}/export")
async def export_dub(project_id: str, body: ExportRequest, db: Session = Depends(get_db)):
    """Export MP4/WAV (as a job) or SRT/VTT/TXT (written at once)."""
    from ..services.dub import export as dub_export

    project = _project_or_404(db, project_id)
    try:
        language = body.language
        needs_target = body.text != "source" or body.format in dub_export.MEDIA_FORMATS
        if needs_target and not (body.original_only and body.format == "mp4"):
            language = _target_language(project, body.language)
        if body.format in dub_export.TEXT_FORMATS:
            record = dub_export.export_text(
                db, project, language=language, fmt=body.format, text=body.text,
                speaker_prefix=body.speaker_prefix, output_path=body.output_path, overwrite=body.overwrite,
            )
            return {"export": _export_payload(record), "job": None}
        if body.original_only and body.format != "mp4":
            raise ProjectError("Only MP4 can be exported with the original audio alone.", code="bad_option")
        if body.format == "mp4" and not (project.media_info or {}).get("video"):
            raise ProjectError("This project has no video; export WAV instead.", code="no_video")
        dest = dub_export.resolve_destination(project, language, body.format, body.output_path, body.overwrite)
    except ProjectError as exc:
        _raise(exc)
    steps = ["export"] if body.original_only else ["fit", "export"]
    params = {**body.model_dump(), "path": str(dest)}
    job = jobs.submit(db, project.id, "export", steps, language=language, params=params)
    return {"export": None, "job": jobs.job_payload(job)}


def _export_payload(record) -> dict:
    return {
        "id": record.id,
        "project_id": record.project_id,
        "format": record.format,
        "languages": record.languages,
        "path": record.path,
        "size": record.size,
        "created_at": record.created_at,
        "url": f"/dub/exports/{record.id}/file",
    }


@router.get("/exports/{export_id}")
async def get_export(export_id: str, db: Session = Depends(get_db)):
    from ..database import DubExport

    record = db.get(DubExport, export_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Export not found")
    return _export_payload(record)


@router.get("/exports/{export_id}/file")
async def download_export(export_id: str, db: Session = Depends(get_db)):
    """The exported file, always as an attachment."""
    from ..services.dub import export as dub_export

    path = dub_export.export_file(db, export_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Export file not found")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream",
                        headers={"X-Content-Type-Options": "nosniff"},
                        content_disposition_type="attachment")


@router.get("/projects/{project_id}/speakers")
async def list_speakers(project_id: str, db: Session = Depends(get_db)):
    _project_or_404(db, project_id)
    return {"speakers": [projects.speaker_payload(s) for s in projects.speakers_of(db, project_id)]}


@router.patch("/projects/{project_id}/speakers/{speaker_id}")
async def update_speaker(project_id: str, speaker_id: str, body: SpeakerPatch, db: Session = Depends(get_db)):
    from ..database import DubSpeaker, VoiceProfile

    _project_or_404(db, project_id)
    speaker = db.get(DubSpeaker, speaker_id)
    if speaker is None or speaker.project_id != project_id:
        raise HTTPException(status_code=404, detail="Speaker not found")
    if body.name is not None:
        speaker.name = body.name.strip()
    if body.profile_id is not None:
        if db.get(VoiceProfile, body.profile_id) is None:
            raise HTTPException(status_code=404, detail="Voice not found")
        speaker.profile_id = body.profile_id
    if body.voice_mode is not None:
        if body.voice_mode == "library" and not speaker.profile_id:
            raise HTTPException(status_code=400, detail="Pick a voice from your library first.")
        speaker.voice_mode = body.voice_mode
    if body.gain_db is not None:
        speaker.gain_db = body.gain_db
    db.commit()
    return projects.speaker_payload(speaker)


@router.post("/projects/{project_id}/speakers/{speaker_id}/save-voice")
async def save_speaker_voice(project_id: str, speaker_id: str, body: SaveVoiceRequest, db: Session = Depends(get_db)):
    """Promote the speaker's clone to a normal profile in the Voices list."""
    from ..database import DubSpeaker
    from ..services.dub import voice

    project = _project_or_404(db, project_id)
    speaker = db.get(DubSpeaker, speaker_id)
    if speaker is None or speaker.project_id != project_id:
        raise HTTPException(status_code=404, detail="Speaker not found")
    try:
        profile = await voice.save_as_voice(db, project, speaker, body.name.strip())
    except ProjectError as exc:
        _raise(exc)
    return {"profile_id": profile.id, "name": profile.name, "speaker": projects.speaker_payload(speaker)}


@router.get("/projects/{project_id}/media/{kind}")
async def get_media(project_id: str, kind: str, lang: str | None = None, line: str | None = None,
                    db: Session = Depends(get_db)):
    """Project media for the player (source, proxy, thumbnail, vocals, background,
    mix?lang=, take?lang=&line=). Supports HTTP range requests."""
    project = _project_or_404(db, project_id)
    path = projects.media_file(project, kind, lang, line, db=db)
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
                yield {"event": event["event"], "data": json.dumps(event["data"], default=str)}
        finally:
            events.unsubscribe(queue)

    return EventSourceResponse(stream())
