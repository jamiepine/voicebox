"""Audiobook endpoints: zip import, chapter generation control, review and export."""

import asyncio
import logging
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from .. import models
from ..database import get_db
from ..services import audiobook
from ..utils.http import safe_content_disposition

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audiobook", tags=["audiobook"])

ZIP_MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 MB
ZIP_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, audiobook.AudiobookNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, audiobook.AudiobookConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


_DOMAIN_ERRORS = (audiobook.AudiobookNotFoundError, audiobook.AudiobookConflictError, ValueError)


@router.post("/import", response_model=models.AudiobookProjectDetail)
async def import_audiobook(
    file: UploadFile = File(...),
    profile_id: str | None = Form(None),
    name: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """Create a project from a zip of chapter folders, each holding one .docx script."""
    filename = file.filename or "script.zip"
    if Path(filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Upload a .zip file of chapter folders")

    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp_path = tmp.name
    try:
        with tmp:
            total_size = 0
            while chunk := await file.read(ZIP_UPLOAD_CHUNK_SIZE):
                total_size += len(chunk)
                if total_size > ZIP_MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large (max {ZIP_MAX_FILE_SIZE // (1024 * 1024)} MB)",
                    )
                tmp.write(chunk)

        project_id = await asyncio.to_thread(
            audiobook.import_zip,
            tmp_path,
            filename,
            profile_id=(profile_id or "").strip() or None,
            name=(name or "").strip() or None,
        )
    except HTTPException:
        raise
    except (ValueError, zipfile.BadZipFile) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Audiobook import failed")
        raise HTTPException(status_code=500, detail=f"Failed to import zip: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return audiobook.get_project_detail(project_id, db)


@router.get("/projects", response_model=list[models.AudiobookProjectSummary])
async def list_audiobook_projects(db: Session = Depends(get_db)):
    """List audiobook projects."""
    return audiobook.list_projects(db)


@router.get("/projects/{project_id}", response_model=models.AudiobookProjectDetail)
async def get_audiobook_project(project_id: str, db: Session = Depends(get_db)):
    """Project snapshot with chapter progress (cheap; polled while generating)."""
    try:
        return audiobook.get_project_detail(project_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.patch("/projects/{project_id}", response_model=models.AudiobookProjectDetail)
async def update_audiobook_project(
    project_id: str,
    data: models.AudiobookProjectUpdate,
    db: Session = Depends(get_db),
):
    """Update project fields and settings; text/plan setting changes replan not-started chapters."""
    try:
        # Re-sanitizing every not-started chapter is CPU-heavy; keep it off the event loop.
        return await asyncio.to_thread(audiobook.update_project, project_id, data, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/projects/{project_id}/reorder", response_model=models.AudiobookProjectDetail)
async def reorder_audiobook_chapters(
    project_id: str,
    data: models.AudiobookReorderRequest,
    db: Session = Depends(get_db),
):
    """Set the chapter order (every chapter id, in book order)."""
    try:
        return audiobook.reorder_chapters(project_id, data.chapter_ids, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.delete("/projects/{project_id}")
async def delete_audiobook_project(project_id: str, db: Session = Depends(get_db)):
    """Cancel a project's jobs and delete it with all its audio."""
    try:
        audiobook.delete_project(project_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)
    await asyncio.to_thread(audiobook.delete_project_files, project_id)
    return {"ok": True}


@router.post("/projects/{project_id}/start", response_model=models.AudiobookProjectDetail)
async def start_audiobook_project(
    project_id: str,
    data: models.AudiobookStartRequest | None = None,
    db: Session = Depends(get_db),
):
    """Queue chapters (default: all included, not completed). Resumes paused/interrupted chapters."""
    try:
        return audiobook.start(project_id, data.chapter_ids if data else None, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/projects/{project_id}/cancel", response_model=models.AudiobookProjectDetail)
async def cancel_audiobook_project(project_id: str, db: Session = Depends(get_db)):
    """Pause running chapters and unqueue queued ones; finished chunks are kept."""
    try:
        return audiobook.cancel(project_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.get("/projects/{project_id}/export")
async def export_audiobook_project(project_id: str, db: Session = Depends(get_db)):
    """Download a zip of the finished chapters (``NN - Title.wav`` / ``.mp3``)."""
    try:
        entries, filename = audiobook.prepare_export(project_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)

    zip_path = await asyncio.to_thread(audiobook.write_export_zip, entries)
    return FileResponse(
        zip_path,
        media_type="application/zip",
        headers={"Content-Disposition": safe_content_disposition("attachment", filename)},
        background=BackgroundTask(zip_path.unlink, missing_ok=True),
    )


@router.get("/chapters/{chapter_id}", response_model=models.AudiobookChapterDetail)
async def get_audiobook_chapter(chapter_id: str, db: Session = Depends(get_db)):
    """Chapter with source and clean text, sanitizer changes, warnings and chunks."""
    try:
        return audiobook.get_chapter_detail(chapter_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.patch("/chapters/{chapter_id}", response_model=models.AudiobookChapterDetail)
async def update_audiobook_chapter(
    chapter_id: str,
    data: models.AudiobookChapterUpdate,
    db: Session = Depends(get_db),
):
    """Rename a chapter or include/exclude it."""
    try:
        return audiobook.update_chapter(chapter_id, db, title=data.title, include=data.include)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.put("/chapters/{chapter_id}/text", response_model=models.AudiobookChapterDetail)
async def update_audiobook_chapter_text(
    chapter_id: str,
    data: models.AudiobookChapterTextUpdate,
    db: Session = Depends(get_db),
):
    """Replace the clean script and replan; drops the chapter's audio. 409 while it is generating."""
    try:
        return await asyncio.to_thread(audiobook.update_chapter_text, chapter_id, data.clean_text, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/chapters/{chapter_id}/start", response_model=models.AudiobookChapterDetail)
async def start_audiobook_chapter(chapter_id: str, db: Session = Depends(get_db)):
    """Queue or resume one chapter."""
    try:
        return audiobook.start_chapter(chapter_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/chapters/{chapter_id}/restitch", response_model=models.AudiobookChapterDetail)
async def restitch_audiobook_chapter(chapter_id: str, db: Session = Depends(get_db)):
    """Re-master a fully generated chapter with the current gaps, stutter pauses, loudness, effects and format.

    Takes with stutters that were never aligned are transcribed once (Whisper) to place the pauses.
    """
    try:
        return await audiobook.restitch(chapter_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.put("/chapters/{chapter_id}/temperatures", response_model=models.AudiobookChapterDetail)
async def set_audiobook_chunk_temperatures(
    chapter_id: str,
    data: models.AudiobookTemperaturesUpdate,
    db: Session = Depends(get_db),
):
    """Set per-chunk temperatures (locks them); ``null`` unlocks a chunk back to its auto preset.

    Finished chunks whose temperature changes become dirty; ``regenerate-dirty`` re-records them.
    """
    try:
        return audiobook.set_chunk_temperatures(chapter_id, data.items, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/chapters/{chapter_id}/auto-temperature", response_model=models.AudiobookChapterDetail)
async def auto_audiobook_temperatures(chapter_id: str, db: Session = Depends(get_db)):
    """Re-run the expressiveness pass for the chapter's unlocked chunks."""
    try:
        return audiobook.apply_auto_temperatures(chapter_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.post("/chapters/{chapter_id}/regenerate-dirty", response_model=models.AudiobookChapterDetail)
async def regenerate_dirty_audiobook_chunks(chapter_id: str, db: Session = Depends(get_db)):
    """Queue the chunks whose temperature changed since their take, then restitch. 409 while generating."""
    try:
        return audiobook.regenerate_dirty(chapter_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.get("/chapters/{chapter_id}/audio")
async def get_audiobook_chapter_audio(
    chapter_id: str,
    audio_format: str = Query("wav", alias="format", pattern="^(wav|mp3)$"),
    db: Session = Depends(get_db),
):
    """Stream the stitched chapter (``?format=mp3`` when an MP3 was produced)."""
    try:
        path = audiobook.get_chapter_audio_path(chapter_id, audio_format, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)
    return FileResponse(
        path,
        media_type="audio/mpeg" if audio_format == "mp3" else "audio/wav",
        headers={
            "Content-Disposition": safe_content_disposition("inline", path.name),
            # Restitching rewrites the same file name.
            "Cache-Control": "no-cache",
        },
    )


@router.post("/chunks/{chunk_id}/regenerate", response_model=models.AudiobookChunk)
async def regenerate_audiobook_chunk(
    chunk_id: str,
    data: models.AudiobookChunkRegenerateRequest | None = None,
    db: Session = Depends(get_db),
):
    """Regenerate one chunk (optionally with edited text / a new seed).

    The work runs on the serial generation queue as ``audiobook-chunk:<id>``;
    this request waits for it (up to 15 minutes) and returns the updated
    chunk. If it is still queued or generating when the wait ends, the chunk
    comes back with ``status: "pending"`` and the job keeps running; poll
    ``GET /audiobook/chapters/{id}`` for the result. A completed chapter is
    restitched automatically after a successful regeneration. 409 while the
    chunk's chapter is queued or running.
    """
    try:
        return await audiobook.regenerate_chunk(
            chunk_id,
            db,
            text=data.text if data else None,
            seed=data.seed if data else None,
        )
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)


@router.get("/chunks/{chunk_id}/audio")
async def get_audiobook_chunk_audio(chunk_id: str, db: Session = Depends(get_db)):
    """Stream one generated chunk."""
    try:
        path = audiobook.get_chunk_audio_path(chunk_id, db)
    except _DOMAIN_ERRORS as e:
        raise _http_error(e)
    return FileResponse(
        path,
        media_type="audio/wav",
        headers={
            "Content-Disposition": safe_content_disposition("inline", path.name),
            # Regeneration rewrites the same file name.
            "Cache-Control": "no-cache",
        },
    )
