"""Dub projects, lines and translations: create, read, edit, delete."""

from __future__ import annotations

import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from ... import config
from ...database import DubExport, DubJob, DubLine, DubLineTranslation, DubProject, DubSpeaker
from ...utils import media
from . import jobs, pipeline, store
from .schemas import CONSENT_TEXT, DubLinesPatch, DubOptions, DubProjectCreate, DubProjectPatch

SPEAKER_COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899", "#84cc16"]
LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})?$")


class ProjectError(ValueError):
    """A request the project can't satisfy; ``status`` is the HTTP status to use."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid"):
        super().__init__(message)
        self.status = status
        self.code = code


def _clean_languages(codes: list[str]) -> list[str]:
    seen: list[str] = []
    for code in codes:
        code = (code or "").strip()
        if not code:
            continue
        if not LANGUAGE_CODE.match(code):
            raise ProjectError(f"'{code}' isn't a language code like 'es' or 'pt-BR'.")
        if code not in seen:
            seen.append(code)
    return seen


def _source_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in media.VIDEO_EXTS:
        return "video"
    if ext in media.AUDIO_EXTS:
        return "audio"
    if ext in media.SUBTITLE_EXTS:
        return "subtitles"
    raise ProjectError(
        f"Voicebox can't dub {ext or 'this'} files. Use a video (mp4, mov, mkv, webm, m4v), "
        "audio (wav, mp3, m4a, flac, ogg) or subtitles (srt, vtt).",
        code="unsupported",
    )


def get_project(db: Session, project_id: str) -> DubProject:
    project = db.get(DubProject, project_id)
    if project is None:
        raise ProjectError("Dub project not found", status=404, code="not_found")
    return project


def options_of(project: DubProject) -> DubOptions:
    return DubOptions.model_validate(project.options or {})


def create_project(
    db: Session,
    body: DubProjectCreate,
    *,
    upload_name: str | None = None,
    upload_path: Path | None = None,
) -> tuple[DubProject, DubJob]:
    """Create a project from a local path or an already-saved upload, with its analyze job.

    Blocking (it may copy the source), so call it off the event loop. The
    project, its speaker and the job are committed together; hand the returned
    job to :func:`jobs.enqueue` afterwards. Models only run once the job does.
    """
    if not body.consent:
        raise ProjectError(
            "Confirm you have the right to use and clone the voices in this media.",
            code="consent_required",
        )
    targets = _clean_languages(body.target_languages)
    if not targets:
        raise ProjectError("Pick at least one target language.", code="no_targets")
    source_language = body.source_language or None
    if source_language:
        _clean_languages([source_language])

    if upload_path is not None:
        src = upload_path
        display_name = upload_name or upload_path.name
    elif body.path:
        src = Path(body.path).expanduser()
        if not src.is_file():
            raise ProjectError(f"File not found: {src}", status=404, code="not_found")
        display_name = src.name
    else:
        raise ProjectError("Send a file or a local path.", code="no_source")

    kind = _source_kind(Path(display_name))
    options = body.options
    if kind == "subtitles" and options.voice == "clone":
        raise ProjectError(
            "A subtitles-only project has no audio to clone. Pick a voice from your library.",
            code="voice_required",
        )
    if options.voice == "library" and not options.voice_profile_id:
        raise ProjectError("Pick a voice from your library.", code="voice_required")
    if kind == "subtitles" and not source_language:
        raise ProjectError("Say which language the subtitles are in.", code="source_language_required")

    if kind == "subtitles" and body.subtitles is not None:
        raise ProjectError(
            "A subtitles project takes its cues from the file itself; send the other subtitles after it's created.",
            code="bad_subtitles",
        )
    if body.subtitles is not None:
        from .subtitles import parse

        if body.subtitles.role == "target" and body.subtitles.language not in targets:
            raise ProjectError("Say which target language the subtitles are in.", code="language_required")
        if not parse(body.subtitles.text):
            raise ProjectError("No subtitle cues were found in that file.", code="bad_subtitles")

    project_id = str(uuid.uuid4())
    folder = store.project_dir(project_id)
    try:
        if upload_path is not None:
            dest = folder / f"source{Path(display_name).suffix.lower()}"
            shutil.move(str(upload_path), dest)
            source_path, copied = config.to_storage_path(dest), True
        elif body.copy_source:
            dest = folder / f"source{src.suffix.lower()}"
            shutil.copy2(src, dest)
            source_path, copied = config.to_storage_path(dest), True
        else:
            dest = src.resolve()
            source_path, copied = str(dest), False
        source_fingerprint = store.file_fingerprint(dest)
    except OSError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise ProjectError(f"Couldn't read the source file: {exc}", code="source_unreadable") from exc

    project = DubProject(
        id=project_id,
        source_path=source_path,
        source_copied=copied,
        source_fingerprint=source_fingerprint,
        name=(body.name or Path(display_name).stem)[:200],
        source_kind=kind,
        source_language=source_language,
        target_languages=targets,
        options=options.model_dump(),
        artifacts={},
        glossary=[],
        warnings=[],
        consent_at=datetime.now(UTC),
        consent_text=CONSENT_TEXT,
    )
    if body.subtitles is not None:
        sub = body.subtitles
        sub_path = folder / f"subtitles_{sub.role}.srt"
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        sub_path.write_bytes(sub.text.encode("utf-8"))  # no newline translation: the size stays what was validated
        store.record_artifact(project, "subtitles_in", sub_path, store.fingerprint(sub.text))

    params: dict = {"auto_generate": bool(body.auto_generate)}
    if kind == "subtitles":
        role = body.subtitles_role
        params["subtitles"] = {"role": role, "language": targets[0] if role == "target" else source_language}
    elif body.subtitles is not None:
        sub = body.subtitles
        params["subtitles"] = {"role": sub.role, "language": sub.language if sub.role == "target" else source_language}
    steps = pipeline.analyze_steps(project, has_subtitles=body.subtitles is not None)
    try:
        db.add(project)
        db.add(DubSpeaker(project_id=project_id, label="S1", name="Speaker 1", color=SPEAKER_COLORS[0]))
        job = jobs.add_job(db, project_id, "analyze", steps, params=params)
        db.commit()
    except Exception:
        db.rollback()
        shutil.rmtree(folder, ignore_errors=True)
        raise
    db.refresh(project)
    db.refresh(job)
    return project, job


def speakers_of(db: Session, project_id: str) -> list[DubSpeaker]:
    return db.query(DubSpeaker).filter(DubSpeaker.project_id == project_id).order_by(DubSpeaker.label).all()


def lines_of(db: Session, project_id: str) -> list[DubLine]:
    return (
        db.query(DubLine)
        .filter(DubLine.project_id == project_id)
        .order_by(DubLine.position, DubLine.start)
        .all()
    )


def translations_of(db: Session, project_id: str, language: str) -> dict[str, DubLineTranslation]:
    rows = (
        db.query(DubLineTranslation)
        .filter(DubLineTranslation.project_id == project_id, DubLineTranslation.language == language)
        .all()
    )
    return {row.line_id: row for row in rows}


def translation_for(db: Session, line: DubLine, language: str) -> DubLineTranslation:
    row = (
        db.query(DubLineTranslation)
        .filter(DubLineTranslation.line_id == line.id, DubLineTranslation.language == language)
        .first()
    )
    if row is None:
        row = DubLineTranslation(project_id=line.project_id, line_id=line.id, language=language, text="")
        db.add(row)
        db.flush()
    return row


def replace_lines(db: Session, project: DubProject, rows: list[dict]) -> list[DubLine]:
    """Swap the project's lines for ``rows`` (start, end, text, words?, flags?).

    Every translation and take goes with them, so this only runs while the
    transcript is being (re)built, before anything was translated by hand.
    """
    speakers = speakers_of(db, project.id)
    speaker = speakers[0] if speakers else None
    db.query(DubLineTranslation).filter(DubLineTranslation.project_id == project.id).delete()
    db.query(DubLine).filter(DubLine.project_id == project.id).delete()
    created: list[DubLine] = []
    for position, row in enumerate(sorted(rows, key=lambda r: (r["start"], r["end"]))):
        line = DubLine(
            project_id=project.id,
            position=position,
            start=round(float(row["start"]), 3),
            end=round(float(row["end"]), 3),
            speaker_id=row.get("speaker_id") or (speaker.id if speaker else None),
            source_text=str(row.get("text") or "").strip(),
            words=row.get("words"),
            flags=list(row.get("flags") or []),
        )
        db.add(line)
        created.append(line)
    db.flush()
    return created


# -- payloads -----------------------------------------------------------------


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()


def project_status(db: Session, project: DubProject, latest: list[DubJob]) -> str:
    active = [j for j in latest if j.status in jobs.ACTIVE_STATUSES]
    if active:
        kind = active[-1].kind
        return {"analyze": "preparing", "generate": "generating", "export": "exporting"}.get(kind, "working")
    if latest:
        last = latest[0]
        if last.status == "interrupted":
            return "interrupted"
        if last.status == "failed":
            return "needs_attention"
    line_count = db.query(DubLine).filter(DubLine.project_id == project.id).count()
    if line_count == 0:
        analyzed = any(j.kind == "analyze" and j.status == "done" for j in latest)
        return "empty" if analyzed else "new"
    return "ready"


def media_summary(project: DubProject) -> dict:
    info = project.media_info or {}
    video = info.get("video") or None
    available = [name for name in ("source", "proxy", "thumbnail") if media_file(project, name) is not None]
    return {
        "duration": info.get("duration"),
        "size": info.get("size"),
        "has_video": bool(video),
        "width": video.get("width") if video else None,
        "height": video.get("height") if video else None,
        "video_codec": video.get("codec") if video else None,
        "web_playable": (video or {}).get("codec") in media.WEB_VIDEO_CODECS if video else True,
        "available": available,
    }


def project_payload(db: Session, project: DubProject, *, detail: bool = False) -> dict:
    latest = jobs.latest_jobs(db, project.id, limit=10)
    source_missing = project.source_kind != "subtitles" and store.source_path(project) is None
    payload = {
        "id": project.id,
        "name": project.name,
        "source_kind": project.source_kind,
        "source_path": project.source_path,
        "source_missing": source_missing,
        "source_copied": bool(project.source_copied),
        "source_language": project.source_language,
        "detected_language": project.detected_language,
        "target_languages": list(project.target_languages or []),
        "options": options_of(project).model_dump(),
        "status": project_status(db, project, latest),
        "media": media_summary(project),
        "line_count": db.query(DubLine).filter(DubLine.project_id == project.id).count(),
        "consent_at": _iso(project.consent_at),
        "created_at": _iso(project.created_at),
        "updated_at": _iso(project.updated_at),
        "active_job": next(
            (jobs.job_payload(j) for j in latest if j.status in jobs.ACTIVE_STATUSES), None
        ),
        "last_job": jobs.job_payload(latest[0]) if latest else None,
    }
    if detail:
        payload["glossary"] = list(project.glossary or [])
        payload["speakers"] = [speaker_payload(s) for s in speakers_of(db, project.id)]
        payload["jobs"] = [jobs.job_payload(j) for j in latest]
        payload["warnings"] = project_warnings(project)
    return payload


def project_warnings(project: DubProject) -> list[dict]:
    return list(project.warnings or [])


def add_warning(project: DubProject, code: str, message: str) -> None:
    items = [w for w in project.warnings or [] if w.get("code") != code]
    project.warnings = [*items, {"code": code, "message": message}]


def clear_warning(project: DubProject, code: str) -> None:
    project.warnings = [w for w in project.warnings or [] if w.get("code") != code]


def speaker_payload(speaker: DubSpeaker) -> dict:
    return {
        "id": speaker.id,
        "label": speaker.label,
        "name": speaker.name,
        "color": speaker.color,
        "voice_mode": speaker.voice_mode,
        "profile_id": speaker.profile_id,
        "clone_profile_id": speaker.clone_profile_id,
        "engine": speaker.engine,
        "model_size": speaker.model_size,
        "gain_db": speaker.gain_db,
        "reference": speaker.reference,
    }


def translation_payload(row: DubLineTranslation | None) -> dict | None:
    if row is None:
        return None
    return {
        "language": row.language,
        "text": row.text,
        "origin": row.origin,
        "budget_chars": row.budget_chars,
        "status": row.status,
        "error": row.error,
        "flags": list(row.flags or []),
        "suggestion": row.suggestion,
        "allow_overlap": bool(row.allow_overlap),
        "generation_id": row.generation_id,
        "take_status": row.take_status,
        "take_error": row.take_error,
        "take_duration": row.take_duration,
        "slot_seconds": row.slot_seconds,
        "fit_ratio": row.fit_ratio,
        "fit_factor": row.fit_factor,
        "fit_status": row.fit_status,
    }


def line_payload(line: DubLine, translation: DubLineTranslation | None) -> dict:
    return {
        "id": line.id,
        "position": line.position,
        "start": line.start,
        "end": line.end,
        "speaker_id": line.speaker_id,
        "source_text": line.source_text,
        "words": line.words,
        "locked": bool(line.locked),
        "direction": line.direction,
        "voice_profile_id": line.voice_profile_id,
        "flags": list(line.flags or []),
        "translation": translation_payload(translation),
    }


def lines_payload(db: Session, project: DubProject, language: str | None) -> list[dict]:
    lines = lines_of(db, project.id)
    translations = translations_of(db, project.id, language) if language else {}
    return [line_payload(line, translations.get(line.id)) for line in lines]


# -- edits ----------------------------------------------------------------------


def update_project(db: Session, project: DubProject, patch: DubProjectPatch) -> DubProject:
    if patch.name is not None:
        project.name = patch.name.strip() or project.name
    if patch.source_language is not None:
        if patch.source_language:
            _clean_languages([patch.source_language])
        project.source_language = patch.source_language or None
    if patch.target_languages is not None:
        targets = _clean_languages(patch.target_languages)
        if not targets:
            raise ProjectError("Keep at least one target language.", code="no_targets")
        project.target_languages = targets
    if patch.options is not None:
        merged = {**(project.options or {}), **patch.options}
        project.options = DubOptions.model_validate(merged).model_dump()
    if patch.glossary is not None:
        project.glossary = [entry.model_dump() for entry in patch.glossary]
    if patch.source_path is not None:
        relink(db, project, patch.source_path)
    db.commit()
    db.refresh(project)
    return project


def relink(db: Session, project: DubProject, path: str) -> None:
    """Point a project whose source moved at the file's new location.

    The file must be the same one (same fingerprint), so every artifact stays valid.
    """
    src = Path(path).expanduser()
    if not src.is_file():
        raise ProjectError(f"File not found: {src}", status=404, code="not_found")
    if (_source_kind(src) == "subtitles") != (project.source_kind == "subtitles"):
        raise ProjectError("That isn't the same kind of file this project was made from.", code="fingerprint_mismatch")
    if not project.source_fingerprint:
        raise ProjectError("This project's original file was never identified, so a moved copy can't be "
                           "verified. Start a new dub from it instead.", code="fingerprint_unknown")
    if store.file_fingerprint(src) != project.source_fingerprint:
        raise ProjectError("That isn't the same file this project was made from.", code="fingerprint_mismatch")
    project.source_path = str(src.resolve())


def patch_lines(db: Session, project: DubProject, body: DubLinesPatch) -> dict:
    """Apply a batch of row edits. Returns the edited lines."""
    language = body.language
    if any(e.translation is not None or e.allow_overlap is not None or e.accept_suggestion for e in body.edits):
        if not language:
            raise ProjectError("Say which language the translation edits are for.", code="language_required")
    by_id = {line.id: line for line in lines_of(db, project.id)}
    touched: list[DubLine] = []
    deleted: list[str] = []
    for edit in body.edits:
        line = by_id.get(edit.id)
        if line is None:
            raise ProjectError(f"Line {edit.id} isn't in this project.", status=404, code="line_not_found")
        if edit.delete:
            db.query(DubLineTranslation).filter(DubLineTranslation.line_id == line.id).delete()
            db.delete(line)
            deleted.append(line.id)
            continue
        if edit.source_text is not None:
            line.source_text = edit.source_text.strip()
        if edit.start is not None:
            line.start = round(edit.start, 3)
        if edit.end is not None:
            line.end = round(edit.end, 3)
        if line.end <= line.start:
            raise ProjectError("A line must end after it starts.", code="bad_times")
        if edit.locked is not None:
            line.locked = edit.locked
        if edit.direction is not None:
            line.direction = edit.direction.strip() or None
        if language and (edit.translation is not None or edit.allow_overlap is not None or edit.accept_suggestion):
            row = translation_for(db, line, language)
            if edit.accept_suggestion and row.suggestion:
                row.text = row.suggestion
                row.suggestion = None
                row.origin = "manual"
                row.status = "ready"
                row.error = None
                row.flags = []
            if edit.translation is not None:
                row.text = edit.translation.strip()
                row.origin = "manual"
                row.status = "ready" if row.text else "none"
                row.error = None
                row.flags = []
                row.suggestion = None
            if edit.allow_overlap is not None:
                row.allow_overlap = edit.allow_overlap
        touched.append(line)
    if deleted:
        for position, line in enumerate(l for l in lines_of(db, project.id) if l.id not in deleted):
            line.position = position
    db.commit()
    translations = translations_of(db, project.id, language) if language else {}
    return {"lines": [line_payload(line, translations.get(line.id)) for line in touched], "deleted": deleted}


def import_source_subtitles(db: Session, project: DubProject, text: str, force: bool = False,
                            preview: bool = False) -> dict:
    """Replace the lines with source-language subtitle cues (skips transcription).

    ``preview`` only reports what the import would do and changes nothing.
    """
    from .subtitles import parse
    from .transcribe import lines_from_cues

    cues = parse(text)
    if not cues:
        raise ProjectError("No subtitle cues were found in that file.", code="bad_subtitles")
    has_work = (
        db.query(DubLineTranslation)
        .filter(DubLineTranslation.project_id == project.id, DubLineTranslation.text != "")
        .count()
    )
    if preview:
        return {"lines": len(cues), "replaces": len(lines_of(db, project.id)), "translations": has_work,
                "preview": True}
    if any(job.kind == "analyze" for job in jobs.active_jobs(db, project.id)):
        raise ProjectError("The project is still being analyzed, which would replace these lines. "
                           "Cancel it or wait for it to finish, then import.", status=409, code="analysis_running")
    if has_work and not force:
        raise ProjectError(
            "Importing source subtitles replaces every line and its translations.",
            status=409,
            code="would_replace_translations",
        )
    count = lines_from_cues(db, project, cues, "source", None)
    store.record_artifact(project, "lines", store.project_dir(project.id), store.fingerprint("import", text))
    # An older analysis job resumed later must not replace these lines with its transcript.
    store.record_artifact(project, "lines_imported", store.project_dir(project.id), store.fingerprint("import", text))
    clear_warning(project, "no_speech")
    db.commit()
    return {"lines": count, "preview": False}


def delete_project(db: Session, project: DubProject) -> None:
    """Delete the project, its rows and its folder. A source outside the folder is kept."""
    for job in jobs.active_jobs(db, project.id):
        jobs.cancel(db, job.id)
    if jobs.running_job_id() in {j.id for j in jobs.active_jobs(db, project.id)}:
        raise ProjectError("A job is still stopping; try again in a moment.", status=409, code="busy")
    db.query(DubExport).filter(DubExport.project_id == project.id).delete()
    db.query(DubLineTranslation).filter(DubLineTranslation.project_id == project.id).delete()
    db.query(DubLine).filter(DubLine.project_id == project.id).delete()
    db.query(DubSpeaker).filter(DubSpeaker.project_id == project.id).delete()
    db.query(DubJob).filter(DubJob.project_id == project.id).delete()
    project_id = project.id
    db.delete(project)
    db.commit()
    store.remove_project_dir(project_id)


# -- media ----------------------------------------------------------------------

MEDIA_TYPES = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
    ".webm": "video/webm", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".aac": "audio/aac",
    ".jpg": "image/jpeg",
}


def media_file(project: DubProject, kind: str) -> Path | None:
    """Path for GET /dub/projects/{id}/media/{kind}."""
    if kind == "source":
        return store.source_path(project)
    if kind in ("proxy", "thumbnail", "analysis", "vocals", "background"):
        return store.artifact_path(project, kind)
    return None


def media_type(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
