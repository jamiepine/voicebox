"""Dub projects, lines and translations: create, read, edit, delete."""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.orm import Session

from ... import config
from ...database import DubExport, DubJob, DubLine, DubLineTranslation, DubProject, DubSpeaker
from ...utils import media
from . import jobs, store
from .schemas import CONSENT_TEXT, DubLinesPatch, DubOptions, DubProjectCreate, DubProjectPatch

logger = logging.getLogger(__name__)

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
    options = dict(project.options or {})
    if options.get("translation_model") not in DubOptions.model_fields["translation_model"].annotation.__args__:
        options.pop("translation_model", None)
    return DubOptions.model_validate(options)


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
    from . import pipeline

    steps = pipeline.analyze_steps(project, has_subtitles=body.subtitles is not None)
    if body.auto_generate:
        target_srt = params.get("subtitles", {}).get("role") == "target"
        steps += pipeline.dub_steps(targets, translate_first=not target_srt)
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
    _delete_line_takes(db, project.id, db.query(DubLineTranslation)
                       .filter(DubLineTranslation.project_id == project.id).all())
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
    if any(j.kind == "export" and j.status == "done" for j in latest):
        return "done"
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
        payload["languages"] = {lang: language_summary(db, project, lang) for lang in project.target_languages or []}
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


def translation_payload(row: DubLineTranslation | None, take_state: str = "none") -> dict | None:
    if row is None:
        return None
    return {
        "take_state": take_state,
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


LINE_ISSUES = ("overflow", "tight", "translation_failed", "synthesis_failed", "missing_voice",
               "empty_translation", "wrong_language", "check_translation", "low_confidence")


# Shown on the row but not counted as something to fix.
WARNING_ISSUES = frozenset({"tight"})


def line_issues(line: DubLine, row: DubLineTranslation | None, take_state: str, language: str | None) -> list[str]:
    issues = []
    if "low_confidence" in (line.flags or []):
        issues.append("low_confidence")
    if not language:
        return issues
    if row is None or not row.text.strip():
        if line.source_text.strip():
            issues.append("translation_failed" if row is not None and row.status == "failed" else "empty_translation")
        return issues
    if "wrong_language" in (row.flags or []):
        issues.append("wrong_language")
    if "length_mismatch" in (row.flags or []):
        issues.append("check_translation")
    if take_state == "failed":
        issues.append("missing_voice" if row.take_error and "no voice" in row.take_error else "synthesis_failed")
    if row.fit_status == "overflow" and not row.allow_overlap and take_state == "ready":
        issues.append("overflow")
    elif row.fit_status == "tight" and take_state == "ready":
        issues.append("tight")
    return issues


def line_payload(line: DubLine, translation: DubLineTranslation | None, take_state: str = "none",
                 language: str | None = None) -> dict:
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
        "translation": translation_payload(translation, take_state),
        "issues": line_issues(line, translation, take_state, language),
    }


def _take_states(db: Session, project: DubProject, language: str | None, lines, translations) -> dict[str, str]:
    if not language:
        return {}
    from .generate import current_fingerprints, take_state

    current = current_fingerprints(db, project, language)
    return {line.id: take_state(translations.get(line.id), current.get(line.id)) for line in lines}


def lines_payload(db: Session, project: DubProject, language: str | None, only_issues: bool = False) -> list[dict]:
    lines = lines_of(db, project.id)
    translations = translations_of(db, project.id, language) if language else {}
    states = _take_states(db, project, language, lines, translations)
    rows = [
        line_payload(line, translations.get(line.id), states.get(line.id, "none"), language) for line in lines
    ]
    if not only_issues:
        return rows
    return [row for row in rows if any(issue not in WARNING_ISSUES for issue in row["issues"])]


def language_summary(db: Session, project: DubProject, language: str) -> dict:
    lines = lines_of(db, project.id)
    translations = translations_of(db, project.id, language)
    states = _take_states(db, project, language, lines, translations)
    issues: dict[str, int] = {}
    blocking = 0
    for line in lines:
        found = line_issues(line, translations.get(line.id), states.get(line.id, "none"), language)
        for issue in found:
            issues[issue] = issues.get(issue, 0) + 1
        blocking += any(issue not in WARNING_ISSUES for issue in found)
    counted = [s for s in states.values()]
    translated = sum(1 for row in translations.values() if row.text.strip())
    mix_ready = (project.artifacts or {}).get(f"mix_{language}") is not None
    return {
        "language": language,
        "lines": len(lines),
        "translated": translated,
        "takes": {state: counted.count(state) for state in ("ready", "stale", "failed", "queued", "none")},
        "issues": issues,
        "issue_count": blocking,
        "mixed": mix_ready,
    }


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
        merged = {**options_of(project).model_dump(), **patch.options}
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
    if not language and any(
        e.translation is not None or e.allow_overlap is not None or e.accept_suggestion for e in body.edits
    ):
        raise ProjectError("Say which language the translation edits are for.", code="language_required")
    if language is not None and language not in (project.target_languages or []):
        raise ProjectError("Pick one of the project's target languages.", code="language_required")
    by_id = {line.id: line for line in lines_of(db, project.id)}
    touched: list[DubLine] = []
    deleted: list[str] = []
    for edit in body.edits:
        line = by_id.get(edit.id)
        if line is None:
            raise ProjectError(f"Line {edit.id} isn't in this project.", status=404, code="line_not_found")
        if edit.delete:
            _delete_line_takes(db, project.id, db.query(DubLineTranslation)
                               .filter(DubLineTranslation.line_id == line.id).all())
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
        for position, line in enumerate(row for row in lines_of(db, project.id) if row.id not in deleted):
            line.position = position
    db.commit()
    translations = translations_of(db, project.id, language) if language else {}
    states = _take_states(db, project, language, touched, translations)
    return {
        "lines": [line_payload(line, translations.get(line.id), states.get(line.id, "none"), language)
                  for line in touched],
        "deleted": deleted,
        "stale": sum(1 for state in states.values() if state == "stale"),
    }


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
    take_ids = [
        row.generation_id for row in db.query(DubLineTranslation)
        .filter(DubLineTranslation.project_id == project.id, DubLineTranslation.generation_id.isnot(None))
    ]
    db.query(DubExport).filter(DubExport.project_id == project.id).delete()
    db.query(DubLineTranslation).filter(DubLineTranslation.project_id == project.id).delete()
    db.query(DubLine).filter(DubLine.project_id == project.id).delete()
    db.query(DubSpeaker).filter(DubSpeaker.project_id == project.id).delete()
    db.query(DubJob).filter(DubJob.project_id == project.id).delete()
    project_id = project.id
    db.delete(project)
    db.commit()
    _delete_takes_and_clones(db, project_id, take_ids)
    store.remove_project_dir(project_id)


def _delete_generations(db: Session, take_ids: list[str]) -> None:
    """Delete take generations and their audio, without committing."""
    from ...database import Generation
    from ...services.history import _delete_generation_children

    for generation_id in take_ids:
        gen = db.get(Generation, generation_id)
        if gen is None:
            continue
        _delete_generation_children(generation_id, db, commit=False)
        path = config.resolve_storage_path(gen.audio_path) if gen.audio_path else None
        if path is not None and path.is_file():
            path.unlink(missing_ok=True)
        db.delete(gen)


def _delete_line_takes(db: Session, project_id: str, rows: list[DubLineTranslation]) -> None:
    """Schedule a removed line's takes (generation, audio, fitted copies) for deletion.

    Nothing is deleted until the session commits, so an edit batch that fails
    and rolls back keeps its takes. Fitted files resolve only inside the
    project's takes folder.
    """
    root = (store.dubs_root() / project_id / "takes").resolve()
    files = []
    for row in rows:
        for suffix in (".wav", ".fp"):
            path = (root / row.language / f"{row.line_id}{suffix}").resolve()
            if path.is_relative_to(root) and path.parent != root:
                files.append(path)
    doomed = db.info.setdefault("dub_doomed_takes", {"generations": [], "files": []})
    doomed["generations"].extend(row.generation_id for row in rows if row.generation_id)
    doomed["files"].extend(files)
    if not db.info.get("dub_doomed_hooked"):
        db.info["dub_doomed_hooked"] = True
        event.listen(db, "after_commit", _purge_doomed_takes)
        event.listen(db, "after_rollback", lambda session: session.info.pop("dub_doomed_takes", None))


def _purge_doomed_takes(session: Session) -> None:
    doomed = session.info.pop("dub_doomed_takes", None)
    if not doomed:
        return
    from ...database import session as db_session

    other = db_session.SessionLocal()
    try:
        _delete_generations(other, doomed["generations"])
        other.commit()
    except Exception as exc:
        other.rollback()
        logger.warning("Couldn't delete removed dub takes: %s", exc)
    finally:
        other.close()
    for path in doomed["files"]:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:  # e.g. a take preview still has it open on Windows
            logger.warning("Couldn't delete fitted take %s: %s", path, exc)


def _delete_takes_and_clones(db: Session, project_id: str, take_ids: list[str]) -> None:
    """Remove the dub's generations and its hidden clone profiles (a saved voice stays)."""
    from ...database import Generation, VoiceProfile

    _delete_generations(db, take_ids)
    db.commit()
    for profile in db.query(VoiceProfile).filter(VoiceProfile.dub_project_id == project_id).all():
        remaining = db.query(Generation).filter(Generation.profile_id == profile.id).count()
        if remaining:
            continue
        from ...database import ProfileSample

        for sample in db.query(ProfileSample).filter(ProfileSample.profile_id == profile.id).all():
            path = config.resolve_storage_path(sample.audio_path)
            if path is not None and path.is_file():
                path.unlink(missing_ok=True)
            db.delete(sample)
        db.delete(profile)
    db.commit()


# -- media ----------------------------------------------------------------------

MEDIA_TYPES = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
    ".webm": "video/webm", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".aac": "audio/aac",
    ".jpg": "image/jpeg",
}


def media_file(project: DubProject, kind: str, language: str | None = None, line_id: str | None = None,
               db: Session | None = None) -> Path | None:
    """Path for GET /dub/projects/{id}/media/{kind}. Read-only; takes resolve only inside the project."""
    if kind == "source":
        return store.source_path(project)
    if kind in ("mix", "take") and language not in (project.target_languages or []):
        return None
    if kind == "mix":
        return store.artifact_path(project, f"mix_{language}")
    if kind == "take":
        if db is None or not line_id:
            return None
        line = db.get(DubLine, line_id)
        if line is None or line.project_id != project.id:
            return None
        folder = (store.project_dir(project.id) / "takes" / language).resolve()
        path = (folder / f"{line.id}.wav").resolve()
        return path if path.parent == folder and path.is_file() else None
    if kind in ("proxy", "thumbnail", "analysis", "vocals", "background"):
        return store.artifact_path(project, kind)
    return None


def media_type(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
