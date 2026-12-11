"""MCP tools for dubbing a video: start, status, lines and export.

Thin wrappers over the dub service (the same code the /dub routes run).
Failures are a ``ToolError`` carrying OpenAI's error envelope, like
``agent_tools``. Long work runs as a dub job: a tool returns at once and
the agent polls ``voicebox_dub_status``.

Independent implementation; mirrors VoiceStudio behaviour only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP
from sqlalchemy.orm import Session

from ..database import DubExport, DubJob, DubProject, get_db, session as db_session
from .agent_tools import tool_error
from .context import request_is_loopback
from .resolve import resolve_profile

# How long voicebox_dub_export waits for an MP4/WAV export before handing back the job to poll.
EXPORT_WAIT_SECONDS = 25.0

# Rough CPU speeds measured on a 4-core x86 machine, in seconds of work per second of media.
_CPU_SECONDS_PER_MEDIA_SECOND = {"analyze": 1.2, "translate": 1.0, "generate": 6.0}


def _err(exc) -> Exception:
    return tool_error(str(exc), code=getattr(exc, "code", "dub_error"))


def _project(db: Session, project_id: str) -> DubProject:
    from ..services.dub import projects
    from ..services.dub.projects import ProjectError

    try:
        return projects.get_project(db, project_id)
    except ProjectError as exc:
        raise tool_error(str(exc), code=exc.code, param="project_id") from exc


def _language(project: DubProject, language: str | None) -> str:
    """The project's own spelling of ``language`` (tags match case-insensitively, so pt-br finds pt-BR)."""
    targets = list(project.target_languages or [])
    if language is None:
        if len(targets) == 1:
            return targets[0]
        raise tool_error(
            f"Pass `language`: this project dubs into {', '.join(targets) or 'no language yet'}.",
            code="language_required",
            param="language",
        )
    if language.strip() in targets:
        return language.strip()
    wanted = language.strip().lower().replace("_", "-")
    for target in targets:
        if target.lower() == wanted:
            return target
    raise tool_error(
        f"'{language}' isn't a target of this project. Targets: {', '.join(targets)}.",
        code="unknown_language",
        param="language",
    )


def _readiness(project: DubProject | None = None) -> list[dict[str, str]]:
    """Problems that stop or degrade a dub, each with a fix hint. Touches disk: call it in a thread."""
    from ..routes.dub import _whisper_status
    from ..services.dub import models as dub_models, translate
    from ..utils import media

    problems = []
    if not media.available():
        problems.append({"problem": "ffmpeg_missing", "fix": "Install ffmpeg or reinstall Voicebox; the app bundles it."})
    if not _whisper_status()["ready"]:
        problems.append({
            "problem": "speech_recognition_missing",
            "fix": 'Download a Whisper model in Voicebox → Models, or POST /models/download {"model_name": "whisper-turbo"}.',
        })
    separation = dub_models.status(dub_models.SEPARATOR_STANDARD)
    wants_bed = project is None or (project.options or {}).get("background", "separate") == "separate"
    if wants_bed and not separation["installed"]:
        problems.append({
            "problem": "separation_missing",
            "fix": f"Background separation isn't installed, so the dub uses voice-over (the original ducked). "
            f"Install it in Voicebox → Models → Dubbing, or POST /dub/models/{dub_models.SEPARATOR_STANDARD}/install.",
        })
    llm = translate.llm_status()
    if llm.get("notice"):
        problems.append({"problem": "llm_builtin", "fix": llm["notice"]})
    return problems


def _estimate_seconds(duration: float | None, languages: int, auto_generate: bool) -> int | None:
    if not duration:
        return None
    try:
        import torch

        speedup = 4.0 if torch.cuda.is_available() or torch.backends.mps.is_available() else 1.0
    except Exception:
        speedup = 1.0
    rate = _CPU_SECONDS_PER_MEDIA_SECOND
    total = rate["analyze"]
    if auto_generate:
        total += languages * (rate["translate"] + rate["generate"])
    return int(duration * total / speedup)


def _duration(path: Path) -> float | None:
    from ..utils import media

    try:
        return media.probe(path).duration
    except media.MediaError:
        return None


def _status_payload(db: Session, project: DubProject, job_id: str | None = None) -> dict[str, Any]:
    """Blocking (readiness scans model caches): run it in a thread with its own session."""
    from ..services.dub import jobs, projects

    payload = projects.project_payload(db, project, detail=True)
    job = payload["active_job"] or payload["last_job"]
    languages = {}
    for code, summary in payload["languages"].items():
        languages[code] = {
            "translated": f"{summary['translated']}/{summary['lines']}",
            "takes": summary["takes"],
            "issues": summary["issues"],
            "issue_count": summary["issue_count"],
            "mixed": summary["mixed"],
        }
    records = (db.query(DubExport).filter(DubExport.project_id == project.id)
               .order_by(DubExport.created_at.desc()).all())
    exports = [{"path": r.path, "format": r.format, "languages": r.languages, "job_id": r.job_id} for r in records]
    asked = None
    if job_id is not None:
        found = db.get(DubJob, job_id)
        if found is None or found.project_id != project.id:
            raise tool_error(f"No job {job_id} in this project.", code="not_found", param="job_id")
        asked = {k: v for k, v in jobs.job_payload(found).items()
                 if k in ("id", "kind", "status", "language", "message", "error", "error_code", "result")}
    return {
        "project_id": project.id,
        "name": project.name,
        "status": payload["status"],
        "stage": job["stage"] if job else None,
        "stage_label": job["stage_label"] if job else None,
        "progress": job["progress"] if job else None,
        "job": {k: job[k] for k in ("id", "kind", "status", "language", "message", "error", "error_code")} if job else None,
        "line_count": payload["line_count"],
        "languages": languages,
        "issues_count": sum(lang["issue_count"] for lang in languages.values()),
        "warnings": payload["warnings"],
        "readiness": _readiness(project),
        "exports": exports,
        **({"requested_job": asked} if asked is not None else {}),
    }


def _status_in_worker(project_id: str, job_id: str | None) -> dict[str, Any]:
    db = db_session.SessionLocal()
    try:
        return _status_payload(db, _project(db, project_id), job_id)
    finally:
        db.close()


def register_dub_tools(mcp: FastMCP) -> None:
    """Attach the dubbing tools to the given FastMCP instance."""

    @mcp.tool(
        name="voicebox_dub_start",
        description=(
            "Start dubbing a local video or audio file into one or more languages. "
            "`path` is an absolute path on this machine (loopback callers only). "
            "`voice` is \"clone\" (clone the main speaker from the video) or a voice profile name. "
            "`consent` must be true: it records that you may clone the voice in the video. "
            "With `auto_generate` the whole pipeline runs (transcribe, translate, voice, fit, mix); "
            "otherwise it stops after analysis so the lines can be reviewed. "
            "Returns at once; poll voicebox_dub_status, then call voicebox_dub_export."
        ),
    )
    async def voicebox_dub_start(
        path: str,
        target_languages: list[str],
        consent: bool,
        source_language: str | None = None,
        speakers: int | None = None,
        keep_background: bool = True,
        voice: str = "clone",
        auto_generate: bool = False,
    ) -> dict[str, Any]:
        from ..routes.dub import create_and_enqueue
        from ..services.dub.projects import ProjectError
        from ..services.dub.schemas import DubOptions, DubProjectCreate

        if not request_is_loopback():
            raise tool_error("`path` is only available to loopback callers.", code="path_not_allowed", param="path")
        if not consent:
            raise tool_error(
                "Set `consent` to true to confirm you have the right to clone and dub the voices in this file.",
                code="consent_required",
                param="consent",
            )
        source = Path(path).expanduser()
        if not source.is_absolute():
            raise tool_error("`path` must be absolute.", code="invalid_path", param="path")
        if not source.is_file():
            raise tool_error(f"File not found: {path}", code="file_not_found", param="path")
        if speakers is not None and not 1 <= speakers <= 8:
            raise tool_error("`speakers` must be 1 to 8.", code="invalid_speakers", param="speakers")

        db = next(get_db())
        try:
            options: dict[str, Any] = {"background": "separate" if keep_background else "voice_only", "speakers": speakers}
            if voice.strip().lower() != "clone":
                profile = resolve_profile(voice, None, db)
                if profile is None:
                    raise tool_error(
                        f"No voice named '{voice}'. Use \"clone\" or a name from voicebox_list_voices.",
                        code="voice_not_found",
                        param="voice",
                    )
                options.update(voice="library", voice_profile_id=profile.id)
        finally:
            db.close()
        try:
            body = DubProjectCreate(
                path=str(source),
                source_language=source_language,
                target_languages=target_languages,
                options=DubOptions(**options),
                consent=True,
                auto_generate=auto_generate,
            )
            # The same path as POST /dub/projects: created off the event loop, then queued.
            payload, job = await create_and_enqueue(body)
        except ProjectError as exc:
            raise _err(exc) from exc
        except ValueError as exc:
            raise tool_error(str(exc), code="invalid_request") from exc
        targets = payload.get("target_languages") or target_languages
        duration = (payload.get("media_info") or {}).get("duration") or await asyncio.to_thread(_duration, source)
        estimate = await asyncio.to_thread(_estimate_seconds, duration, len(targets), auto_generate)
        project_id = payload["id"]

        def readiness() -> list[dict[str, str]]:
            db = db_session.SessionLocal()
            try:
                return _readiness(db.get(DubProject, project_id))
            finally:
                db.close()

        return {
            "project_id": project_id,
            "job_id": job.id,
            "expected_stages": list(job.steps or []),
            "estimate_seconds": estimate,
            "duration": duration,
            "readiness": await asyncio.to_thread(readiness),
        }

    @mcp.tool(
        name="voicebox_dub_status",
        description=(
            "State of a dub project: the stage running now and its progress, each language's "
            "translation, takes and issues, readiness problems with a fix hint, and every exported file. "
            "Pass the `job_id` voicebox_dub_export returned to get that job as `requested_job`; its file is "
            "ready when that job's status is \"done\"; keep polling only while it is \"queued\" or \"running\"."
        ),
    )
    async def voicebox_dub_status(project_id: str, job_id: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(_status_in_worker, project_id, job_id)

    @mcp.tool(
        name="voicebox_dub_get_lines",
        description=(
            "The project's lines: timing, source text and, for `language`, the translation, take and fit "
            "state with any issues. `format` \"srt\" returns subtitles instead. "
            "`only_issues` keeps the lines that need attention (JSON only)."
        ),
    )
    async def voicebox_dub_get_lines(
        project_id: str,
        language: str | None = None,
        format: Literal["json", "srt"] = "json",  # noqa: A002
        only_issues: bool = False,
    ) -> dict[str, Any]:
        from ..services.dub import projects
        from ..services.dub.export import render_text
        from ..services.dub.projects import ProjectError

        if format == "srt" and only_issues:
            raise tool_error("`only_issues` works with format \"json\"; SRT always covers every line.",
                             code="invalid_request", param="only_issues")
        db = next(get_db())
        try:
            project = _project(db, project_id)
            lang = _language(project, language) if language is not None else None
            if format == "srt":
                try:
                    return {"language": lang, "srt": render_text(db, project, lang, "srt", "target" if lang else "source")}
                except ProjectError as exc:
                    raise _err(exc) from exc
            return {"language": lang, "lines": projects.lines_payload(db, project, lang, only_issues=only_issues)}
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_dub_export",
        description=(
            "Export a dub: \"mp4\" (video copied unchanged, the dub as the default language-tagged track), "
            "\"wav\", \"srt\", \"vtt\" or \"txt\". `output_path` is an absolute file or folder "
            "(refused if the file exists unless `overwrite`); by default it goes to the project's export folder. "
            "Returns the file path; an MP4/WAV still rendering returns its job to poll with voicebox_dub_status."
        ),
    )
    async def voicebox_dub_export(
        project_id: str,
        format: Literal["mp4", "wav", "srt", "vtt", "txt"],  # noqa: A002
        language: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
        include_original: bool = False,
    ) -> dict[str, Any]:
        from ..services.dub import export as dub_export, jobs
        from ..services.dub.projects import ProjectError

        if output_path is not None:
            if not request_is_loopback():
                raise tool_error("`output_path` is only available to loopback callers.", code="path_not_allowed",
                                 param="output_path")
            if not Path(output_path).expanduser().is_absolute():
                raise tool_error("`output_path` must be absolute.", code="invalid_path", param="output_path")
            output_path = str(Path(output_path).expanduser())

        db = next(get_db())
        try:
            project = _project(db, project_id)
            lang = _language(project, language)
        finally:
            db.close()
        if format in dub_export.TEXT_FORMATS:
            def write_text() -> DubExport:
                worker_db = db_session.SessionLocal()
                try:
                    return dub_export.export_text(
                        worker_db, _project(worker_db, project_id), language=lang, fmt=format, text="target",
                        speaker_prefix=False, output_path=output_path, overwrite=overwrite,
                    )
                finally:
                    worker_db.close()

            try:
                record = await asyncio.to_thread(write_text)
            except ProjectError as exc:
                raise _err(exc) from exc
            return {"status": "done", "path": record.path, "size": record.size}
        db = next(get_db())
        try:
            project = _project(db, project_id)
            try:
                if format == "mp4" and not (project.media_info or {}).get("video"):
                    raise ProjectError("This project has no video; export WAV instead.", code="no_video")
                dest = dub_export.resolve_destination(project, lang, format, output_path, overwrite)
            except ProjectError as exc:
                raise _err(exc) from exc
            params = {"language": lang, "format": format, "output_path": output_path, "overwrite": overwrite,
                      "include_original": include_original, "original_only": False, "skip_missing": False,
                      "path": str(dest)}
            job_id = jobs.submit(db, project.id, "export", ["fit", "export"], language=lang, params=params).id
        finally:
            db.close()

        loop = asyncio.get_running_loop()
        deadline = loop.time() + EXPORT_WAIT_SECONDS
        while True:
            db = next(get_db())
            try:
                row = db.get(DubJob, job_id)
                job = jobs.job_payload(row) if row is not None else None
            finally:
                db.close()
            if job is None:
                raise tool_error("The export was cancelled: its project was deleted.", code="export_cancelled")
            if job["status"] == "done":
                return {"status": "done", "path": (job["result"] or {}).get("path", str(dest)), "job_id": job_id}
            if job["status"] in ("failed", "cancelled", "interrupted"):
                raise tool_error(job["error"] or f"Export {job['status']}.", code=job["error_code"] or "export_failed")
            if loop.time() >= deadline:
                return {"status": job["status"], "path": str(dest), "job_id": job_id,
                        "hint": "Still rendering. Call voicebox_dub_status with this job_id while requested_job.status "
                                "is \"queued\" or \"running\". \"done\" means the file is ready; for any other status read "
                                "requested_job.error and check the path before retrying, since a late cancel can "
                                "land after the file was written."}
            await asyncio.sleep(0.5)
