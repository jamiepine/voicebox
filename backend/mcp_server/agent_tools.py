"""MCP tools for discovering and creating voices, plus server health.

Registered next to the original four tools (``tools.py``), whose names,
arguments and results stay as they were. Every tool here reports failures as
a ``ToolError`` whose text is OpenAI's error envelope,
``{"error": {"message", "type", "param", "code"}}``, with the same codes and
messages as the ``/v1`` HTTP routes, so an agent can branch on ``code``.
"""

from __future__ import annotations

import base64 as b64
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from ..database import get_db
from ..services import voices as voices_service
from .context import current_client_id, request_is_loopback

logger = logging.getLogger(__name__)

MAX_CLONE_AUDIO_BYTES = 50 * 1024 * 1024  # same cap as POST /profiles/{id}/samples
HISTORY_RESOURCE_LIMIT = 20
DEFAULT_BASE_URL = "http://127.0.0.1:17493"


def tool_error(
    message: str, *, code: str, param: str | None = None, status: str = "invalid_request_error"
) -> ToolError:
    return ToolError(json.dumps({"error": {"message": message, "type": status, "param": param, "code": code}}))


def profile_languages() -> list[str]:
    """Language codes a voice profile accepts, read from the profile schema."""
    from ..models import VoiceProfileCreate

    pattern = VoiceProfileCreate.model_json_schema()["properties"]["language"]["pattern"]
    return re.search(r"\^\((.*)\)\$", pattern).group(1).split("|")


def _check_language(language: str) -> str:
    language = (language or "").strip().lower()
    valid = profile_languages()
    if language not in valid:
        raise tool_error(
            f"Invalid language '{language}'. Voice profiles accept: {', '.join(valid)}.",
            code="unsupported_language",
            param="language",
        )
    return language


def _check_name(name: str, db) -> str:
    from ..database import VoiceProfile

    name = (name or "").strip()
    if not name or len(name) > 100:
        raise tool_error("`name` must be 1 to 100 characters.", code="invalid_name", param="name")
    if db.query(VoiceProfile).filter_by(name=name).first() is not None:
        raise tool_error(
            f"A voice named '{name}' already exists. Pick another name; voicebox_list_voices lists the taken ones.",
            code="name_taken",
            param="name",
        )
    return name


def _base_url() -> str:
    try:
        from fastmcp.server.dependencies import get_http_request

        return str(get_http_request().base_url).rstrip("/")
    except RuntimeError:
        return DEFAULT_BASE_URL


async def _readiness() -> dict[str, Any]:
    from ..backends import LLM_ENGINES, STT_ENGINES
    from ..routes.models import get_model_status

    statuses = (await get_model_status()).models
    groups: dict[str, list] = {"tts": [], "stt": [], "llm": []}
    for status in statuses:
        if status.engine in STT_ENGINES:
            groups["stt"].append(status)
        elif status.engine in LLM_ENGINES:
            groups["llm"].append(status)
        else:
            groups["tts"].append(status)

    hints = {
        "tts": "Download a TTS model in Voicebox → Models, or POST /models/download.",
        "stt": 'Download a Whisper model in Voicebox → Models, or POST /models/download {"model_name": "whisper-turbo"}.',
        "llm": "Only needed for personality rewrites and dictation cleanup. Download one in Voicebox → Models.",
    }
    readiness = {}
    for capability, models in groups.items():
        downloaded = [m.model_name for m in models if m.downloaded and m.available]
        readiness[capability] = {
            "ready": bool(downloaded),
            "downloaded": downloaded,
            "loaded": [m.model_name for m in models if m.loaded],
            "downloading": [m.model_name for m in models if m.downloading],
            "unavailable": {m.model_name: m.unavailable_reason for m in models if not m.available},
            "hint": None if downloaded else hints[capability],
        }
    return readiness


async def _clone_audio_to_file(audio_base64: str | None, audio_path: str | None) -> tuple[Path, bool]:
    """Return a readable path to the reference clip and whether it is a temp file to delete."""
    if bool(audio_base64) == bool(audio_path):
        raise tool_error(
            "Pass exactly one of `audio_base64` or `audio_path`.", code="invalid_audio_input", param="audio"
        )
    if audio_path is not None:
        if not request_is_loopback():
            raise tool_error(
                "`audio_path` is only available to loopback callers; remote callers must use `audio_base64`.",
                code="audio_path_not_allowed",
                param="audio_path",
            )
        path = Path(audio_path)
        if not path.is_absolute():
            raise tool_error("`audio_path` must be absolute.", code="invalid_audio_input", param="audio_path")
        if not path.is_file():
            raise tool_error(f"File not found: {audio_path}", code="file_not_found", param="audio_path")
        if path.stat().st_size > MAX_CLONE_AUDIO_BYTES:
            raise tool_error(
                f"The file is larger than the {MAX_CLONE_AUDIO_BYTES // (1024 * 1024)} MB limit.",
                code="file_too_large",
                param="audio_path",
            )
        return path, False
    try:
        raw = b64.b64decode(audio_base64, validate=True)
    except Exception as exc:
        raise tool_error(f"Invalid audio_base64: {exc}", code="invalid_audio_input", param="audio_base64") from exc
    if len(raw) > MAX_CLONE_AUDIO_BYTES:
        raise tool_error(
            f"The audio is larger than the {MAX_CLONE_AUDIO_BYTES // (1024 * 1024)} MB limit.",
            code="file_too_large",
            param="audio_base64",
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(raw)
    return Path(tmp.name), True


def _voice_summary(profile) -> dict[str, Any]:
    from ..services import profiles as profiles_service

    return {
        "id": profile.id,
        "name": profile.name,
        "language": profile.language,
        "engine": profiles_service.default_engine_for_profile(profile),
        "kind": profile.voice_type,
    }


def register_agent_tools(mcp: FastMCP) -> None:
    """Attach the voice-discovery, voice-creation and health tools and the history resource."""

    @mcp.tool(
        name="voicebox_list_voices",
        description=(
            "List saved voice profiles (cloned, designed, preset) and the built-in preset voices of the "
            "Kokoro and Qwen CustomVoice engines. Entries with source 'profile' work as voicebox_speak(profile=...). "
            "Built-in entries (source 'engine', ids like 'kokoro:af_heart') work only as `voice` in "
            "POST /v1/audio/speech; to speak one with voicebox_speak, save it as a preset profile in "
            "Voicebox first. Filter by `engine` or `kind`."
        ),
    )
    async def voicebox_list_voices(
        engine: str | None = None,
        kind: Literal["cloned", "designed", "preset"] | None = None,
    ) -> dict[str, Any]:
        db = next(get_db())
        try:
            voices = voices_service.list_voices(db)
        finally:
            db.close()
        if engine is not None:
            engines = sorted({v["engine"] for v in voices})
            if engine not in engines:
                raise tool_error(
                    f"No voices for engine '{engine}'. Engines with voices: {', '.join(engines)}.",
                    code="engine_not_found",
                    param="engine",
                )
            voices = [v for v in voices if v["engine"] == engine]
        if kind is not None:
            voices = [v for v in voices if v["kind"] == kind]
        return {"voices": voices, "total": len(voices)}

    @mcp.tool(
        name="voicebox_list_languages",
        description=(
            "List the languages Voicebox can speak, with the TTS engines that support each, the codes a "
            "voice profile accepts, and the transcription languages Whisper knows."
        ),
    )
    async def voicebox_list_languages() -> dict[str, Any]:
        from ..backends import enabled_tts_engines, get_tts_model_configs
        from ..routes.openai_compat import _whisper_languages

        whisper = _whisper_languages()
        engines_by_language: dict[str, set[str]] = {}
        for cfg in get_tts_model_configs():
            for code in cfg.languages:
                engines_by_language.setdefault(code, set()).add(cfg.engine)
        ordered_engines = list(enabled_tts_engines())
        return {
            "languages": [
                {
                    "code": code,
                    "name": (whisper.get(code) or code).title(),
                    "engines": sorted(engines, key=ordered_engines.index),
                }
                for code, engines in sorted(engines_by_language.items())
            ],
            "profile_languages": profile_languages(),
            "transcription_languages": sorted(whisper),
        }

    @mcp.tool(
        name="voicebox_health",
        description=(
            "Check whether Voicebox is ready: version, compute device, and per-capability readiness "
            "(tts, stt, llm) with the downloaded and loaded models and a hint when something is missing. "
            "Also reports the voice voicebox_speak uses when no profile is passed."
        ),
    )
    async def voicebox_health() -> dict[str, Any]:
        from .. import __version__
        from ..routes.health import health as health_route
        from .resolve import resolve_profile

        health = await health_route()
        db = next(get_db())
        try:
            default_voice = resolve_profile(None, current_client_id.get(), db)
            profile_count = len(voices_service.profile_names(db))
        finally:
            db.close()
        return {
            "status": health.status,
            "version": __version__,
            "device": {
                "backend": health.backend_type,
                "variant": health.backend_variant,
                "gpu_available": health.gpu_available,
                "gpu_type": health.gpu_type,
                "gpu_warning": health.gpu_compatibility_warning,
            },
            "capabilities": await _readiness(),
            "voices": {
                "profiles": profile_count,
                "default_voice": default_voice.name if default_voice is not None else None,
            },
        }

    @mcp.tool(
        name="voicebox_capabilities",
        description=(
            "Return the server's capability document (the same JSON as GET /.well-known/voicebox): the "
            "OpenAI-compatible endpoints, the MCP URL, the auth mode, and the supported models and formats."
        ),
    )
    async def voicebox_capabilities() -> dict[str, Any]:
        from ..services.capabilities import build_capabilities

        return build_capabilities(_base_url())

    @mcp.tool(
        name="voicebox_describe_voice",
        description=(
            "Preview how Voicebox reads a voice description before designing it: returns the gender, age, "
            "pitch, pace, accent and tone it finds, plus tips for anything missing. Saves nothing."
        ),
    )
    async def voicebox_describe_voice(description: str) -> dict[str, Any]:
        from ..services.profiles import DEFAULT_DESIGN_ENGINE
        from ..services.voice_design import describe_voice

        try:
            result = describe_voice(description)
        except ValueError as exc:
            raise tool_error(str(exc), code="invalid_description", param="description") from exc
        return {**result, "engine": DEFAULT_DESIGN_ENGINE, "saved": False}

    @mcp.tool(
        name="voicebox_design_voice",
        description=(
            "Create a new voice from a text description (no audio needed) and save it as a voice profile. "
            "Use the returned `name` with voicebox_speak(profile=...). The first generation needs the "
            "Qwen VoiceDesign model downloaded."
        ),
    )
    async def voicebox_design_voice(name: str, description: str, language: str = "en") -> dict[str, Any]:
        from ..models import VoiceProfileCreate
        from ..services import profiles as profiles_service
        from ..services.voice_design import describe_voice

        try:
            described = describe_voice(description)
        except ValueError as exc:
            raise tool_error(str(exc), code="invalid_description", param="description") from exc
        language = _check_language(language)
        db = next(get_db())
        try:
            name = _check_name(name, db)
            try:
                profile = await profiles_service.create_profile(
                    VoiceProfileCreate(
                        name=name,
                        language=language,
                        voice_type="designed",
                        design_prompt=described["description"],
                    ),
                    db,
                )
            except ValueError as exc:
                raise tool_error(str(exc), code="invalid_voice") from exc
        finally:
            db.close()
        return {**_voice_summary(profile), "attributes": described["attributes"], "tips": described["tips"]}

    @mcp.tool(
        name="voicebox_clone_voice",
        description=(
            "Clone a voice from a reference clip and save it as a voice profile. Pass exactly one of "
            "`audio_base64` or `audio_path` (absolute path, loopback callers only). A clean 5 to 30 second "
            "clip of one speaker works best. `ref_text` is what the clip says; omit it and Whisper "
            "transcribes the clip."
        ),
    )
    async def voicebox_clone_voice(
        name: str,
        audio_base64: str | None = None,
        audio_path: str | None = None,
        ref_text: str | None = None,
        language: str = "en",
    ) -> dict[str, Any]:
        from ..models import VoiceProfileCreate
        from ..services import profiles as profiles_service
        from .tools import _transcribe_file

        language = _check_language(language)
        path, is_temp = await _clone_audio_to_file(audio_base64, audio_path)
        db = next(get_db())
        try:
            name = _check_name(name, db)
            reference_text = (ref_text or "").strip()
            transcribed = False
            if not reference_text:
                try:
                    reference_text = (await _transcribe_file(path, language, None))["text"].strip()
                except ValueError as exc:
                    raise tool_error(
                        f"Could not transcribe the clip to get `ref_text`: {exc} Or pass `ref_text` yourself.",
                        code="model_not_downloaded" if "not yet downloaded" in str(exc) else "transcription_failed",
                        param="ref_text",
                    ) from exc
                transcribed = True
                if not reference_text:
                    raise tool_error(
                        "Whisper heard no speech in the clip. Send a clip of one person talking.",
                        code="invalid_audio",
                        param="audio",
                    )
            if len(reference_text) > 1000:
                raise tool_error(
                    "`ref_text` must be at most 1000 characters.", code="invalid_ref_text", param="ref_text"
                )

            profile = await profiles_service.create_profile(
                VoiceProfileCreate(name=name, language=language, voice_type="cloned"), db
            )
            try:
                sample = await profiles_service.add_profile_sample(profile.id, str(path), reference_text, db)
            except Exception as exc:
                db.rollback()
                await profiles_service.delete_profile(profile.id, db)
                if isinstance(exc, ValueError):
                    raise tool_error(str(exc), code="invalid_audio", param="audio") from exc
                raise tool_error(
                    f"Could not save the voice sample: {exc}",
                    code="sample_save_failed",
                    param="audio",
                    status="server_error",
                ) from exc
        finally:
            db.close()
            if is_temp:
                path.unlink(missing_ok=True)
        return {
            **_voice_summary(profile),
            "sample_id": sample.id,
            "reference_text": reference_text,
            "reference_text_transcribed": transcribed,
        }

    @mcp.resource(
        "history://recent",
        name="Recent generations",
        description=f"The last {HISTORY_RESOURCE_LIMIT} generations, newest first, with text, voice and status.",
        mime_type="application/json",
    )
    async def recent_history() -> str:
        from ..models import HistoryQuery
        from ..services.history import list_generations

        db = next(get_db())
        try:
            page = await list_generations(HistoryQuery(limit=HISTORY_RESOURCE_LIMIT, offset=0), db)
        finally:
            db.close()
        return json.dumps(
            {
                "generations": [
                    {
                        "id": item.id,
                        "profile_id": item.profile_id,
                        "profile_name": item.profile_name,
                        "text": item.text,
                        "language": item.language,
                        "engine": item.engine,
                        "duration": item.duration,
                        "status": item.status,
                        "error": item.error,
                        "created_at": item.created_at.isoformat(),
                    }
                    for item in page.items
                ],
                "total": page.total,
            }
        )
