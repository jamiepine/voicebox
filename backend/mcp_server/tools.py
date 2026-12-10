"""Voicebox MCP tool implementations.

Thin wrappers over existing services/routes. Tools are registered with
underscore-separated names (``voicebox_speak`` etc.): MCP clients such as
Claude Desktop validate tool names against ``^[a-zA-Z0-9_-]{1,64}$`` and
reject the whole tool list if any name contains a dot (#790).
"""

from __future__ import annotations

import asyncio
import base64 as b64
import logging
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP

from .. import models
from ..database import get_db
from ..services import captures as captures_service
from ..services import profiles as profiles_service
from ..utils.speakable import to_speakable
from ..utils.transcript import render as render_transcript
from . import events as mcp_events
from .context import current_client_id, request_is_loopback
from .resolve import resolve_profile


logger = logging.getLogger(__name__)

# Absolute-path transcribes are bounded to keep a bad client from
# asking us to ingest a 20 GB file.
MAX_TRANSCRIBE_BYTES = 200 * 1024 * 1024  # 200 MB
MCP_TRANSCRIBE_FORMATS = ("text", "json", "srt", "vtt")


def register_tools(mcp: FastMCP) -> None:
    """Attach all Voicebox tools to the given FastMCP instance."""

    @mcp.tool(
        name="voicebox_speak",
        description=(
            "Speak text in a Voicebox voice profile. Returns a generation id "
            "the caller can poll at /generate/{id}/status. Audio plays on the "
            "user's speakers and is saved to the Captures / History tab. "
            "Markdown (headings, emphasis, links, lists, code fences) is "
            "converted to plain speech first."
        ),
    )
    async def voicebox_speak(
        text: str,
        profile: str | None = None,
        engine: str | None = None,
        personality: bool | None = None,
        language: str | None = None,
        model_size: Literal["1.7B", "0.6B", "1B", "3B"] | None = None,
    ) -> dict[str, Any]:
        """Speak ``text`` in a voice profile.

        ``profile`` accepts a voice profile name (e.g. "Morgan") or id. If
        omitted, the server looks up the per-client binding for the calling
        MCP client, then falls back to the global default voice.

        ``personality`` only matters for profiles that have a personality
        prompt — when true, the text is first rewritten in character by the
        LLM before TTS. When omitted, the per-client binding's
        ``default_personality`` flag decides; when that is unset, the
        default is plain TTS.

        ``model_size`` selects a model variant for engines that ship more
        than one — ``qwen`` and ``qwen_custom_voice`` accept "1.7B" (default)
        or "0.6B"; ``tada`` accepts "1B" or "3B". Other engines ignore it.
        Omit to use the engine default. Requesting a smaller variant (e.g.
        "0.6B") is faster and avoids reloading a heavier model between calls.
        """
        from ..database.models import MCPClientBinding

        speakable = to_speakable(text)
        if not speakable:
            raise ValueError("Nothing left to speak after removing markdown formatting.")

        db = next(get_db())
        try:
            client_id = current_client_id.get()
            vp = resolve_profile(profile, client_id, db)
            if vp is None:
                raise ValueError(
                    "No voice profile resolved. Pass `profile=` with a "
                    "voice profile name or id, or set a default voice in "
                    "Voicebox → Settings → MCP."
                )

            binding = None
            if client_id:
                binding = (
                    db.query(MCPClientBinding)
                    .filter(MCPClientBinding.client_id == client_id)
                    .first()
                )

            resolved_personality = personality
            if resolved_personality is None and binding is not None:
                resolved_personality = bool(binding.default_personality)

            resolved_engine = engine
            if resolved_engine is None and binding is not None:
                resolved_engine = binding.default_engine

            use_persona = bool(resolved_personality) and bool(vp.personality)
            return await _speak(
                profile_id=vp.id,
                profile_name=vp.name,
                text=speakable,
                engine=resolved_engine,
                language=language or vp.language,
                personality=use_persona,
                model_size=model_size,
                db=db,
            )
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_transcribe",
        description=(
            "Transcribe an audio clip to text using Voicebox's local Whisper, or Parakeet "
            "when `model` is `parakeet-v3` (25 European languages). "
            "Pass exactly one of `audio_base64` (bytes as base64) or "
            "`audio_path` (absolute local file path — loopback callers only). "
            "`format` is `text` (default), `json` (adds timed `segments`), "
            "`srt` or `vtt` (adds the subtitle file as `subtitles`)."
        ),
    )
    async def voicebox_transcribe(
        audio_base64: str | None = None,
        audio_path: str | None = None,
        language: str | None = None,
        model: str | None = None,
        format: Literal["text", "json", "srt", "vtt"] = "text",  # noqa: A002
    ) -> dict[str, Any]:
        if bool(audio_base64) == bool(audio_path):
            raise ValueError(
                "Pass exactly one of `audio_base64` or `audio_path`."
            )
        if format not in MCP_TRANSCRIBE_FORMATS:
            raise ValueError(
                f"Invalid format '{format}'. Must be one of: {', '.join(MCP_TRANSCRIBE_FORMATS)}."
            )

        # Absolute-path mode: validate and transcribe in place. Restricted
        # to loopback callers so a Voicebox bound on 0.0.0.0 doesn't double
        # as an unauthenticated arbitrary-local-file read primitive.
        if audio_path is not None:
            if not request_is_loopback():
                raise ValueError(
                    "`audio_path` is only available to loopback callers — "
                    "remote callers must use `audio_base64`."
                )
            path = Path(audio_path)
            if not path.is_absolute():
                raise ValueError("`audio_path` must be absolute.")
            if not path.is_file():
                raise ValueError(f"File not found: {audio_path}")
            if path.stat().st_size > MAX_TRANSCRIBE_BYTES:
                raise ValueError(
                    f"File exceeds {MAX_TRANSCRIBE_BYTES // (1024 * 1024)} MB limit."
                )
            return await _transcribe_file(path, language, model, format)

        # Base64 mode: decode into a temp file, transcribe, clean up.
        try:
            raw = b64.b64decode(audio_base64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid audio_base64: {exc}") from exc
        if len(raw) > MAX_TRANSCRIBE_BYTES:
            raise ValueError(
                f"Audio exceeds {MAX_TRANSCRIBE_BYTES // (1024 * 1024)} MB limit."
            )
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False
        ) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            return await _transcribe_file(tmp_path, language, model, format)
        finally:
            tmp_path.unlink(missing_ok=True)

    @mcp.tool(
        name="voicebox_list_captures",
        description=(
            "List recent voice captures (dictations, recordings, uploads) "
            "with their transcripts. Most-recent first."
        ),
    )
    async def voicebox_list_captures(
        limit: int = 20, offset: int = 0
    ) -> dict[str, Any]:
        if not (1 <= limit <= 200):
            raise ValueError("`limit` must be between 1 and 200.")
        if offset < 0:
            raise ValueError("`offset` must be >= 0.")
        db = next(get_db())
        try:
            items, total = captures_service.list_captures(
                db, limit=limit, offset=offset
            )
            return {
                "captures": [
                    item.model_dump(mode="json") for item in items
                ],
                "total": total,
            }
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_list_profiles",
        description=(
            "List available voice profiles (both cloned voices and presets). "
            "Use the returned `name` with voicebox_speak(profile=...)."
        ),
    )
    async def voicebox_list_profiles() -> dict[str, Any]:
        db = next(get_db())
        try:
            profiles = await profiles_service.list_profiles(db)
            return {
                "profiles": [
                    {
                        "id": p.id,
                        "name": p.name,
                        "voice_type": p.voice_type,
                        "language": p.language,
                        "has_personality": bool(getattr(p, "personality", None)),
                    }
                    for p in profiles
                ]
            }
        finally:
            db.close()


# ─── Speak helper ──────────────────────────────────────────────────────────


async def _speak(
    *,
    profile_id: str,
    profile_name: str,
    text: str,
    engine: str | None,
    language: str | None,
    personality: bool,
    model_size: str | None = None,
    db,
) -> dict[str, Any]:
    """Delegate to POST /generate — the route handles personality-rewrite
    internally when ``personality=true`` and the profile has a prompt."""
    from ..routes.generations import generate_speech

    # model_size=None is intentional: generate_speech normalizes it to the
    # engine default (see routes/generations.py), so an omitted size behaves
    # exactly like the REST /generate endpoint with no model_size in the body.
    req = models.GenerationRequest(
        profile_id=profile_id,
        text=text,
        language=language or "en",
        engine=engine,
        personality=personality,
        model_size=model_size,
    )
    generation = await generate_speech(req, db, source="mcp")
    return _speak_response(generation, profile_name, source="mcp")


def _speak_response(
    generation, profile_name: str, *, source: str
) -> dict[str, Any]:
    """Normalize a GenerationResponse into the MCP tool's return shape.

    Also fires a speak-start event so the DictateWindow pill surfaces
    the agent's speech. Speak-end is fired from run_generation's
    completion hook.
    """
    payload = generation.model_dump(mode="json") if hasattr(
        generation, "model_dump"
    ) else dict(generation)
    generation_id = payload.get("id")
    mcp_events.publish(
        "speak-start",
        {
            "generation_id": generation_id,
            "profile_name": profile_name,
            "source": source,
            "client_id": current_client_id.get(),
        },
    )
    return {
        "generation_id": generation_id,
        "status": payload.get("status"),
        "profile": profile_name,
        "source": source,
        "poll_url": f"/generate/{generation_id}/status"
        if generation_id
        else None,
    }


# ─── Transcribe helper ─────────────────────────────────────────────────────


async def _transcribe_file(
    path: Path, language: str | None, model: str | None, fmt: str = "text"
) -> dict[str, Any]:
    from ..backends import STT_MODEL_SIZES, load_stt_model, stt_language_error, stt_model_loaded
    from ..services import transcribe as transcribe_service
    from ..utils.audio import load_audio

    whisper = transcribe_service.get_whisper_model()
    model_size = model or whisper.model_size
    if model_size not in STT_MODEL_SIZES:
        raise ValueError(
            f"Invalid STT model '{model_size}'. Must be one of: {', '.join(STT_MODEL_SIZES)}"
        )
    language_problem = stt_language_error(model_size, language)
    if language_problem:
        raise ValueError(language_problem)

    # load_audio is sync; keep the event loop responsive.
    audio, sr = await asyncio.to_thread(load_audio, str(path))
    duration = len(audio) / sr

    if not stt_model_loaded(whisper, model_size) and not whisper._is_model_cached(model_size):
        raise ValueError(
            f"Transcription model '{model_size}' is not yet downloaded. Open "
            "Voicebox → Settings → Models to download it first."
        )

    await load_stt_model(whisper, model_size)
    if fmt == "text":
        text = await whisper.transcribe(str(path), language, model_size)
        return {
            "text": text,
            "duration": duration,
            "language": language,
            "model": model_size,
        }

    transcript = await whisper.transcribe_timed(str(path), language, model_size)
    transcript.duration = round(duration, 3)
    result: dict[str, Any] = {
        "text": transcript.text,
        "duration": duration,
        "language": transcript.language or language,
        "model": model_size,
    }
    if fmt == "json":
        result["segments"] = [
            seg.model_dump(exclude_none=True) for seg in transcript.segments
        ]
    else:
        result["subtitles"] = render_transcript(transcript, fmt)
    return result
