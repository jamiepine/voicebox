"""OpenAI-compatible audio API under ``/v1``.

Routes: ``POST /v1/audio/speech``, ``POST /v1/audio/transcriptions``,
``GET /v1/audio/voices``, ``GET /v1/models`` and ``GET /v1/models/{id}``.

Any client built against OpenAI's text-to-speech API (the official ``openai``
SDKs, Open WebUI, Home Assistant, SillyTavern, shell scripts...) can point at
a local Voicebox by changing only the base URL. Voicebox has no API keys, so
the ``Authorization`` header is accepted and ignored.

Speech request field mapping
----------------------------
``voice``
    A Voicebox voice profile, by name (case-insensitive) or id, or a built-in
    preset voice as ``<engine>:<voice_id>`` (``kokoro:af_heart``).
    ``GET /v1/audio/voices`` lists every accepted id. When omitted
    or empty, the per-client MCP binding (``X-Voicebox-Client-Id``) and then
    the global default playback voice are tried, exactly like ``POST /speak``.
``model``
    A Voicebox TTS engine (``qwen``, ``chatterbox``, ``kokoro``...) or a
    model variant from ``/v1/models`` (``qwen-tts-0.6B``). OpenAI's own ids
    (``tts-1``, ``tts-1-hd``, ``gpt-4o-mini-tts``) are aliases for "the
    profile's configured engine", so unchanged client code works.
``input``
    The text to speak, in the profile's language. Markdown is converted to
    plain speakable text first (see ``backend/utils/speakable.py``).
``response_format``
    ``wav`` (default), ``mp3``, ``flac``, ``opus``, ``pcm`` (raw 16-bit
    little-endian mono at 24 kHz, as OpenAI defines it), ``aac`` (needs ffmpeg).
``speed``
    0.25-4.0, applied as a pitch-preserving time stretch after synthesis.
``instructions``
    Forwarded as the ``instruct`` prompt to engines that support it (Qwen).

Transcription request fields
----------------------------
``file`` (multipart, required), ``model`` (``whisper-1``, ``gpt-4o-transcribe`` and
``gpt-4o-mini-transcribe`` use the configured Whisper size; ``base`` ... ``turbo`` or
``whisper-<size>`` pick one), ``language`` (ISO-639-1, optional) and
``response_format`` (``json``, ``text``, ``srt``, ``vtt``, ``verbose_json``) and
``timestamp_granularities[]`` (``segment``, ``word``; read only with
``verbose_json``, as OpenAI does). ``srt``, ``vtt`` and ``verbose_json`` carry
Whisper's own segment times; ``word`` adds per-word times from its
cross-attention alignment. ``prompt`` and ``temperature`` are accepted and
ignored.

Errors
------
Every response under ``/v1``, including unknown paths, wrong methods and
malformed requests, uses OpenAI's ``{"error": {"message", "type", "param",
"code"}}`` body, so SDK exceptions carry a readable message that names the
valid choices.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..database import get_db
from ..services import voices as voices_service
from ..utils.ffmpeg import tool_env
from ..utils.speakable import to_speakable
from ..utils.transcript import TimedTranscript, single_segment, to_srt, to_vtt

logger = logging.getLogger(__name__)

router = APIRouter(tags=["openai-compatible"])

# OpenAI's own model ids. They carry no engine information for us, so they
# resolve to whatever engine the voice profile is configured for.
OPENAI_MODEL_ALIASES = ("tts-1", "tts-1-hd", "gpt-4o-mini-tts")
# OpenAI's transcription model ids; they use the Whisper size set in Voicebox.
OPENAI_STT_ALIASES = ("whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe")
TRANSCRIPTION_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
TIMESTAMP_GRANULARITIES = ("segment", "word")
# Same set /transcribe accepts. librosa picks its decoder from the extension.
TRANSCRIPTION_INPUT_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".opus", ".mp4", ".mpeg", ".mpga")
MAX_TRANSCRIPTION_BYTES = 200 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024

# response_format -> (soundfile format, soundfile subtype, media type)
_SOUNDFILE_FORMATS: dict[str, tuple[str, str | None, str]] = {
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "mp3": ("MP3", "MPEG_LAYER_III", "audio/mpeg"),
    "flac": ("FLAC", None, "audio/flac"),
    "opus": ("OGG", "OPUS", "audio/ogg"),
}
_FFMPEG_FORMATS: dict[str, tuple[list[str], str]] = {
    "aac": (["-c:a", "aac", "-b:a", "128k", "-f", "adts"], "audio/aac"),
}
RESPONSE_FORMATS = (*_SOUNDFILE_FORMATS, "pcm", *_FFMPEG_FORMATS)
PCM_SAMPLE_RATE = 24000

# Voicebox launched long after the OpenAI `created` epoch convention; a fixed
# value keeps the field deterministic for clients that display it.
_MODELS_CREATED = 1737763200  # 2026-01-25, the Voicebox repo's creation date


class OpenAIError(Exception):
    """An error rendered in OpenAI's JSON error shape."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code

    def response(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status_code,
            content={
                "error": {
                    "message": self.message,
                    "type": self.error_type,
                    "param": self.param,
                    "code": self.code,
                }
            },
        )


class SpeechRequest(BaseModel):
    model: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1, max_length=10000)
    voice: str | None = None
    response_format: str = "wav"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    instructions: str | None = None


def _available_formats() -> list[str]:
    """Formats this server can actually produce, given its libsndfile build and PATH."""
    formats = ["pcm"]
    formats.extend(f for f, (fmt, _, _) in _SOUNDFILE_FORMATS.items() if fmt in sf.available_formats())
    if shutil.which("ffmpeg"):
        formats.extend(_FFMPEG_FORMATS)
    return formats


def _model_entries() -> list[dict[str, Any]]:
    """Every id ``model`` accepts, in OpenAI's model-object shape."""
    from ..backends import enabled_tts_engines, get_tts_model_configs

    entries = [
        {
            "id": alias,
            "object": "model",
            "created": _MODELS_CREATED,
            "owned_by": "voicebox",
            "description": "Alias: uses the engine configured on the requested voice profile.",
        }
        for alias in OPENAI_MODEL_ALIASES
    ]
    for engine, display_name in enabled_tts_engines().items():
        entries.append(
            {
                "id": engine,
                "object": "model",
                "created": _MODELS_CREATED,
                "owned_by": "voicebox",
                "description": display_name,
            }
        )
    for cfg in get_tts_model_configs():
        if cfg.model_name in enabled_tts_engines():
            continue
        entries.append(
            {
                "id": cfg.model_name,
                "object": "model",
                "created": _MODELS_CREATED,
                "owned_by": "voicebox",
                "description": cfg.display_name,
            }
        )
    return entries


def _stt_model_entries() -> list[dict[str, Any]]:
    """Every id ``POST /v1/audio/transcriptions`` accepts as ``model``."""
    from ..backends import get_stt_model_configs

    entries = [
        {
            "id": alias,
            "object": "model",
            "created": _MODELS_CREATED,
            "owned_by": "voicebox",
            "description": "Alias: transcribes with the Whisper size set in Voicebox.",
        }
        for alias in OPENAI_STT_ALIASES
    ]
    for cfg in get_stt_model_configs():
        for model_id in (cfg.model_name, cfg.model_size):
            entries.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": _MODELS_CREATED,
                    "owned_by": "voicebox",
                    "description": cfg.display_name,
                }
            )
    return entries


def resolve_stt_model(model: str, default_size: str) -> str:
    """Map the request's transcription ``model`` onto a Whisper size."""
    from ..backends import get_stt_model_configs

    if model in OPENAI_STT_ALIASES:
        return default_size
    for cfg in get_stt_model_configs():
        if model in (cfg.model_name, cfg.model_size):
            return cfg.model_size
    known = [e["id"] for e in _stt_model_entries()]
    raise OpenAIError(
        404,
        f"The transcription model '{model}' does not exist. Available models: {', '.join(known)}.",
        param="model",
        code="model_not_found",
    )


def resolve_model(model: str, profile) -> tuple[str, str | None]:
    """Map the request's ``model`` onto ``(engine, model_size)``.

    ``model_size`` is ``None`` for engines with a single variant.
    """
    from ..backends import enabled_tts_engines, engine_has_model_sizes, get_tts_model_configs
    from ..services import profiles

    if model in OPENAI_MODEL_ALIASES:
        engine = profiles.default_engine_for_profile(profile)
    elif model in enabled_tts_engines():
        engine = model
    else:
        cfg = next((c for c in get_tts_model_configs() if c.model_name == model), None)
        if cfg is None:
            known = [e["id"] for e in _model_entries()]
            raise OpenAIError(
                404,
                f"The model '{model}' does not exist. Available models: {', '.join(known)}.",
                param="model",
                code="model_not_found",
            )
        return cfg.engine, (cfg.model_size if engine_has_model_sizes(cfg.engine) else None)

    if not engine_has_model_sizes(engine):
        return engine, None
    # Alias or bare engine name: the profile's pinned size wins when this
    # engine ships it; otherwise the first registered variant is the default.
    pinned = getattr(profile, "default_model_size", None)
    if pinned and profiles.model_size_valid_for_engine(engine, pinned):
        return engine, pinned
    default_cfg = next(c for c in get_tts_model_configs() if c.engine == engine)
    return engine, default_cfg.model_size


def encode_audio(audio: np.ndarray, sample_rate: int, response_format: str) -> tuple[bytes, str]:
    """Encode float audio into the requested container; returns (bytes, media type)."""
    import io

    if response_format == "pcm":
        # OpenAI defines pcm as headerless 16-bit mono at 24 kHz; the body
        # carries no rate, so engines at another rate (LuxTTS: 48 kHz) must be resampled.
        if sample_rate != PCM_SAMPLE_RATE:
            import librosa

            audio = librosa.resample(audio.astype(np.float32), orig_sr=sample_rate, target_sr=PCM_SAMPLE_RATE)
        pcm = np.clip(audio, -1.0, 1.0)
        return (pcm * 32767).astype("<i2").tobytes(), "audio/pcm"

    if response_format in _SOUNDFILE_FORMATS:
        fmt, subtype, media_type = _SOUNDFILE_FORMATS[response_format]
        if fmt not in sf.available_formats():
            raise OpenAIError(
                400,
                f"response_format '{response_format}' is not supported by this server's libsndfile build.",
                param="response_format",
                code="unsupported_format",
            )
        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format=fmt, subtype=subtype)
        return buffer.getvalue(), media_type

    ffmpeg_args, media_type = _FFMPEG_FORMATS[response_format]
    if shutil.which("ffmpeg") is None:
        raise OpenAIError(
            400,
            f"response_format '{response_format}' requires ffmpeg, which is not installed on this server. "
            f"Supported formats here: {', '.join(_available_formats())}.",
            param="response_format",
            code="unsupported_format",
        )
    wav = io.BytesIO()
    sf.write(wav, audio, sample_rate, format="WAV", subtype="PCM_16")
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *ffmpeg_args, "pipe:1"],
            input=wav.getvalue(),
            capture_output=True,
            timeout=120,
            check=False,
            env=tool_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise OpenAIError(500, "ffmpeg timed out while encoding.", error_type="server_error") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise OpenAIError(500, f"ffmpeg failed to encode audio: {stderr}", error_type="server_error")
    return result.stdout, media_type


def apply_speed(audio: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Time-stretch without changing pitch. ``speed`` > 1 shortens the clip."""
    if abs(speed - 1.0) < 1e-3 or audio.size == 0:
        return audio
    import librosa

    stretched = librosa.effects.time_stretch(audio.astype(np.float32), rate=speed)
    return stretched.astype(audio.dtype, copy=False)


def _voice_choices_hint(db: Session, limit: int = 20) -> str:
    names = voices_service.profile_names(db)
    shown = ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")
    saved = f"Saved voices: {shown}. " if names else "No voice profiles are saved yet. "
    return (
        f"{saved}Built-in preset voices use '<engine>:<voice_id>', for example 'kokoro:af_heart'. "
        "GET /v1/audio/voices lists every voice."
    )


def _compatible_engines(profile) -> list[str]:
    from ..backends import enabled_tts_engines
    from ..services import profiles

    compatible = []
    for engine in enabled_tts_engines():
        try:
            profiles.validate_profile_engine(profile, engine)
        except ValueError:
            continue
        compatible.append(engine)
    return compatible


@router.get("/v1/models")
async def list_models():
    """List every id the speech and transcription routes accept as ``model``."""
    return {"object": "list", "data": _model_entries() + _stt_model_entries()}


@router.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    entries = _model_entries() + _stt_model_entries()
    for entry in entries:
        if entry["id"] == model_id:
            return entry
    return OpenAIError(
        404,
        f"The model '{model_id}' does not exist. Available models: {', '.join(e['id'] for e in entries)}.",
        param="model",
        code="model_not_found",
    ).response()


@router.get("/v1/audio/voices")
async def list_voices(db: Session = Depends(get_db)):
    """Saved voice profiles and built-in preset voices; each ``id`` is a valid speech ``voice``."""
    return {"object": "list", "data": voices_service.list_voices(db)}


@router.post("/v1/audio/speech")
async def create_speech(request: Request, db: Session = Depends(get_db)):
    """Synthesize ``input`` in a Voicebox voice and return the encoded audio."""
    try:
        return await _create_speech(request, db)
    except OpenAIError as e:
        return e.response()
    except HTTPException as e:
        detail = e.detail if isinstance(e.detail, str) else str(e.detail)
        return OpenAIError(e.status_code, detail).response()


async def _create_speech(request: Request, db: Session) -> Response:
    from ..backends import (
        engine_needs_trim,
        engine_retries_runaway,
        ensure_model_cached_or_raise,
        get_tts_backend_for_engine,
        load_engine_model,
    )
    from ..mcp_server.resolve import resolve_profile
    from ..services import profiles
    from ..services.generation import release_generation_memory
    from ..utils.chunked_tts import generate_chunked

    try:
        body = await request.json()
    except ValueError as exc:
        raise OpenAIError(400, "Request body must be valid JSON.") from exc
    if not isinstance(body, dict):
        raise OpenAIError(400, "Request body must be a JSON object.")
    try:
        data = SpeechRequest.model_validate(body)
    except ValidationError as exc:
        first = exc.errors()[0]
        param = ".".join(str(p) for p in first.get("loc", ())) or None
        raise OpenAIError(400, f"Invalid value for '{param}': {first['msg']}", param=param) from exc

    if data.response_format not in _available_formats():
        raise OpenAIError(
            400,
            f"Invalid response_format '{data.response_format}'. Supported on this server: "
            f"{', '.join(_available_formats())}.",
            param="response_format",
            code="unsupported_format",
        )

    text = to_speakable(data.input)
    if not text:
        raise OpenAIError(
            400,
            "Nothing left to speak in 'input' after removing markdown formatting.",
            param="input",
            code="empty_input",
        )

    client_id = request.headers.get("X-Voicebox-Client-Id")
    profile = resolve_profile(data.voice or None, client_id, db)
    preset = None
    if profile is None and data.voice:
        preset = voices_service.find_preset_voice(data.voice)
        if preset is not None:
            profile = voices_service.preset_as_profile(preset)
    if profile is None:
        if data.voice:
            raise OpenAIError(
                400,
                f"Voice '{data.voice}' is not a Voicebox voice. {_voice_choices_hint(db)}",
                param="voice",
                code="voice_not_found",
            )
        raise OpenAIError(
            400,
            "No voice given and no default voice configured. Pass `voice` (a profile name or id), "
            "or set a default in Voicebox → Settings → MCP.",
            param="voice",
            code="voice_required",
        )

    engine, model_size = resolve_model(data.model, profile)
    try:
        profiles.validate_profile_engine(profile, engine)
    except ValueError as exc:
        compatible = _compatible_engines(profile)
        hint = (
            f" Engines that can render this voice: {', '.join(compatible)} (or 'tts-1' for its own engine)."
            if compatible
            else ""
        )
        raise OpenAIError(400, f"{str(exc).rstrip('.')}.{hint}", param="model", code="engine_not_compatible") from exc

    try:
        await ensure_model_cached_or_raise(engine, model_size or "default")
    except HTTPException as exc:
        raise OpenAIError(
            400,
            f"The model for '{data.model}' (engine '{engine}') is not downloaded yet. "
            "Download it in Voicebox → Models, or POST /models/load.",
            param="model",
            code="model_not_downloaded",
        ) from exc
    await load_engine_model(engine, model_size or "default")
    tts_model = get_tts_backend_for_engine(engine)

    if preset is not None:
        voice_prompt = {
            "voice_type": "preset",
            "preset_engine": preset["engine"],
            "preset_voice_id": preset["voice_id"],
        }
    else:
        voice_prompt = await profiles.create_voice_prompt_for_profile(str(profile.id), db, engine=engine)

    trim_fn = None
    runaway_detector = None
    if engine_needs_trim(engine):
        from ..utils.audio import trim_tts_output

        trim_fn = trim_tts_output
    if engine_retries_runaway(engine):
        from ..utils.audio import has_tts_runaway

        runaway_detector = has_tts_runaway

    started = time.monotonic()
    try:
        audio, sample_rate = await generate_chunked(
            tts_model,
            text,
            voice_prompt,
            language=getattr(profile, "language", None) or "en",
            instruct=data.instructions,
            trim_fn=trim_fn,
            runaway_detector=runaway_detector,
        )
    finally:
        release_generation_memory(tts_model)

    if profile.effects_chain:
        import json

        from ..utils.effects import apply_effects

        try:
            effects_chain = json.loads(profile.effects_chain)
        except ValueError:
            effects_chain = None
        if effects_chain:
            audio = apply_effects(audio, sample_rate, effects_chain)

    from ..utils.audio import normalize_audio

    audio = normalize_audio(audio)
    audio = apply_speed(audio, sample_rate, data.speed)
    content, media_type = encode_audio(audio, sample_rate, data.response_format)

    logger.info(
        "OpenAI-compat speech: profile=%s engine=%s format=%s %.1fs audio in %.1fs",
        profile.name,
        engine,
        data.response_format,
        len(audio) / sample_rate,
        time.monotonic() - started,
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="speech.{data.response_format}"'},
    )


# ─── /v1/audio/transcriptions ─────────────────────────────────────────────


@router.post("/v1/audio/transcriptions")
async def create_transcription(request: Request):
    """Transcribe an uploaded clip with Voicebox's local Whisper."""
    try:
        return await _create_transcription(request)
    except OpenAIError as e:
        return e.response()
    except HTTPException as e:
        detail = e.detail if isinstance(e.detail, str) else str(e.detail)
        return OpenAIError(e.status_code, detail).response()


def _form_str(form, name: str) -> str | None:
    value = form.get(name)
    if value is None or not isinstance(value, str):
        return None
    return value.strip() or None


def _whisper_languages() -> dict[str, str]:
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
    except ImportError:
        return {}
    return dict(LANGUAGES)


async def _create_transcription(request: Request) -> Response:
    from ..backends import load_stt_model, stt_language_error, stt_model_loaded, stt_model_name
    from ..services import transcribe as transcribe_service
    from ..utils.audio import load_audio, save_audio

    if "multipart/form-data" not in request.headers.get("content-type", ""):
        raise OpenAIError(
            400,
            "Send the request as multipart/form-data with the audio in a 'file' field.",
            param="file",
            code="invalid_content_type",
        )
    try:
        form = await request.form()
    except Exception as exc:
        raise OpenAIError(400, f"Could not parse the multipart body: {exc}", param="file") from exc

    upload = form.get("file")
    if upload is None or isinstance(upload, str):
        raise OpenAIError(
            400,
            "Missing 'file'. Send the audio as a multipart file field named 'file'.",
            param="file",
            code="missing_file",
        )

    model = _form_str(form, "model")
    if model is None:
        raise OpenAIError(
            400,
            f"Missing 'model'. Use 'whisper-1' or one of: {', '.join(e['id'] for e in _stt_model_entries())}.",
            param="model",
            code="missing_model",
        )

    response_format = _form_str(form, "response_format") or "json"
    if response_format not in TRANSCRIPTION_FORMATS:
        raise OpenAIError(
            400,
            f"Invalid response_format '{response_format}'. Supported: {', '.join(TRANSCRIPTION_FORMATS)}.",
            param="response_format",
            code="unsupported_format",
        )

    granularities = [
        str(value).strip()
        for key in ("timestamp_granularities[]", "timestamp_granularities")
        for value in form.getlist(key)
        if isinstance(value, str) and value.strip()
    ]
    unknown = [g for g in granularities if g not in TIMESTAMP_GRANULARITIES]
    if unknown:
        raise OpenAIError(
            400,
            f"Invalid timestamp_granularities '{unknown[0]}'. Supported: {', '.join(TIMESTAMP_GRANULARITIES)}.",
            param="timestamp_granularities",
            code="invalid_value",
        )
    # OpenAI only honours granularities with verbose_json; segments are the default.
    if response_format != "verbose_json":
        granularities = []
    elif not granularities:
        granularities = ["segment"]

    language = _form_str(form, "language")
    if language is not None:
        language = language.lower()
        known_languages = _whisper_languages()
        if known_languages and language not in known_languages:
            raise OpenAIError(
                400,
                f"Invalid language '{language}'. Use an ISO-639-1 code Whisper knows: {', '.join(sorted(known_languages))}.",
                param="language",
                code="unsupported_language",
            )

    suffix = Path(upload.filename or "").suffix.lower()
    if suffix and suffix not in TRANSCRIPTION_INPUT_EXTS:
        raise OpenAIError(
            400,
            f"Unsupported file type '{suffix}'. Supported: {', '.join(e.lstrip('.') for e in TRANSCRIPTION_INPUT_EXTS)}.",
            param="file",
            code="unsupported_file",
        )

    whisper = transcribe_service.get_whisper_model()
    model_size = resolve_stt_model(model, whisper.model_size)
    language_problem = stt_language_error(model_size, language)
    if language_problem:
        raise OpenAIError(400, language_problem, param="language", code="unsupported_language")
    if not stt_model_loaded(whisper, model_size) and not whisper._is_model_cached(model_size):
        raise OpenAIError(
            400,
            f"Transcription model '{model_size}' is not downloaded yet. Download it in Voicebox → Models, "
            f'or POST /models/download with {{"model_name": "{stt_model_name(model_size)}"}}.',
            param="model",
            code="model_not_downloaded",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix or ".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        total = 0
        while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
            total += len(chunk)
            if total > MAX_TRANSCRIPTION_BYTES:
                break
            tmp.write(chunk)
    stt_path = tmp_path
    try:
        if total > MAX_TRANSCRIPTION_BYTES:
            raise OpenAIError(
                413,
                f"The file is larger than the {MAX_TRANSCRIPTION_BYTES // (1024 * 1024)} MB limit.",
                param="file",
                code="file_too_large",
            )
        if total == 0:
            raise OpenAIError(400, "The uploaded file is empty.", param="file", code="empty_file")

        try:
            audio, sr = await asyncio.to_thread(load_audio, str(tmp_path))
        except Exception as exc:
            raise OpenAIError(
                400,
                f"Could not decode the audio file: {exc}. Supported: "
                f"{', '.join(e.lstrip('.') for e in TRANSCRIPTION_INPUT_EXTS)}.",
                param="file",
                code="invalid_audio",
            ) from exc
        duration = len(audio) / sr if sr else 0.0

        # Whisper's MLX decoder only reads WAV/FLAC/MP3/Vorbis; hand it the PCM librosa decoded.
        if tmp_path.suffix != ".wav":
            stt_path = tmp_path.with_name(tmp_path.name + ".stt.wav")
            await asyncio.to_thread(save_audio, audio, str(stt_path), sr)

        await load_stt_model(whisper, model_size)
        started = time.monotonic()
        if response_format in ("json", "text"):
            text = (await whisper.transcribe(str(stt_path), language, model_size)).strip()
            transcript = TimedTranscript(text=text, language=language, duration=duration)
        else:
            transcript = await _transcribe_timed(whisper, str(stt_path), language, model_size, "word" in granularities)
            transcript.duration = duration
        logger.info(
            "OpenAI-compat transcription: model=%s format=%s %.1fs audio in %.1fs",
            model_size,
            response_format,
            duration,
            time.monotonic() - started,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        if stt_path != tmp_path:
            stt_path.unlink(missing_ok=True)

    return format_transcription(transcript, response_format, granularities)


async def _transcribe_timed(whisper, path: str, language: str | None, model_size: str, words: bool) -> TimedTranscript:
    """Timed transcript, or one clip-long segment from a backend that only returns text."""
    transcribe_timed = getattr(whisper, "transcribe_timed", None)
    if transcribe_timed is not None:
        return await transcribe_timed(path, language, model_size, word_timestamps=words)
    text = (await whisper.transcribe(path, language, model_size)).strip()
    return TimedTranscript(text=text, language=language)


def format_transcription(
    transcript: TimedTranscript,
    response_format: str,
    granularities: list[str] | tuple[str, ...] = ("segment",),
) -> Response:
    """Render a transcript in an OpenAI ``response_format``."""
    text = transcript.text.strip()
    duration = transcript.duration or 0.0
    segments = transcript.segments or single_segment(text, duration)
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "srt":
        return PlainTextResponse(to_srt(segments), media_type="application/x-subrip")
    if response_format == "vtt":
        return PlainTextResponse(to_vtt(segments), media_type="text/vtt")
    if response_format == "verbose_json":
        body: dict[str, Any] = {
            "task": "transcribe",
            "language": _whisper_languages().get(transcript.language or "", "unknown"),
            "duration": round(duration, 3),
            "text": text,
        }
        if "word" in granularities:
            body["words"] = [
                {"word": word.word.strip(), "start": word.start, "end": word.end}
                for seg in segments
                for word in seg.words or []
            ]
        if "segment" in granularities:
            body["segments"] = [
                {
                    "id": seg.id,
                    "seek": seg.seek or 0,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "tokens": [],
                    "temperature": seg.temperature or 0.0,
                    "avg_logprob": seg.avg_logprob or 0.0,
                    "compression_ratio": seg.compression_ratio or 0.0,
                    "no_speech_prob": seg.no_speech_prob or 0.0,
                }
                for seg in segments
            ]
        return JSONResponse(body)
    return JSONResponse({"text": text})


# ─── OpenAI error bodies for everything under /v1 ─────────────────────────


def _is_v1(request: Request) -> bool:
    path = request.url.path
    return path == "/v1" or path.startswith("/v1/")


def _v1_endpoints() -> list[str]:
    endpoints = []
    for route in router.routes:
        path = getattr(route, "path", "")
        if path.startswith("/v1/"):
            for method in sorted(getattr(route, "methods", None) or ()):
                if method != "HEAD":
                    endpoints.append(f"{method} {path}")
    return endpoints


async def _v1_http_error(request: Request, exc: StarletteHTTPException):
    if not _is_v1(request):
        return await http_exception_handler(request, exc)
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    code = None
    if exc.status_code == 404 and detail == "Not Found":
        detail = f"Unknown endpoint {request.method} {request.url.path}. Available: {', '.join(_v1_endpoints())}."
        code = "unknown_url"
    elif exc.status_code == 405:
        allowed = (exc.headers or {}).get("Allow", "")
        detail = f"{request.method} is not allowed on {request.url.path}. Allowed: {allowed}."
        code = "method_not_allowed"
    error_type = "server_error" if exc.status_code >= 500 else "invalid_request_error"
    response = OpenAIError(exc.status_code, detail, error_type=error_type, code=code).response()
    if exc.headers:
        response.headers.update(exc.headers)
    return response


async def _v1_validation_error(request: Request, exc: RequestValidationError):
    if not _is_v1(request):
        return await request_validation_exception_handler(request, exc)
    first = exc.errors()[0] if exc.errors() else {}
    loc = [str(p) for p in first.get("loc", ()) if p not in ("body", "query", "path", "header")]
    param = ".".join(loc) or None
    return OpenAIError(
        400, f"Invalid value for '{param}': {first.get('msg', 'invalid request')}", param=param
    ).response()


async def _v1_server_error(request: Request, exc: Exception):
    if not _is_v1(request):
        return PlainTextResponse("Internal Server Error", status_code=500)
    return OpenAIError(500, f"Internal error: {exc}", error_type="server_error").response()


def install_error_handlers(app: FastAPI) -> None:
    """Render every error under ``/v1`` in OpenAI's envelope; other paths keep FastAPI's defaults."""
    app.add_exception_handler(StarletteHTTPException, _v1_http_error)
    app.add_exception_handler(RequestValidationError, _v1_validation_error)
    app.add_exception_handler(Exception, _v1_server_error)
