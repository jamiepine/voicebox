"""TTS generation endpoints."""

import asyncio
import base64
import logging
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from .. import config, models
from ..services import history, personality, profiles, settings as settings_service, tts
from ..database import Generation as DBGeneration, VoiceProfile as DBVoiceProfile, get_db
from ..services.generation import release_generation_memory, run_generation
from ..services.task_queue import cancel_generation as cancel_generation_job, enqueue_generation
from ..utils.audio import load_audio
from ..utils.tasks import get_task_manager

logger = logging.getLogger(__name__)

router = APIRouter()

IMPORTED_AUDIO_PROFILE_NAME = "Imported Audio"
IMPORT_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}
IMPORT_AUDIO_MAX_BYTES = 200 * 1024 * 1024  # 200 MB


def _get_or_create_import_profile(db: Session) -> DBVoiceProfile:
    """Singleton profile every imported audio clip points at — keeps the
    Generation FK happy without making profile_id nullable across the schema."""
    row = (
        db.query(DBVoiceProfile)
        .filter(DBVoiceProfile.name == IMPORTED_AUDIO_PROFILE_NAME)
        .first()
    )
    if row is not None:
        return row
    row = DBVoiceProfile(
        id=str(uuid.uuid4()),
        name=IMPORTED_AUDIO_PROFILE_NAME,
        description="External audio imported into a story timeline.",
        language="en",
        voice_type="import",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _resolve_generation_engine(data: models.GenerationRequest, profile) -> str:
    return data.engine or profiles.default_engine_for_profile(profile)


def _resolve_generation_model_size(
    data: models.GenerationRequest,
    profile,
    engine: str,
) -> str | None:
    """Size for *engine*: the request's explicit size, else the profile's pinned
    size when *engine* ships it, else the historical 1.7B default."""
    from ..backends import engine_has_model_sizes

    if not engine_has_model_sizes(engine):
        return None
    if "model_size" in data.model_fields_set and data.model_size:
        return data.model_size
    pinned = getattr(profile, "default_model_size", None)
    if pinned and profiles.model_size_valid_for_engine(engine, pinned):
        return pinned
    return data.model_size or "1.7B"


@router.post(
    "/generate",
    response_model=models.GenerationResponse,
    operation_id="generate_speech_generate_post",
)
async def generate_speech_endpoint(
    data: models.GenerationRequest,
    db: Session = Depends(get_db),
):
    """Generate speech from text using a voice profile.

    A control the chosen engine can't honour (instruct, a language it doesn't
    speak, personality on a voice without one) is refused with a 400 that
    names the fix, rather than dropped.
    """
    return await generate_speech(data, db, strict_controls=True)


def _check_controls(data: models.GenerationRequest, profile, engine: str, model_size) -> None:
    from ..services.engine_capabilities import check_generation_controls

    try:
        check_generation_controls(
            engine=engine,
            model_size=model_size,
            language=data.language,
            instruct=data.instruct,
            personality=data.personality,
            profile=profile,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def generate_speech(
    data: models.GenerationRequest,
    db: Session,
    source: "models.GenerationSource | None" = None,
    *,
    strict_controls: bool = False,
):
    task_manager = get_task_manager()
    generation_id = str(uuid.uuid4())

    profile = await profiles.get_profile(data.profile_id, db)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    from ..backends import engine_has_model_sizes

    engine = _resolve_generation_engine(data, profile)
    try:
        profiles.validate_profile_engine(profile, engine)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    model_size = _resolve_generation_model_size(data, profile, engine)

    if strict_controls:
        _check_controls(data, profile, engine, model_size)
    elif data.language == "sl":
        # Slovene is only accepted by the request schema for engines that speak it;
        # lenient agent paths (MCP, /speak) must not queue it for an engine that ignores it.
        _check_controls(
            data.model_copy(update={"instruct": None, "personality": False}), profile, engine, model_size
        )

    if data.require_downloaded:
        from ..services.readiness import require_speech_model_downloaded

        require_speech_model_downloaded(engine, model_size)

    text = data.text
    resolved_source: models.GenerationSource = source or "manual"
    if data.personality and getattr(profile, "personality", None):
        # Speak-in-character shares the single refinement LLM configured in
        # Settings → Model Management (capture_settings.llm_model) — without
        # threading it through here, rewrite_as_profile() falls back to
        # whatever the LLM backend singleton last happened to load, ignoring
        # the user's selection.
        refinement_model_size = settings_service.get_capture_settings(db).llm_model
        try:
            llm_result = await personality.rewrite_as_profile(
                profile.personality, data.text, model_size=refinement_model_size
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        text = llm_result.text.strip()
        if not text:
            raise HTTPException(status_code=500, detail="LLM produced empty output; nothing to speak.")
        if not source:
            resolved_source = "personality_speak"

    generation = await history.create_generation(
        profile_id=data.profile_id,
        text=text,
        language=data.language,
        audio_path="",
        duration=0,
        seed=data.seed,
        db=db,
        instruct=data.instruct,
        generation_id=generation_id,
        status="generating",
        engine=engine,
        model_size=model_size if engine_has_model_sizes(engine) else None,
        source=resolved_source,
    )

    task_manager.start_generation(
        task_id=generation_id,
        profile_id=data.profile_id,
        text=text,
    )

    effects_chain_config = None
    if data.effects_chain is not None:
        effects_chain_config = [e.model_dump() for e in data.effects_chain]
    else:
        import json as _json

        profile_obj = db.query(DBVoiceProfile).filter_by(id=data.profile_id).first()
        if profile_obj and profile_obj.effects_chain:
            try:
                effects_chain_config = _json.loads(profile_obj.effects_chain)
            except Exception:
                pass

    enqueue_generation(
        generation_id,
        run_generation(
            generation_id=generation_id,
            profile_id=data.profile_id,
            text=text,
            language=data.language,
            engine=engine,
            model_size=model_size,
            seed=data.seed,
            normalize=data.normalize,
            loudness_lufs=data.loudness_lufs,
            effects_chain=effects_chain_config,
            instruct=data.instruct,
            mode="generate",
            max_chunk_chars=data.max_chunk_chars,
            crossfade_ms=data.crossfade_ms,
        )
    )

    return generation


@router.post("/generate/{generation_id}/retry", response_model=models.GenerationResponse)
async def retry_generation(generation_id: str, db: Session = Depends(get_db)):
    """Retry a failed generation using the same parameters."""
    gen = db.query(DBGeneration).filter_by(id=generation_id).first()
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found")

    if (gen.status or "completed") != "failed":
        raise HTTPException(status_code=400, detail="Only failed generations can be retried")

    gen.status = "generating"
    gen.error = None
    gen.audio_path = ""
    gen.duration = 0
    db.commit()
    db.refresh(gen)

    task_manager = get_task_manager()
    task_manager.start_generation(
        task_id=generation_id,
        profile_id=gen.profile_id,
        text=gen.text,
    )

    enqueue_generation(
        generation_id,
        run_generation(
            generation_id=generation_id,
            profile_id=gen.profile_id,
            text=gen.text,
            language=gen.language,
            engine=gen.engine or "qwen",
            model_size=gen.model_size or "1.7B",
            seed=gen.seed,
            instruct=gen.instruct,
            mode="retry",
        )
    )

    return models.GenerationResponse.model_validate(gen)


@router.post(
    "/generate/{generation_id}/regenerate",
    response_model=models.GenerationResponse,
)
async def regenerate_generation(generation_id: str, db: Session = Depends(get_db)):
    """Re-run TTS with the same parameters and save the result as a new version."""
    gen = db.query(DBGeneration).filter_by(id=generation_id).first()
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found")
    if (gen.status or "completed") != "completed":
        raise HTTPException(status_code=400, detail="Generation must be completed to regenerate")

    gen.status = "generating"
    gen.error = None
    db.commit()
    db.refresh(gen)

    task_manager = get_task_manager()
    task_manager.start_generation(
        task_id=generation_id,
        profile_id=gen.profile_id,
        text=gen.text,
    )

    version_id = str(uuid.uuid4())

    enqueue_generation(
        generation_id,
        run_generation(
            generation_id=generation_id,
            profile_id=gen.profile_id,
            text=gen.text,
            language=gen.language,
            engine=gen.engine or "qwen",
            model_size=gen.model_size or "1.7B",
            seed=gen.seed,
            instruct=gen.instruct,
            mode="regenerate",
            version_id=version_id,
        )
    )

    return models.GenerationResponse.model_validate(gen)


@router.post("/generate/{generation_id}/cancel")
async def cancel_generation(generation_id: str, db: Session = Depends(get_db)):
    """Cancel a queued or running generation."""
    gen = db.query(DBGeneration).filter_by(id=generation_id).first()
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found")

    if (gen.status or "completed") not in ("loading_model", "generating"):
        raise HTTPException(status_code=400, detail="Only active generations can be cancelled")

    cancellation_state = cancel_generation_job(generation_id)
    if cancellation_state is None:
        # Row says active but the worker is no longer tracking it — the gen
        # coroutine exited without writing a terminal status (most often a
        # SQLite lock racing with the failed-status write inside the worker's
        # exception handler). Fail the row here so the user can move on.
        task_manager = get_task_manager()
        task_manager.complete_generation(generation_id)
        await history.update_generation_status(
            generation_id=generation_id,
            status="failed",
            db=db,
            error="Generation orphaned by worker",
        )
        return {"message": "Orphaned generation cleared"}

    if cancellation_state == "queued":
        task_manager = get_task_manager()
        task_manager.complete_generation(generation_id)
        await history.update_generation_status(
            generation_id=generation_id,
            status="failed",
            db=db,
            error="Generation cancelled",
        )
        return {"message": "Queued generation cancelled"}

    return {"message": "Generation cancellation requested"}


@router.get("/generate/{generation_id}/status")
async def get_generation_status(generation_id: str, db: Session = Depends(get_db)):
    """SSE endpoint that streams generation status updates."""
    import json

    async def event_stream():
        try:
            while True:
                db.expire_all()
                gen = db.query(DBGeneration).filter_by(id=generation_id).first()
                if not gen:
                    yield f"data: {json.dumps({'status': 'not_found', 'id': generation_id})}\n\n"
                    return

                payload = {
                    "id": gen.id,
                    "status": gen.status or "completed",
                    "duration": gen.duration,
                    "error": gen.error,
                    # Agent-originated sources ("mcp", "rest") skip main-window
                    # autoplay — the floating pill plays those directly.
                    "source": gen.source,
                }
                yield f"data: {json.dumps(payload)}\n\n"

                if (gen.status or "completed") in ("completed", "failed"):
                    return

                await asyncio.sleep(1)
        except (BrokenPipeError, ConnectionResetError, asyncio.CancelledError):
            logger.debug("SSE client disconnected for generation %s", generation_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _synthesize(
    data: models.GenerationRequest,
    db: Session,
    *,
    apply_volume: bool = True,
) -> tuple[np.ndarray, int]:
    """Synthesize the request's text in its voice profile, with the request's or the profile's effects.

    Shared by the routes that answer with audio instead of a history entry. With
    ``apply_volume`` the request's ``loudness_lufs`` target, or else the default
    normalization, is applied; callers that join several takes turn it off and
    level the result themselves.
    """
    from ..backends import (
        engine_needs_trim,
        engine_retries_runaway,
        ensure_model_cached_or_raise,
        get_tts_backend_for_engine,
        load_engine_model,
    )

    profile = await profiles.get_profile(data.profile_id, db)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    engine = _resolve_generation_engine(data, profile)
    try:
        profiles.validate_profile_engine(profile, engine)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # Single-size engines keep receiving the historical "1.7B" placeholder.
    model_size = _resolve_generation_model_size(data, profile, engine) or data.model_size or "1.7B"
    _check_controls(data, profile, engine, model_size)
    tts_model = get_tts_backend_for_engine(engine)

    await ensure_model_cached_or_raise(engine, model_size)
    await load_engine_model(engine, model_size)

    voice_prompt = await profiles.create_voice_prompt_for_profile(
        data.profile_id,
        db,
        engine=engine,
    )

    from ..utils.chunked_tts import generate_chunked_for_engine

    trim_fn = None
    runaway_detector = None
    if engine_needs_trim(engine):
        from ..utils.audio import trim_tts_output

        trim_fn = trim_tts_output
    if engine_retries_runaway(engine):
        from ..utils.audio import has_tts_runaway

        runaway_detector = has_tts_runaway

    try:
        audio, sample_rate = await generate_chunked_for_engine(
            tts_model,
            data.text,
            voice_prompt,
            engine=engine,
            language=data.language,
            seed=data.seed,
            instruct=data.instruct,
            max_chunk_chars=data.max_chunk_chars,
            crossfade_ms=data.crossfade_ms,
            trim_fn=trim_fn,
            runaway_detector=runaway_detector,
        )
    finally:
        release_generation_memory(tts_model)

    effects_chain_config = None
    if data.effects_chain is not None:
        effects_chain_config = [e.model_dump() for e in data.effects_chain]
    elif profile.effects_chain:
        import json as _json

        try:
            effects_chain_config = _json.loads(profile.effects_chain)
        except Exception:
            effects_chain_config = None

    if effects_chain_config:
        from ..utils.effects import apply_effects

        audio = apply_effects(audio, sample_rate, effects_chain_config)

    if apply_volume:
        audio, _ = _apply_volume(audio, sample_rate, normalize=data.normalize, loudness_lufs=data.loudness_lufs)

    return audio, sample_rate


def _apply_volume(
    audio: np.ndarray,
    sample_rate: int,
    *,
    normalize: bool,
    loudness_lufs: float | None,
) -> tuple[np.ndarray, float | None]:
    """Level to the loudness target when one is set, else the default normalization.

    Returns the audio and its measured loudness when a target was applied.
    """
    from ..utils.audio import normalize_audio, normalize_loudness

    if loudness_lufs is not None:
        return normalize_loudness(audio, sample_rate, loudness_lufs)
    if normalize:
        return normalize_audio(audio), None
    return audio, None


@router.post("/generate/stream")
async def stream_speech(
    data: models.GenerationRequest,
    db: Session = Depends(get_db),
):
    """Generate speech and stream the WAV audio directly without saving to disk."""
    audio, sample_rate = await _synthesize(data, db)
    wav_bytes = tts.audio_to_wav_bytes(audio, sample_rate)

    async def _wav_stream():
        try:
            chunk_size = 64 * 1024
            for i in range(0, len(wav_bytes), chunk_size):
                yield wav_bytes[i : i + chunk_size]
        except (BrokenPipeError, ConnectionResetError, asyncio.CancelledError):
            logger.debug("Client disconnected during audio stream")

    return StreamingResponse(
        _wav_stream(),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="speech.wav"'},
    )


@router.post("/generate/with-timestamps", response_model=models.TimedSpeechResponse)
async def generate_with_timestamps(
    data: models.TimedGenerationRequest,
    db: Session = Depends(get_db),
):
    """Generate speech and return it with the start and end time of every word.

    For captions and word highlighting. The audio comes back as base64 WAV and
    is not saved to history. Words keep the script's spelling; their times come
    from the local speech recognizer when its model is downloaded (``alignment``
    ``recognized``) or are estimated from the speech span (``estimated``).
    Runs on the generation queue, after the generations already waiting.
    """
    from ..services.task_queue import run_in_queue

    return await run_in_queue(lambda: _speak_with_timestamps(data, db))


async def _speak_with_timestamps(data: models.TimedGenerationRequest, db: Session) -> models.TimedSpeechResponse:
    audio, sample_rate = await _synthesize(data, db, apply_volume=False)
    audio, measured = _apply_volume(audio, sample_rate, normalize=data.normalize, loudness_lufs=data.loudness_lufs)
    words, method, stt_model = await _time_words_or_400(
        audio,
        sample_rate,
        data.text,
        language=data.language,
        mode=data.alignment,
        stt_model=data.stt_model,
    )
    return models.TimedSpeechResponse(
        audio_base64=base64.b64encode(tts.audio_to_wav_bytes(audio, sample_rate)).decode("ascii"),
        sample_rate=sample_rate,
        duration=round(len(audio) / sample_rate, 3),
        text=data.text,
        words=[models.TimedWordResponse(**w.model_dump()) for w in words],
        alignment=method,
        stt_model=stt_model,
        loudness_lufs=_round_lufs(measured),
    )


@router.post("/generate/dialogue", response_model=models.DialogueResponse, response_model_exclude_none=True)
async def generate_dialogue(
    data: models.DialogueRequest,
    db: Session = Depends(get_db),
):
    """Speak several lines, each in its own voice profile, as one recording.

    Lines are generated in order and joined with ``gap_ms`` of silence. Each
    line is normalized on its own (so the voices sit at the same level) and the
    loudness target, when set, is applied to the whole recording. With
    ``timestamps`` every line also carries its words' times. Runs on the
    generation queue as one job, after the generations already waiting.
    """
    from ..services.task_queue import run_in_queue

    return await run_in_queue(lambda: _speak_dialogue(data, db))


async def _speak_dialogue(data: models.DialogueRequest, db: Session) -> models.DialogueResponse:
    from ..utils.word_timing import offset_words

    takes: list[np.ndarray] = []
    sample_rate: int | None = None
    for line in data.lines:
        request = models.GenerationRequest(
            profile_id=line.profile_id,
            text=line.text,
            language=line.language or data.language,
            engine=line.engine,
            instruct=line.instruct,
            seed=data.seed,
            normalize=data.normalize,
        )
        audio, rate = await _synthesize(request, db, apply_volume=False)
        if data.normalize:
            audio, _ = _apply_volume(audio, rate, normalize=True, loudness_lufs=None)
        if sample_rate is not None and rate != sample_rate:
            audio = await asyncio.to_thread(_resample, audio, rate, sample_rate)
        sample_rate = sample_rate or rate
        takes.append(np.asarray(audio, dtype=np.float32))

    assert sample_rate is not None  # lines has at least one item
    gap = np.zeros(int(sample_rate * data.gap_ms / 1000), dtype=np.float32)
    timings: list[models.DialogueLineTiming] = []
    pieces: list[np.ndarray] = []
    cursor = 0
    for index, (line, take) in enumerate(zip(data.lines, takes, strict=True)):
        if index:
            pieces.append(gap)
            cursor += len(gap)
        timings.append(
            models.DialogueLineTiming(
                index=index,
                profile_id=line.profile_id,
                text=line.text,
                start=round(cursor / sample_rate, 3),
                end=round((cursor + len(take)) / sample_rate, 3),
            )
        )
        pieces.append(take)
        cursor += len(take)
    recording = np.concatenate(pieces)
    recording, measured = _apply_volume(recording, sample_rate, normalize=False, loudness_lufs=data.loudness_lufs)

    method = stt_model = None
    if data.timestamps:
        for timing, line in zip(timings, data.lines, strict=True):
            first = round(timing.start * sample_rate)
            last = round(timing.end * sample_rate)
            words, method, stt_model = await _time_words_or_400(
                recording[first:last],
                sample_rate,
                line.text,
                language=line.language or data.language,
                mode=data.alignment,
                stt_model=data.stt_model,
            )
            timing.words = [models.TimedWordResponse(**w.model_dump()) for w in offset_words(words, timing.start)]

    return models.DialogueResponse(
        audio_base64=base64.b64encode(tts.audio_to_wav_bytes(recording, sample_rate)).decode("ascii"),
        sample_rate=sample_rate,
        duration=round(len(recording) / sample_rate, 3),
        lines=timings,
        alignment=method,
        stt_model=stt_model,
        loudness_lufs=_round_lufs(measured),
    )


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    import librosa  # lazy: heavy import

    return librosa.resample(audio, orig_sr=source_rate, target_sr=target_rate)


def _round_lufs(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


async def _time_words_or_400(audio: np.ndarray, sample_rate: int, text: str, **kwargs):
    from ..services.timed_speech import AlignmentUnavailableError, time_words

    try:
        return await time_words(audio, sample_rate, text, **kwargs)
    except AlignmentUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@router.post("/generate/import", response_model=models.GenerationResponse)
async def import_audio(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Register an external audio file as a generation row.

    Designed for the story timeline so users can drop in music or other
    non-TTS audio. The row points at a singleton "Imported Audio" profile
    so the existing generation/story plumbing keeps working unchanged."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMPORT_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{suffix}'. Allowed: {sorted(IMPORT_AUDIO_EXTENSIONS)}",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > IMPORT_AUDIO_MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {IMPORT_AUDIO_MAX_BYTES // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    audio_bytes = b"".join(chunks)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    generation_id = str(uuid.uuid4())
    target = config.get_generations_dir() / f"{generation_id}{suffix}"
    target.write_bytes(audio_bytes)

    try:
        audio, sr = load_audio(str(target))
        duration = float(len(audio) / sr) if sr else 0.0
    except Exception as decode_err:
        try:
            target.unlink()
        except OSError:
            pass
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio: {decode_err}",
        ) from decode_err

    profile = _get_or_create_import_profile(db)
    display_name = Path(file.filename or "Imported audio").stem or "Imported audio"

    return await history.create_generation(
        profile_id=profile.id,
        text=display_name,
        language="en",
        audio_path=config.to_storage_path(target),
        duration=duration,
        seed=None,
        db=db,
        generation_id=generation_id,
        status="completed",
        engine="import",
        model_size=None,
        source="import",
    )
