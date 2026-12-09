"""Transcription endpoints."""

import asyncio
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from .. import models
from ..services import transcribe
from ..services.task_queue import create_background_task
from ..utils import media, upload
from ..utils.tasks import get_task_manager
from ..utils.transcript import (
    SUBTITLE_MEDIA_TYPES,
    TIMESTAMP_GRANULARITIES,
    TRANSCRIPT_FORMATS,
    TimedTranscript,
    render,
)

router = APIRouter()

# Same set profiles.py accepts for voice samples. librosa picks its decoder from the
# file extension, so the temp file has to keep the uploaded one.
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".opus"}
ALLOWED_EXTS = ALLOWED_AUDIO_EXTS | upload.VIDEO_EXTS


def transcript_response(transcript: TimedTranscript, fmt: str, filename: str | None = None) -> Response:
    """JSON (text, duration, language, segments) or a rendered SRT/VTT/TXT file."""
    if fmt == "json":
        body = models.TranscriptionResponse(
            text=transcript.text,
            duration=transcript.duration or 0.0,
            language=transcript.language,
            segments=transcript.segments,
        )
        return JSONResponse(body.model_dump(mode="json", exclude_none=True))
    headers = {"Content-Disposition": f'inline; filename="{filename}.{fmt}"'} if filename else None
    return Response(render(transcript, fmt), media_type=SUBTITLE_MEDIA_TYPES[fmt], headers=headers)


@router.post("/transcribe", response_model=models.TranscriptionResponse, response_model_exclude_none=True)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str | None = Form(None),
    model: str | None = Form(None),
    timestamps: str = Form("none"),
    format: str = Form("json"),  # noqa: A002
):
    """Transcribe an audio or video file (mp4, mov, mkv, webm, m4v; the audio track is extracted with ffmpeg).

    ``timestamps`` is ``none`` (text only, the default), ``segments`` or ``words``.
    ``format`` is ``json`` (default), ``srt``, ``vtt`` or ``txt``; subtitle formats
    always use segment times.
    """
    if timestamps not in TIMESTAMP_GRANULARITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid timestamps '{timestamps}'. Must be one of: {', '.join(TIMESTAMP_GRANULARITIES)}",
        )
    if format not in TRANSCRIPT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format '{format}'. Must be one of: {', '.join(TRANSCRIPT_FORMATS)}",
        )
    timed = timestamps != "none" or format in ("srt", "vtt")
    uploaded_ext = Path(file.filename or "").suffix.lower()
    file_suffix = uploaded_ext if uploaded_ext in ALLOWED_EXTS else ".wav"

    try:
        tmp_path = await upload.save_upload(file, file_suffix)
    except upload.UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))

    stt_path = tmp_path
    decode_path = tmp_path
    try:
        from ..backends import WHISPER_HF_REPOS, load_stt_model
        from ..utils.audio import load_audio, save_audio

        if upload.is_video_candidate(file_suffix):
            extracted = f"{tmp_path}.audio.wav"
            try:
                await asyncio.to_thread(upload.extract_speech_wav, tmp_path, extracted)
            except media.MediaError as exc:
                # A .webm that ffmpeg can't probe may still be a browser recording
                # librosa can read; every other failure is the user's file.
                if file_suffix != ".webm" or exc.code in ("no_audio", "too_long"):
                    raise HTTPException(status_code=400, detail=str(exc))
            else:
                stt_path = decode_path = extracted
                file_suffix = ".wav"

        audio, sr = await asyncio.to_thread(load_audio, decode_path)
        duration = len(audio) / sr

        # The STT backend (mlx_audio.stt -> miniaudio) only decodes
        # WAV/FLAC/MP3/Vorbis, so browser recordings uploaded as WebM/Opus
        # fail with "unsupported file format" (issue: web-mode dictation).
        # librosa already decoded the file above (it falls back to
        # audioread/ffmpeg for exotic containers), so re-encode that PCM to a
        # temp WAV and hand *that* to Whisper. WAV inputs pass through
        # unchanged.
        if file_suffix != ".wav":
            stt_path = f"{tmp_path}.stt.wav"
            await asyncio.to_thread(save_audio, audio, stt_path, sr)

        whisper_model = transcribe.get_whisper_model()
        model_size = model if model else whisper_model.model_size

        valid_sizes = list(WHISPER_HF_REPOS.keys())
        if model_size not in valid_sizes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model size '{model_size}'. Must be one of: {', '.join(valid_sizes)}",
            )

        already_loaded = whisper_model.is_loaded() and whisper_model.model_size == model_size
        if not already_loaded and not whisper_model._is_model_cached(model_size):
            progress_model_name = f"whisper-{model_size}"
            task_manager = get_task_manager()

            async def download_whisper_background():
                try:
                    await load_stt_model(whisper_model, model_size)
                    task_manager.complete_download(progress_model_name)
                except Exception as e:
                    task_manager.error_download(progress_model_name, str(e))

            task_manager.start_download(progress_model_name)
            create_background_task(download_whisper_background())

            raise HTTPException(
                status_code=202,
                detail={
                    "message": f"Whisper model {model_size} is being downloaded. Please wait and try again.",
                    "model_name": progress_model_name,
                    "downloading": True,
                },
            )

        await load_stt_model(whisper_model, model_size)
        if not timed:
            text = await whisper_model.transcribe(stt_path, language, model_size)
            if format == "txt":
                return transcript_response(TimedTranscript(text=text, duration=duration), "txt")
            return models.TranscriptionResponse(text=text, duration=duration)

        transcript = await whisper_model.transcribe_timed(
            stt_path,
            language,
            model_size,
            word_timestamps=timestamps == "words",
        )
        transcript.duration = round(duration, 3)
        return transcript_response(transcript, format)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
        if stt_path != tmp_path:
            Path(stt_path).unlink(missing_ok=True)
