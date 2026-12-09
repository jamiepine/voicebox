"""Upload helpers shared by the transcription routes: stream to disk, pull audio out of video."""

import asyncio
import tempfile
from pathlib import Path

from fastapi import UploadFile

from . import media

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1MB

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
# .webm is ambiguous: browser recordings are audio-only, so it is probed rather than assumed.
UNAMBIGUOUS_VIDEO_EXTS = VIDEO_EXTS - {".webm"}

NO_AUDIO_MESSAGE = "This video has no audio track, so there's nothing to transcribe."


async def save_upload(upload: UploadFile, suffix: str) -> str:
    """Stream ``upload`` to a temp file in chunks and return its path. The caller deletes it."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        try:
            while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
                await asyncio.to_thread(tmp.write, chunk)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
        return tmp.name


def extract_speech_wav(src: str, dst: str) -> None:
    """Decode the first audio stream of ``src`` to a 16 kHz mono WAV at ``dst``.

    Raises ``media.MediaError`` (code ``no_audio`` when the file has no audio stream).
    """
    try:
        info = media.probe(src)
    except media.MediaError as exc:
        if exc.code == "no_audio":
            raise media.MediaError(NO_AUDIO_MESSAGE, code="no_audio") from exc
        raise
    if not info.audio:
        raise media.MediaError(NO_AUDIO_MESSAGE, code="no_audio")
    media.extract_audio(src, dst, sample_rate=16000, channels=1)


def is_video_candidate(suffix: str) -> bool:
    return suffix in VIDEO_EXTS
