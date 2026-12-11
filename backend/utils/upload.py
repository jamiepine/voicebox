"""Upload helpers shared by the transcription routes: stream to disk, pull audio out of video."""

import asyncio
import json
import tempfile
from pathlib import Path

import soundfile as sf
from fastapi import UploadFile
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import media

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1MB
MAX_UPLOAD_BYTES = 4 * 1024**3
MAX_AUDIO_SECONDS = 2 * 3600  # 16 kHz mono s16 = 230 MB of WAV

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
# .webm is ambiguous: browser recordings are audio-only, so it is probed rather than assumed.
UNAMBIGUOUS_VIDEO_EXTS = VIDEO_EXTS - {".webm"}

NO_AUDIO_MESSAGE = "This video has no audio track, so there's nothing to transcribe."


class UploadTooLargeError(Exception):
    pass


async def save_upload(upload: UploadFile, suffix: str, max_bytes: int | None = MAX_UPLOAD_BYTES) -> str:
    """Stream ``upload`` to a temp file in chunks and return its path. The caller deletes it.

    Raises ``UploadTooLargeError`` once more than ``max_bytes`` have been copied.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)  # noqa: SIM115
    path = tmp.name
    try:
        with tmp:
            total = 0
            while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise UploadTooLargeError(
                        f"This file is larger than the {max_bytes // (1024 * 1024)} MB upload limit."
                    )
                await asyncio.to_thread(tmp.write, chunk)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return path


class BodyLimitMiddleware:
    """Refuse oversized upload bodies (413) before the multipart parser spools them to disk.

    Checks Content-Length up front and counts streamed bytes, so chunked requests are bounded too.
    """

    def __init__(self, app: ASGIApp, paths: frozenset[str], max_bytes: int = MAX_UPLOAD_BYTES):
        self.app = app
        self.paths = paths
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") not in self.paths:
            await self.app(scope, receive, send)
            return

        message = f"This file is larger than the {self.max_bytes // (1024 * 1024)} MB upload limit."
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._refuse(send, message)
            return

        received = 0
        exceeded = False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.disconnect"}
            event = await receive()
            if event["type"] == "http.request":
                received += len(event.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return event

        async def guarded_send(event: Message) -> None:
            if not exceeded:
                await send(event)

        try:
            await self.app(scope, counting_receive, guarded_send)
        finally:
            if exceeded:
                await self._refuse(send, message)

    @staticmethod
    async def _refuse(send: Send, message: str) -> None:
        body = json.dumps({"detail": message}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})


def has_audio_stream(src: str) -> bool:
    """True when ffprobe finds an audio stream. Needs no container duration, unlike ``media.probe``."""
    result = media._run(
        [
            media.require("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(src),
        ],
        60,
        "Reading the file",
    )
    return bool(json.loads(result.stdout.decode("utf-8", errors="replace") or "{}").get("streams"))


def extract_speech_wav(src: str, dst: str) -> None:
    """Decode the first audio stream of ``src`` to a 16 kHz mono WAV at ``dst``.

    Raises ``media.MediaError``: code ``no_audio`` without an audio stream, ``too_long``
    when the audio would exceed ``MAX_AUDIO_SECONDS``.
    """
    probed = media.find_ffmpeg("ffprobe") is not None
    if probed and not has_audio_stream(src):
        raise media.MediaError(NO_AUDIO_MESSAGE, code="no_audio")
    try:
        media.extract_audio(src, dst, sample_rate=16000, channels=1, duration=MAX_AUDIO_SECONDS + 1)
    except media.MediaError as exc:
        if not probed and "matches no streams" in str(exc):
            raise media.MediaError(NO_AUDIO_MESSAGE, code="no_audio") from exc
        raise
    if sf.info(dst).frames > MAX_AUDIO_SECONDS * 16000:
        Path(dst).unlink(missing_ok=True)
        raise media.MediaError(
            f"This video's audio is longer than {MAX_AUDIO_SECONDS // 3600} hours, which is the most Voicebox transcribes at once.",
            code="too_long",
        )


def is_video_candidate(suffix: str) -> bool:
    return suffix in VIDEO_EXTS
