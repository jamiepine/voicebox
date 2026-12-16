"""Word times for generated speech, from the local speech recognizer when it is on disk."""

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np

from ..utils.word_timing import TimedWord, align_to_recognized, estimate_word_times, speech_span
from . import transcribe

logger = logging.getLogger(__name__)

AlignmentMode = Literal["auto", "recognized", "estimated"]
AlignmentMethod = Literal["recognized", "estimated"]


class AlignmentUnavailableError(RuntimeError):
    """Recognized alignment was required but no speech recognition model is downloaded."""


# Models ``auto`` and ``recognized`` fall back to, best first, when the caller names
# none and the resident Whisper size is not on disk.
_FALLBACK_STT_MODELS = ("turbo", "large", "medium", "small", "base", "parakeet-v3")


def resolve_stt_model(stt_model: str | None) -> str:
    """The STT model id to align with.

    The requested one when given. Otherwise the resident (or default) Whisper
    size when it is on disk, else the best downloaded model, so the choice
    depends on what is installed and not on which model an earlier request
    happened to load. With nothing downloaded it is the default size, which
    the caller then reports as unavailable.
    """
    if stt_model:
        return stt_model
    current = transcribe.get_whisper_model().model_size
    if stt_model_available(current):
        return current
    return next((size for size in _FALLBACK_STT_MODELS if stt_model_available(size)), current)


def stt_model_available(model_size: str) -> bool:
    """True when ``model_size`` is loaded or on disk, so aligning never starts a download."""
    from ..backends import stt_model_loaded

    whisper = transcribe.get_whisper_model()
    return stt_model_loaded(whisper, model_size) or whisper._is_model_cached(model_size)


async def time_words(
    audio: np.ndarray,
    sample_rate: int,
    text: str,
    *,
    language: str | None,
    mode: AlignmentMode = "auto",
    stt_model: str | None = None,
) -> tuple[list[TimedWord], AlignmentMethod, str | None]:
    """Start and end times for every word of ``text`` in ``audio``.

    ``auto`` recognizes the take when the speech recognition model is on disk
    and estimates otherwise; ``recognized`` refuses to estimate; ``estimated``
    never loads a recognizer. A failed recognition in ``auto`` falls back to
    the estimate rather than failing the take.

    Returns:
        Tuple of (words, the method used, the STT model id when one ran).

    Raises:
        AlignmentUnavailableError: ``mode`` is ``recognized`` and the model is not downloaded.
    """
    start, end = speech_span(audio, sample_rate)
    if mode == "estimated":
        return estimate_word_times(text, start=start, end=end), "estimated", None

    model_size = resolve_stt_model(stt_model)
    if not stt_model_available(model_size):
        if mode == "recognized":
            raise AlignmentUnavailableError(
                f"Speech recognition model {model_size} is not downloaded. Download it in Models, "
                "or use alignment 'auto' or 'estimated'."
            )
        return estimate_word_times(text, start=start, end=end), "estimated", None

    try:
        recognized = await _recognize_words(audio, sample_rate, language=language, model_size=model_size)
    except Exception:
        if mode == "recognized":
            raise
        logger.exception("Word alignment with %s failed; estimating word times instead", model_size)
        return estimate_word_times(text, start=start, end=end), "estimated", None
    return align_to_recognized(text, recognized, start=start, end=end), "recognized", model_size


async def _recognize_words(audio: np.ndarray, sample_rate: int, *, language: str | None, model_size: str):
    from ..backends import load_stt_model
    from ..utils.audio import save_audio

    whisper = transcribe.get_whisper_model()
    await load_stt_model(whisper, model_size)
    with tempfile.TemporaryDirectory(prefix="voicebox-align-") as tmp:
        path = str(Path(tmp) / "take.wav")
        await asyncio.to_thread(save_audio, audio, path, sample_rate)
        transcript = await whisper.transcribe_timed(path, language, model_size, word_timestamps=True)
    return transcript.words()
