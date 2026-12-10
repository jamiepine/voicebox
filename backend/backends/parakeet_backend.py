"""NVIDIA Parakeet TDT 0.6B v3 speech-to-text, without NeMo.

Two runtimes run the same model:

- Apple Silicon: parakeet-mlx (Apache-2.0) on the MLX conversion
  (mlx-community/parakeet-tdt-0.6b-v3).
- Everything else: onnx-asr (MIT) on ONNX Runtime with the int8 ONNX export
  (istupakov/parakeet-tdt-0.6b-v3-onnx), on the CPU.

Both decode to timed sub-word tokens. :func:`transcript_from_tokens` turns
those into the segment and word shape Whisper produces
(:class:`~backend.utils.transcript.TimedTranscript`), so SRT/VTT export,
captures and dubbing need nothing Parakeet-specific.

Parakeet's attention cost grows with the square of the input length, so long
audio is cut into windows of about a minute at the quietest moment near each
boundary, and each window's token times are offset back onto the timeline.

The model has no language input: it detects which of its 25 European
languages is spoken. The router refuses other languages before a call gets
here (see ``stt_language_error``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ..utils.transcript import TimedTranscript, normalize_segments, whisper_language
from . import (
    PARAKEET_MLX_REPO,
    PARAKEET_MLX_REVISION,
    PARAKEET_MODEL_NAME,
    PARAKEET_MODEL_SIZE,
    PARAKEET_ONNX_REPO,
    PARAKEET_ONNX_REVISION,
)
from .base import is_model_cached, model_load_progress

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_SECONDS = 60.0
BOUNDARY_SEARCH_SECONDS = 8.0

# Segment shaping. A segment ends at a sentence end, at a pause, at a clause
# break once it is long enough to stand alone, and never runs past a subtitle's
# comfortable length.
PAUSE_SECONDS = 0.8
CLAUSE_BREAK_SECONDS = 6.0
MAX_SEGMENT_SECONDS = 12.0
_SENTENCE_END = re.compile(r"[.!?…。！？][\"'”’)\]]*$")  # noqa: RUF001
_CLAUSE_END = re.compile(r"[,;:،、][\"'”’)\]]*$")  # noqa: RUF001

ONNX_MODEL = "nemo-parakeet-tdt-0.6b-v3"
ONNX_QUANTIZATION = "int8"
ONNX_REQUIRED_FILES = [
    "config.json",
    "vocab.txt",
    "encoder-model.int8.onnx",
    "decoder_joint-model.int8.onnx",
]
MLX_REQUIRED_FILES = ["config.json", "model.safetensors"]


@dataclass
class TimedToken:
    """One decoded sub-word token. A leading space starts a new word."""

    text: str
    start: float
    end: float
    probability: float | None = None


def _probability(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None and math.isfinite(v)]
    if not known:
        return None
    return round(float(sum(known) / len(known)), 4)


def tokens_to_words(tokens: Iterable[TimedToken]) -> list[dict]:
    """Group sub-word tokens into Whisper-style words (``" word"`` with its leading space).

    A token that starts with a space opens a word; any other token (word
    pieces, punctuation) joins the word before it. A word runs from its first
    token's start to its last token's end.
    """
    words: list[dict] = []
    probs: list[list[float | None]] = []
    new_word = True
    for token in tokens:
        if not token.text:
            continue
        new_word = new_word or token.text[0].isspace()
        if not token.text.strip():
            # A bare word-boundary token: the next piece opens a word.
            continue
        if words and not new_word:
            words[-1]["word"] += token.text
            words[-1]["end"] = max(words[-1]["end"], token.end)
            probs[-1].append(token.probability)
            continue
        words.append({"word": " " + token.text.lstrip(), "start": token.start, "end": max(token.end, token.start)})
        probs.append([token.probability])
        new_word = False
    for word, values in zip(words, probs, strict=True):
        probability = _probability(values)
        if probability is not None:
            word["probability"] = probability
    return words


def words_to_segments(words: list[dict]) -> list[dict]:
    """Split words into subtitle-sized segments (sentence ends, pauses, clause breaks, a length cap)."""
    segments: list[dict] = []
    current: list[dict] = []
    for index, word in enumerate(words):
        current.append(word)
        following = words[index + 1] if index + 1 < len(words) else None
        if following is None:
            break
        text = word["word"].strip()
        length = word["end"] - current[0]["start"]
        if (
            _SENTENCE_END.search(text)
            or following["start"] - word["end"] >= PAUSE_SECONDS
            or (length >= CLAUSE_BREAK_SECONDS and _CLAUSE_END.search(text))
            or following["end"] - current[0]["start"] > MAX_SEGMENT_SECONDS
        ):
            segments.append(_segment(current))
            current = []
    if current:
        segments.append(_segment(current))
    return segments


def _segment(words: list[dict]) -> dict:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": "".join(w["word"] for w in words).strip(),
        "words": words,
    }


def transcript_from_tokens(
    tokens: list[TimedToken],
    duration: float | None,
    language: str | None = None,
    word_timestamps: bool = False,
) -> TimedTranscript:
    """The Whisper-shaped transcript for Parakeet's timed tokens.

    Segments always carry start and end times; ``words`` is filled only when
    the caller asked for word times, as with Whisper.
    """
    words = tokens_to_words(sorted(tokens, key=lambda t: t.start))
    raw_segments = words_to_segments(words)
    if not word_timestamps:
        for seg in raw_segments:
            seg.pop("words")
    text = "".join(w["word"] for w in words).strip()
    return TimedTranscript(
        text=text,
        segments=normalize_segments(raw_segments, duration),
        language=None if language in (None, "", "auto") else whisper_language(language),
        duration=round(duration, 3) if duration is not None else None,
    )


def decode_in_windows(audio: np.ndarray, decode: Callable[[np.ndarray], list[TimedToken]]) -> list[TimedToken]:
    """Run *decode* on about-a-minute windows of 16 kHz *audio*, with times on the full timeline."""
    from ..utils.audio import quiet_cut_bounds

    tokens: list[TimedToken] = []
    for lo, hi in quiet_cut_bounds(audio, SAMPLE_RATE, WINDOW_SECONDS, BOUNDARY_SEARCH_SECONDS):
        # Shorter than one 10 ms feature frame: nothing to decode.
        if hi - lo < SAMPLE_RATE // 100:
            continue
        offset = lo / SAMPLE_RATE
        for token in decode(audio[lo:hi]):
            tokens.append(TimedToken(token.text, token.start + offset, token.end + offset, token.probability))
    return tokens


def _load_audio(audio_path: str) -> np.ndarray:
    from ..utils.audio import load_audio

    audio, _sr = load_audio(str(audio_path), sample_rate=SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


class _ParakeetBackend:
    """What both runtimes share: the STT backend interface around a token decoder."""

    def __init__(self):
        self.model = None
        self.model_size = PARAKEET_MODEL_SIZE
        # A download request and a transcription can both ask for the model at once.
        self._load_lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self.model is not None

    def _decode(self, audio: np.ndarray) -> list[TimedToken]:
        raise NotImplementedError

    def _transcribe_sync(self, audio_path: str, language: str | None, word_timestamps: bool) -> TimedTranscript:
        audio = _load_audio(audio_path)
        duration = len(audio) / SAMPLE_RATE
        tokens = decode_in_windows(audio, self._decode)
        return transcript_from_tokens(tokens, duration, language, word_timestamps)


class ParakeetONNXBackend(_ParakeetBackend):
    """Parakeet on ONNX Runtime (CPU) through onnx-asr."""

    def _is_model_cached(self, model_size: str | None = None) -> bool:
        return is_model_cached(PARAKEET_ONNX_REPO, required_files=ONNX_REQUIRED_FILES)

    async def load_model(self, model_size: str | None = None) -> None:
        if self.model is not None:
            return
        await asyncio.to_thread(self._load_model_sync)

    load_model_async = load_model

    def _load_model_sync(self) -> None:
        with self._load_lock:
            if self.model is None:
                self._load_onnx()

    def _load_onnx(self) -> None:
        with model_load_progress(PARAKEET_MODEL_NAME, self._is_model_cached()):
            import onnx_asr

            logger.info("Loading Parakeet (ONNX %s) on CPU...", ONNX_QUANTIZATION)
            model = onnx_asr.load_model(
                ONNX_MODEL,
                repo_id=PARAKEET_ONNX_REPO,
                revision=PARAKEET_ONNX_REVISION,
                quantization=ONNX_QUANTIZATION,
                providers=["CPUExecutionProvider"],
            )
        self.model = model.with_timestamps()
        logger.info("Parakeet loaded")

    def unload_model(self) -> None:
        if self.model is not None:
            self.model = None
            logger.info("Parakeet unloaded")

    def _decode(self, audio: np.ndarray) -> list[TimedToken]:
        result = self.model.recognize(audio, sample_rate=SAMPLE_RATE)
        return onnx_tokens(result)

    async def transcribe(self, audio_path: str, language: str | None = None, model_size: str | None = None) -> str:
        return (await self.transcribe_timed(audio_path, language, model_size)).text

    async def transcribe_timed(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        await self.load_model()
        return await asyncio.to_thread(self._transcribe_sync, audio_path, language, word_timestamps)


def onnx_tokens(result) -> list[TimedToken]:
    """Timed tokens from an onnx-asr ``TimestampedResult``.

    ``timestamps`` are token starts. ``end_timestamps`` (onnx-asr 0.13+) are
    token ends; without them a token ends where the next one starts.
    """
    texts = result.tokens or []
    starts = result.timestamps or []
    ends = getattr(result, "end_timestamps", None) or []
    logprobs = getattr(result, "logprobs", None) or []
    tokens = []
    for index, (text, start) in enumerate(zip(texts, starts, strict=False)):
        if index < len(ends):
            end = ends[index]
        elif index + 1 < len(starts):
            end = starts[index + 1]
        else:
            end = start
        probability = math.exp(logprobs[index]) if index < len(logprobs) else None
        tokens.append(TimedToken(str(text), float(start), float(max(end, start)), probability))
    return tokens


class ParakeetMLXBackend(_ParakeetBackend):
    """Parakeet on Apple Silicon through parakeet-mlx. Every MLX call runs on the MLX thread."""

    def __init__(self):
        super().__init__()
        self._op_lock = asyncio.Lock()

    def _is_model_cached(self, model_size: str | None = None) -> bool:
        return is_model_cached(PARAKEET_MLX_REPO, required_files=MLX_REQUIRED_FILES)

    async def load_model(self, model_size: str | None = None) -> None:
        from .mlx_thread import _run_on_mlx_thread

        if self.model is not None:
            return
        await _run_on_mlx_thread(self._load_model_sync)

    load_model_async = load_model

    def _load_model_sync(self) -> None:
        if self.model is not None:
            return
        from huggingface_hub import snapshot_download

        from ..services.accelerator import apply_mlx_device

        apply_mlx_device()
        with model_load_progress(PARAKEET_MODEL_NAME, self._is_model_cached()):
            from parakeet_mlx import from_pretrained

            logger.info("Loading Parakeet (MLX)...")
            # parakeet-mlx downloads from main; fetch the pinned commit ourselves
            # and hand it the local folder.
            local = snapshot_download(
                PARAKEET_MLX_REPO,
                revision=PARAKEET_MLX_REVISION,
                allow_patterns=MLX_REQUIRED_FILES,
            )
            self.model = from_pretrained(local)
        logger.info("Parakeet loaded")

    def unload_model(self) -> None:
        from .base import empty_mlx_cache

        if self.model is not None:
            self.model = None
            empty_mlx_cache()
            logger.info("Parakeet unloaded")

    def _decode(self, audio: np.ndarray) -> list[TimedToken]:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        model = self.model
        mel = get_logmel(mx.array(audio), model.preprocessor_config)
        result = model.generate(mel)[0]
        return [TimedToken(t.text, float(t.start), float(t.end), float(t.confidence)) for t in result.tokens]

    async def transcribe(self, audio_path: str, language: str | None = None, model_size: str | None = None) -> str:
        return (await self.transcribe_timed(audio_path, language, model_size)).text

    async def transcribe_timed(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        from .mlx_thread import _run_on_mlx_thread

        def run() -> TimedTranscript:
            self._load_model_sync()
            return self._transcribe_sync(audio_path, language, word_timestamps)

        async with self._op_lock:
            return await _run_on_mlx_thread(run)
