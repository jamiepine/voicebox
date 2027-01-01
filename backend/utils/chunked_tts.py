"""
Chunked TTS generation utilities.

Splits long text into sentence-boundary chunks, generates audio per-chunk
via any TTSBackend, and concatenates with crossfade.  All logic is
engine-agnostic — it wraps the standard ``TTSBackend.generate()`` interface.

Short text (≤ max_chunk_chars) uses the single-shot fast path with zero
overhead.
"""

import logging
import re
from collections.abc import Callable
from typing import List, Tuple

import numpy as np

logger = logging.getLogger("voicebox.chunked-tts")

# Default chunk size in characters.  Can be overridden per-request via
# the ``max_chunk_chars`` field on GenerationRequest.
DEFAULT_MAX_CHUNK_CHARS = 800
MAX_RUNAWAY_RETRIES = 2
MIN_RUNAWAY_RETRY_CHARS = 100
UTF8_ENCODING = "utf-8"
CHATTERBOX_ENGINE = "chatterbox"
BYTE_MEASURED_CHUNK_ENGINES = frozenset({CHATTERBOX_ENGINE})
MIN_PREFIX_LENGTH = 1

ChunkMeasure = Callable[[str], int]

# Common abbreviations that should NOT be treated as sentence endings.
# Lowercase for case-insensitive matching.
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "ave",
        "blvd",
        "inc",
        "ltd",
        "corp",
        "dept",
        "est",
        "approx",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        "u.s",
        "u.s.a",
        "u.k",
    }
)

# Paralinguistic tags used by Chatterbox Turbo.  The splitter must never
# cut inside one of these.
_PARA_TAG_RE = re.compile(r"\[[^\]]*\]")
MAX_ATOMIC_TAG_CHARS = 32
_ASCII_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")
_UNICODE_SENTENCE_END_RE = re.compile(r"[\u061f\u0964\u0965\u3002\uff01\uff1f\u06d4]")


def utf8_byte_length(text: str) -> int:
    """Return the number of UTF-8 bytes needed to encode *text*."""
    return len(text.encode(UTF8_ENCODING))


def chunk_measure_for_engine(engine: str) -> ChunkMeasure:
    """Return the chunk budget measure used by *engine*."""
    if engine in BYTE_MEASURED_CHUNK_ENGINES:
        return utf8_byte_length
    return len


def split_text_into_chunks(
    text: str,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    measure: ChunkMeasure = len,
) -> List[str]:
    """Split *text* at natural boundaries into chunks of at most *max_chars*.

    Priority: sentence-end (``.!?``, Indic, Arabic, and CJK endings not preceded
    by an abbreviation and not inside brackets) → clause boundary (``;:,—``)
    → whitespace → hard cut.

    Paralinguistic tags like ``[laugh]`` are treated as atomic and will not
    be split across chunks.  ``measure`` controls the budget unit; by default
    it is character length, but engines with byte/token-like ceilings can use
    :func:`utf8_byte_length`.
    """
    text = text.strip()
    if not text:
        return []
    if measure(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    remaining = text

    while remaining:
        remaining = remaining.lstrip()
        if not remaining:
            break
        if measure(remaining) <= max_chars:
            chunks.append(remaining)
            break

        segment = _slice_to_budget(remaining, max_chars, measure)

        # Try to split at the last real sentence ending
        split_pos = _find_last_sentence_end(segment)
        if split_pos == -1:
            split_pos = _find_last_clause_boundary(segment)
        if split_pos == -1:
            split_pos = segment.rfind(" ")
        if split_pos == -1:
            # Absolute fallback: hard cut but avoid splitting inside a tag
            split_pos = _safe_hard_cut(remaining, len(segment))

        chunk = remaining[: split_pos + 1].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos + 1 :]

    return chunks


def _slice_to_budget(text: str, max_chars: int, measure: ChunkMeasure) -> str:
    """Return the longest prefix of *text* within the configured budget."""
    if measure is len:
        return text[:max_chars]

    low = 0
    high = len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if measure(text[:mid]) <= max_chars:
            low = mid
        else:
            high = mid - 1

    if low < MIN_PREFIX_LENGTH:
        return text[:MIN_PREFIX_LENGTH]
    return text[:low]


def _find_last_sentence_end(text: str) -> int:
    """Return the index of the last sentence-ending punctuation in *text*.

    Skips periods that follow common abbreviations (``Dr.``, ``Mr.``, etc.)
    and periods inside bracket tags (``[laugh]``).  Also handles Indic,
    Arabic, and CJK sentence-ending punctuation.
    """
    best = -1
    # ASCII sentence ends
    for m in _ASCII_SENTENCE_END_RE.finditer(text):
        pos = m.start()
        char = text[pos]
        # Skip periods after abbreviations
        if char == ".":
            # Walk backwards to find the preceding word, dots included, so
            # dotted abbreviations ("p.m", "e.g", "u.s.a") can match
            # _ABBREVIATIONS instead of only their last letter.
            word_start = pos - 1
            while word_start >= 0 and (text[word_start].isalpha() or text[word_start] == "."):
                word_start -= 1
            word = text[word_start + 1 : pos].lower()
            if word in _ABBREVIATIONS:
                continue
            # A digit before a period at the very end of the slice may be a
            # decimal cut in half ("3." of "3.5"), so don't split there.
            # A digit-ending sentence inside the slice ("in 2024. Then")
            # is a real sentence end: the pattern already requires a space
            # after the period, which a decimal never has.
            if pos == len(text) - 1 and pos > 0 and text[pos - 1].isdigit():
                continue
        # Skip if we're inside a bracket tag
        if _inside_bracket_tag(text, pos):
            continue
        best = pos
    for m in _UNICODE_SENTENCE_END_RE.finditer(text):
        if _inside_bracket_tag(text, m.start()):
            continue
        if m.start() > best:
            best = m.start()
    return best


def _find_last_clause_boundary(text: str) -> int:
    """Return the index of the last clause-boundary punctuation."""
    best = -1
    for m in re.finditer(r"[;:,\u2014](?:\s|$)", text):
        pos = m.start()
        # Skip if inside a bracket tag
        if _inside_bracket_tag(text, pos):
            continue
        best = pos
    return best


def _inside_bracket_tag(text: str, pos: int) -> bool:
    """Return True if *pos* falls inside a ``[...]`` tag."""
    for m in _PARA_TAG_RE.finditer(text):
        if m.start() < pos < m.end():
            return True
    return False


def _safe_hard_cut(segment: str, max_chars: int) -> int:
    """Find a hard-cut position that doesn't split a ``[tag]``."""
    cut = max_chars - 1
    # Check if the cut falls inside a bracket tag; if so, move before it
    for m in _PARA_TAG_RE.finditer(segment):
        if m.start() <= cut < m.end():
            if m.start() > 0:
                return m.start() - 1
            if m.end() - m.start() <= MAX_ATOMIC_TAG_CHARS:
                return m.end() - 1
            return cut
    unmatched_tag_start = segment.rfind("[", 0, cut + 1)
    if unmatched_tag_start != -1 and segment.find("]", unmatched_tag_start) == -1:
        return unmatched_tag_start - 1 if unmatched_tag_start > 0 else cut
    return cut


def concatenate_audio_chunks(
    chunks: List[np.ndarray],
    sample_rate: int,
    crossfade_ms: int = 50,
) -> np.ndarray:
    """Concatenate audio arrays with a short crossfade to eliminate clicks.

    Each chunk is expected to be a 1-D float32 ndarray at *sample_rate* Hz.
    """
    if not chunks:
        return np.array([], dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]

    crossfade_samples = int(sample_rate * crossfade_ms / 1000)
    result = np.array(chunks[0], dtype=np.float32, copy=True)

    for chunk in chunks[1:]:
        if len(chunk) == 0:
            continue
        overlap = min(crossfade_samples, len(result), len(chunk))
        if overlap > 0:
            fade_out = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            result[-overlap:] = result[-overlap:] * fade_out + chunk[:overlap] * fade_in
            result = np.concatenate([result, chunk[overlap:]])
        else:
            result = np.concatenate([result, chunk])

    return result


async def generate_chunked(
    backend,
    text: str,
    voice_prompt: dict,
    language: str = "en",
    seed: int | None = None,
    instruct: str | None = None,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    crossfade_ms: int = 50,
    trim_fn=None,
    runaway_detector=None,
    chunk_measure: ChunkMeasure = len,
) -> tuple[np.ndarray, int]:
    """Generate audio with automatic chunking for long text.

    For text shorter than *max_chunk_chars* this is a thin wrapper around
    ``backend.generate()`` with zero overhead.

    For longer text the input is split at natural sentence boundaries,
    each chunk is generated independently, optionally trimmed (useful for
    Chatterbox engines that hallucinate trailing noise), and the results
    are concatenated with a crossfade (or hard cut if *crossfade_ms* is 0).

    Parameters
    ----------
    backend : TTSBackend
        Any backend implementing the ``generate()`` protocol.
    text : str
        Input text (may be arbitrarily long).
    voice_prompt, language, seed, instruct
        Forwarded to ``backend.generate()`` verbatim.
    max_chunk_chars : int
        Maximum characters per chunk (default 800).
    crossfade_ms : int
        Crossfade duration in milliseconds between chunks.  0 for a hard
        cut with no overlap (default 50).
    trim_fn : callable | None
        Optional ``(audio, sample_rate) -> audio`` post-processing
        function applied to each chunk before concatenation (e.g.
        ``trim_tts_output`` for Chatterbox engines).
    runaway_detector : callable | None
        Optional ``(audio, sample_rate) -> bool`` detector. When it flags
        unstable output, the affected text is split in half and retried.
    chunk_measure : callable
        Function used to measure text against ``max_chunk_chars``.

    Returns
    -------
    (audio, sample_rate) : Tuple[np.ndarray, int]
    """
    async def generate_one(
        chunk_text: str,
        chunk_seed: int | None,
        retry_depth: int = 0,
    ) -> tuple[np.ndarray, int]:
        chunk_audio, chunk_sr = await backend.generate(
            chunk_text,
            voice_prompt,
            language,
            chunk_seed,
            instruct,
        )

        if runaway_detector is not None and runaway_detector(chunk_audio, chunk_sr):
            chunk_size = chunk_measure(chunk_text)
            if retry_depth >= MAX_RUNAWAY_RETRIES or chunk_size <= MIN_RUNAWAY_RETRY_CHARS:
                if trim_fn is not None:
                    # Engines with a trim step (Chatterbox) already cut the
                    # silence-then-noise tail; prefer the trimmed clip over
                    # failing the whole generation when we cannot split further.
                    logger.warning(
                        "Unstable TTS output for %d chars could not be retried further; keeping trimmed output",
                        len(chunk_text),
                    )
                    return np.asarray(trim_fn(chunk_audio, chunk_sr), dtype=np.float32), chunk_sr
                raise RuntimeError(
                    "TTS output remained unstable after retrying smaller text chunks"
                )

            retry_max_chars = max(MIN_RUNAWAY_RETRY_CHARS, chunk_size // 2)
            retry_chunks = split_text_into_chunks(
                chunk_text,
                retry_max_chars,
                measure=chunk_measure,
            )
            if len(retry_chunks) <= 1:
                raise RuntimeError("Unable to split unstable TTS output for retry")

            logger.warning(
                "Detected unstable TTS output for %d chars; retrying as %d smaller chunks",
                len(chunk_text),
                len(retry_chunks),
            )
            retry_audio: list[np.ndarray] = []
            for i, retry_text in enumerate(retry_chunks):
                retry_seed = (
                    chunk_seed + ((retry_depth + 1) * 1000) + i
                    if chunk_seed is not None
                    else None
                )
                audio, sample_rate = await generate_one(
                    retry_text,
                    retry_seed,
                    retry_depth + 1,
                )
                retry_audio.append(np.asarray(audio, dtype=np.float32))

            return (
                concatenate_audio_chunks(
                    retry_audio,
                    sample_rate,
                    crossfade_ms=crossfade_ms,
                ),
                sample_rate,
            )

        if trim_fn is not None:
            chunk_audio = trim_fn(chunk_audio, chunk_sr)
        return np.asarray(chunk_audio, dtype=np.float32), chunk_sr

    chunks = split_text_into_chunks(text, max_chunk_chars, measure=chunk_measure)

    if not chunks:
        raise RuntimeError("Cannot generate TTS audio from empty text")

    if len(chunks) <= 1:
        # Short text — single-shot fast path
        return await generate_one(chunks[0], seed)

    # Long text — chunked generation
    logger.info(
        "Splitting %d chars into %d chunks (max %d chars each)",
        len(text),
        len(chunks),
        max_chunk_chars,
    )
    audio_chunks: List[np.ndarray] = []
    sample_rate: int | None = None

    for i, chunk_text in enumerate(chunks):
        logger.info(
            "Generating chunk %d/%d (%d chars)",
            i + 1,
            len(chunks),
            len(chunk_text),
        )
        # Vary the seed per chunk to avoid correlated RNG artefacts,
        # but keep it deterministic so the same (text, seed) pair
        # always produces the same output.
        chunk_seed = (seed + i) if seed is not None else None

        chunk_audio, chunk_sr = await generate_one(
            chunk_text,
            chunk_seed,
        )

        audio_chunks.append(chunk_audio)
        if sample_rate is None:
            sample_rate = chunk_sr

    audio = concatenate_audio_chunks(audio_chunks, sample_rate, crossfade_ms=crossfade_ms)
    return audio, sample_rate


async def generate_chunked_for_engine(
    backend,
    text: str,
    voice_prompt: dict,
    *,
    engine: str,
    language: str = "en",
    seed: int | None = None,
    instruct: str | None = None,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    crossfade_ms: int = 50,
    trim_fn=None,
    runaway_detector=None,
) -> Tuple[np.ndarray, int]:
    """Generate audio using the chunk measurement policy for *engine*."""
    return await generate_chunked(
        backend,
        text,
        voice_prompt,
        language=language,
        seed=seed,
        instruct=instruct,
        max_chunk_chars=max_chunk_chars,
        crossfade_ms=crossfade_ms,
        trim_fn=trim_fn,
        runaway_detector=runaway_detector,
        chunk_measure=chunk_measure_for_engine(engine),
    )
