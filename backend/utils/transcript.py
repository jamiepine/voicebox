"""Timed transcripts: the shape STT backends return, and SRT/VTT/TXT rendering.

Whisper decodes in 30-second windows and emits a start and end time for every
segment it writes. Both STT backends (MLX and PyTorch) normalise their engine
output into :class:`TimedTranscript` so routes, captures and MCP tools see one
shape. Word times come from Whisper's cross-attention alignment (DTW) when the
caller asks for them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, Field

SUBTITLE_FORMATS = ("srt", "vtt")
TRANSCRIPT_FORMATS = ("json", "txt", *SUBTITLE_FORMATS)
TIMESTAMP_GRANULARITIES = ("none", "segments", "words")

SUBTITLE_MEDIA_TYPES = {
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
}

# A cue whose engine end time is not after its start (Whisper can emit those) is
# shown for this long, or until the next cue starts, whichever comes first.
MIN_CUE_SECONDS = 1.0
_SAME_START_EPSILON = 0.001


class TranscriptWord(BaseModel):
    word: str
    start: float
    end: float
    probability: float | None = None


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[TranscriptWord] | None = None
    seek: int | None = None
    temperature: float | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None


class TimedTranscript(BaseModel):
    text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: str | None = None
    duration: float | None = None

    @property
    def has_words(self) -> bool:
        return any(seg.words for seg in self.segments)

    def words(self) -> list[TranscriptWord]:
        return [word for seg in self.segments for word in seg.words or []]


def whisper_language(code: str | None) -> str | None:
    """The language code Whisper accepts for ``code``.

    Whisper knows base languages only (``pt``, ``zh``), so a regional tag such
    as ``pt-BR``, ``zh_TW`` or ``es-419`` is cut to its base, lower-cased.
    """
    if not code:
        return None
    return code.strip().replace("_", "-").split("-")[0].lower() or None


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp(value: float, duration: float | None) -> float:
    value = max(value, 0.0)
    if duration is not None and duration > 0:
        value = min(value, duration)
    return round(value, 3)


def normalize_segments(raw_segments: Iterable[dict], duration: float | None = None) -> list[TranscriptSegment]:
    """Turn engine segment dicts into clean, ordered :class:`TranscriptSegment` objects.

    Times are clamped to ``[0, duration]``, an end before its start is raised to the
    start, segments with no text are dropped, and ids run from 0 in time order.
    Each dict needs ``start``, ``end`` and ``text``; ``words`` and Whisper's decode
    metrics are optional.
    """
    segments: list[TranscriptSegment] = []
    for raw in raw_segments:
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        start = _clamp(_finite(raw.get("start")), duration)
        end = max(_clamp(_finite(raw.get("end"), start), duration), start)

        words: list[TranscriptWord] | None = None
        raw_words = raw.get("words")
        if raw_words is not None:
            words = []
            for raw_word in raw_words:
                word_text = str(raw_word.get("word") or "")
                if not word_text.strip():
                    continue
                word_start = _clamp(_finite(raw_word.get("start"), start), duration)
                word_end = max(_clamp(_finite(raw_word.get("end"), word_start), duration), word_start)
                words.append(
                    TranscriptWord(
                        word=word_text,
                        start=word_start,
                        end=word_end,
                        probability=_optional_float(raw_word.get("probability")),
                    )
                )

        seek = raw.get("seek")
        segments.append(
            TranscriptSegment(
                id=0,
                start=start,
                end=end,
                text=text,
                words=words,
                seek=int(seek) if isinstance(seek, (int, float)) and math.isfinite(seek) else None,
                temperature=_optional_float(raw.get("temperature")),
                avg_logprob=_optional_float(raw.get("avg_logprob")),
                compression_ratio=_optional_float(raw.get("compression_ratio")),
                no_speech_prob=_optional_float(raw.get("no_speech_prob")),
            )
        )

    segments.sort(key=lambda seg: (seg.start, seg.end))
    for index, seg in enumerate(segments):
        seg.id = index
    return segments


def format_timestamp(seconds: float, separator: str) -> str:
    """``HH:MM:SS<sep>mmm``. Hours always appear and grow past two digits when needed."""
    millis = round(max(_finite(seconds), 0.0) * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def _cues(segments: Sequence[TranscriptSegment]) -> list[tuple[float, float, str]]:
    """Subtitle cues: non-empty, ordered, never overlapping, never zero-length.

    Segments that start at the same instant share one cue. A cue that runs into the
    next one ends where the next starts, so players never stack two lines.
    """
    ordered = sorted(
        ((max(seg.start, 0.0), max(seg.end, seg.start, 0.0), seg.text.strip()) for seg in segments if seg.text.strip()),
        key=lambda cue: (cue[0], cue[1]),
    )
    merged: list[list] = []
    for start, end, text in ordered:
        if merged and abs(start - merged[-1][0]) < _SAME_START_EPSILON:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = f"{merged[-1][2]}\n{text}"
        else:
            merged.append([start, end, text])

    cues: list[tuple[float, float, str]] = []
    for index, (start, end, text) in enumerate(merged):
        next_start = merged[index + 1][0] if index + 1 < len(merged) else None
        if end <= start:
            end = start + MIN_CUE_SECONDS
        if next_start is not None and end > next_start:
            end = next_start
        cues.append((start, end, text))
    return cues


_BLANK_LINES = re.compile(r"\n\s*\n+")


def _cue_text(text: str) -> str:
    # A blank line ends a cue in both formats, so collapse any inside the text.
    return _BLANK_LINES.sub("\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_srt(segments: Sequence[TranscriptSegment]) -> str:
    """SubRip: numbered cues from 1, comma before milliseconds, blank line between cues."""
    blocks = [
        f"{number}\n{format_timestamp(start, ',')} --> {format_timestamp(end, ',')}\n{_cue_text(text)}\n"
        for number, (start, end, text) in enumerate(_cues(segments), start=1)
    ]
    return "\n".join(blocks)


def to_vtt(segments: Sequence[TranscriptSegment]) -> str:
    """WebVTT: ``WEBVTT`` header, dot before milliseconds, cue text escaped."""
    blocks = [
        f"{format_timestamp(start, '.')} --> {format_timestamp(end, '.')}\n{_vtt_escape(_cue_text(text))}\n"
        for start, end, text in _cues(segments)
    ]
    return "\n".join(["WEBVTT\n", *blocks])


def to_txt(transcript: TimedTranscript) -> str:
    text = transcript.text.strip()
    if text:
        return f"{text}\n"
    lines = [seg.text.strip() for seg in transcript.segments if seg.text.strip()]
    return "\n".join(lines) + ("\n" if lines else "")


def render(transcript: TimedTranscript, fmt: str) -> str:
    """Render a transcript as ``srt``, ``vtt`` or ``txt``."""
    if fmt == "srt":
        return to_srt(transcript.segments)
    if fmt == "vtt":
        return to_vtt(transcript.segments)
    if fmt == "txt":
        return to_txt(transcript)
    raise ValueError(f"Unsupported transcript format '{fmt}'. Use one of: srt, vtt, txt.")


def single_segment(text: str, duration: float) -> list[TranscriptSegment]:
    """One segment spanning the clip, for transcripts that predate timestamps."""
    text = text.strip()
    if not text:
        return []
    return [TranscriptSegment(id=0, start=0.0, end=round(max(duration, 0.0), 3), text=text)]
