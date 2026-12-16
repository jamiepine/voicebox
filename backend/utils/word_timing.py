"""Per-word start and end times for a script that was just spoken by a TTS engine.

Two ways to time the words:

- **recognized**: a speech recognizer transcribed the take with word times, and
  the script's words are matched to the recognized ones. The output keeps the
  script's spelling (numbers, names and punctuation as written), with the
  recognizer's times.
- **estimated**: no recognizer ran, so the speech span of the take is found by
  its energy and divided between the words by their length, with a little extra
  room after punctuation where speakers pause.

Both return the same shape, so a caller never needs to know which one ran.
"""

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

import numpy as np
from pydantic import BaseModel

from .transcript import TranscriptWord

# Bracketed paralinguistic tags such as [laugh] or [clears throat] are performed,
# not read aloud, so they get no word time.
_TAG_RE = re.compile(r"\[[^\]]*\]")
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)

# Extra weight, in characters, for the pause that follows punctuation.
_CLAUSE_PAUSE_WEIGHT = 2.0
_SENTENCE_PAUSE_WEIGHT = 5.0
_CLAUSE_PUNCTUATION = ",;:–—"  # noqa: RUF001 -- en and em dash end a clause
_SENTENCE_PUNCTUATION = ".!?…"

# Energy-based speech span: 20 ms frames, speech is anything within this many dB
# of the loudest frame.
_FRAME_SECONDS = 0.02
_SPEECH_FLOOR_DB = 40.0


class TimedWord(BaseModel):
    word: str
    start: float
    end: float


def script_words(text: str) -> list[str]:
    """The words of ``text`` as they should appear in captions.

    Bracketed tags are dropped and words keep their punctuation. Tokens with no
    letters or digits (a lone dash, an ellipsis) are dropped too, since nobody
    speaks them.
    """
    cleaned = _TAG_RE.sub(" ", text)
    return [token for token in cleaned.split() if _match_key(token)]


def _match_key(word: str) -> str:
    return _NON_WORD_RE.sub("", word).casefold()


def _pause_weight(word: str) -> float:
    tail = word.rstrip("\"')]}”’")  # noqa: RUF001 -- closing quotes follow punctuation
    if not tail:
        return 0.0
    if tail[-1] in _SENTENCE_PUNCTUATION:
        return _SENTENCE_PAUSE_WEIGHT
    if tail[-1] in _CLAUSE_PUNCTUATION:
        return _CLAUSE_PAUSE_WEIGHT
    return 0.0


def _spoken_weight(word: str) -> float:
    return float(max(len(_match_key(word)), 1))


def speech_span(audio: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Start and end of the audible speech in a take, in seconds.

    Leading and trailing silence (engines often pad a take) is left out. A take
    with no audible frame returns ``(0.0, duration)``.
    """
    duration = len(audio) / sample_rate if sample_rate else 0.0
    frame = max(int(sample_rate * _FRAME_SECONDS), 1)
    usable = len(audio) - len(audio) % frame
    if usable <= 0:
        return 0.0, duration
    frames = np.asarray(audio[:usable], dtype=np.float64).reshape(-1, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = float(rms.max())
    if peak <= 0.0:
        return 0.0, duration
    voiced = np.flatnonzero(rms >= peak * 10 ** (-_SPEECH_FLOOR_DB / 20))
    start = voiced[0] * frame / sample_rate
    end = min((voiced[-1] + 1) * frame / sample_rate, duration)
    return float(start), float(end)


def _spread(words: Sequence[str], start: float, end: float) -> list[tuple[float, float]]:
    """Divide ``[start, end]`` between ``words`` by length, leaving pauses after punctuation."""
    if not words:
        return []
    end = max(end, start)
    spoken = [_spoken_weight(w) for w in words]
    # The pause after the last word falls outside the span, so it gets no room.
    pauses = [_pause_weight(w) for w in words[:-1]] + [0.0]
    total = sum(spoken) + sum(pauses)
    scale = (end - start) / total if total else 0.0
    times = []
    cursor = start
    for spoken_weight, pause_weight in zip(spoken, pauses, strict=True):
        word_end = cursor + spoken_weight * scale
        times.append((cursor, word_end))
        cursor = word_end + pause_weight * scale
    return times


def estimate_word_times(text: str, *, start: float, end: float) -> list[TimedWord]:
    """Estimated times for the words of ``text`` spoken between ``start`` and ``end``."""
    words = script_words(text)
    return _finish(words, _spread(words, start, end), end)


def align_to_recognized(
    text: str,
    recognized: Sequence[TranscriptWord],
    *,
    start: float,
    end: float,
) -> list[TimedWord]:
    """Times for the words of ``text`` taken from a recognizer's word times.

    Words are matched by their letters and digits, ignoring case and
    punctuation. Where the recognizer heard something else for a run of script
    words (``5`` as ``five``, a name spelled differently) the run shares the
    time of what was heard there. Script words the recognizer missed share the
    gap between their neighbours. ``start`` and ``end`` bound the speech for
    words missed at either edge.
    """
    words = script_words(text)
    heard = [w for w in recognized if _match_key(w.word)]
    if not heard:
        return _finish(words, _spread(words, start, end), end)

    times: list[tuple[float, float] | None] = [None] * len(words)
    matcher = SequenceMatcher(
        None,
        [_match_key(w) for w in words],
        [_match_key(w.word) for w in heard],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                times[i1 + offset] = (heard[j1 + offset].start, heard[j1 + offset].end)
        elif tag == "replace":
            span = _spread(words[i1:i2], heard[j1].start, heard[j2 - 1].end)
            times[i1:i2] = span

    _fill_gaps(words, times, start, end)
    return _finish(words, times, end)


def _fill_gaps(words: Sequence[str], times: list[tuple[float, float] | None], start: float, end: float) -> None:
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        gap_start = times[i - 1][1] if i > 0 else start  # type: ignore[index]  # filled above
        gap_end = times[j][0] if j < len(times) else end  # type: ignore[index]  # j is a filled word
        times[i:j] = _spread(words[i:j], gap_start, max(gap_end, gap_start))
        i = j


def _finish(words: Sequence[str], times: Sequence[tuple[float, float] | None], limit: float) -> list[TimedWord]:
    """Round, clamp to ``[0, limit]`` and keep the times in order."""
    result: list[TimedWord] = []
    floor = 0.0
    for word, span in zip(words, times, strict=True):
        word_start, word_end = span or (floor, floor)
        word_start = min(max(word_start, floor), limit)
        word_end = min(max(word_end, word_start), limit)
        result.append(TimedWord(word=word, start=round(word_start, 3), end=round(word_end, 3)))
        floor = word_start
    return result


def offset_words(words: Sequence[TimedWord], seconds: float) -> list[TimedWord]:
    """``words`` shifted later by ``seconds``, for placing a take inside a longer recording."""
    return [TimedWord(word=w.word, start=round(w.start + seconds, 3), end=round(w.end + seconds, 3)) for w in words]
