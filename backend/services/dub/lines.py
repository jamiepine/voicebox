"""Turn timed Whisper segments into dub lines.

Rules (from the dubbing spec, section 3.2):
- With speaker turns, words go to the turn they overlap most; a segment whose
  words belong to two speakers is split at the change. A lone word inside
  another speaker's sentence is treated as noise and follows its neighbours.
- Lines longer than 12 s are split at sentence punctuation (or the widest pause).
- Same-speaker fragments shorter than 1.0 s merge with a neighbour when the gap
  between them is under 300 ms, and a line that stops mid-sentence joins the
  next one when the pause is under 500 ms, so the translator sees whole sentences.
- Line edges are tightened to where the voice actually starts and stops, since
  Whisper's segment ends often run into the following silence.
- Likely Whisper hallucinations are flagged "low_confidence" for one-click removal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_LINE_SECONDS = 12.0
MIN_FRAGMENT_SECONDS = 1.0
MERGE_GAP_SECONDS = 0.3
SENTENCE_JOIN_GAP_SECONDS = 0.5
MIN_LINE_SECONDS = 0.2

SENTENCE_END = re.compile(r"[.!?。！？…]['\")\]]*$")  # noqa: RUF001 - CJK sentence ends
# Phrases Whisper writes over music or silence (lower-case, punctuation stripped).
HALLUCINATIONS = {
    "thanks for watching", "thank you for watching", "thanks for watching and see you next time",
    "please subscribe", "subscribe to my channel", "like and subscribe", "you", "bye",
    "subtitles by the amaraorg community", "transcription by castingwords",
}


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None
    # Spread over the segment by character count, not aligned by Whisper.
    approx: bool = False


def approximate_words(text: str, start: float, end: float) -> list[Word]:
    """Words with times spread over [start, end] by character count.

    Used when a segment has no word times, so long lines can still be split at
    sentence ends. Approximate times never leave this module as word timings.
    """
    tokens = text.split()
    total = sum(len(t) + 1 for t in tokens)
    if not tokens or total == 0 or end <= start:
        return []
    words, cursor = [], start
    span = end - start
    for token in tokens:
        length = span * (len(token) + 1) / total
        words.append(Word(f" {token}", cursor, cursor + length * 0.9, approx=True))
        cursor += length
    return words


@dataclass
class Line:
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    text: str = ""
    speaker: str | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def render_text(self) -> str:
        if self.words:
            return re.sub(r"\s+", " ", "".join(w.text for w in self.words)).strip()
        return self.text.strip()


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers(words: list[Word], turns: list[tuple[float, float, str]] | None) -> None:
    """Give each word the speaker whose turn it overlaps most (nearest turn when none)."""
    if not turns:
        return
    for word in words:
        best, best_overlap = None, 0.0
        for t0, t1, label in turns:
            amount = _overlap(word.start, max(word.end, word.start + 0.01), t0, t1)
            if amount > best_overlap:
                best, best_overlap = label, amount
        if best is None:
            mid = (word.start + word.end) / 2
            best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
        word.speaker = best
    for i in range(1, len(words) - 1):
        prev, cur, nxt = words[i - 1], words[i], words[i + 1]
        if prev.speaker == nxt.speaker != cur.speaker and not SENTENCE_END.search(cur.text.strip()):
            cur.speaker = prev.speaker


def _split_by_speaker(line: Line) -> list[Line]:
    if not line.words or len({w.speaker for w in line.words}) <= 1:
        if line.words:
            line.speaker = line.words[0].speaker or line.speaker
        return [line]
    parts: list[Line] = []
    current: list[Word] = []
    for word in line.words:
        if current and word.speaker != current[-1].speaker:
            parts.append(Line(current[0].start, current[-1].end, current, speaker=current[0].speaker))
            current = []
        current.append(word)
    parts.append(Line(current[0].start, current[-1].end, current, speaker=current[0].speaker))
    return parts


def _split_long(line: Line) -> list[Line]:
    if line.duration <= MAX_LINE_SECONDS or len(line.words) < 2:
        return [line]
    middle = (line.start + line.end) / 2
    candidates = [i for i, w in enumerate(line.words[:-1]) if SENTENCE_END.search(w.text.strip())]
    if candidates:
        cut = min(candidates, key=lambda i: abs(line.words[i].end - middle))
    else:
        gaps = [(line.words[i + 1].start - line.words[i].end, i) for i in range(len(line.words) - 1)]
        cut = max(gaps)[1]
    left, right = line.words[: cut + 1], line.words[cut + 1:]
    # The outer edges stay the segment's own; approximate words only choose where to cut.
    approx = any(w.approx for w in line.words)
    left_end = right[0].start if approx else left[-1].end
    return [
        *_split_long(Line(line.start, left_end, left, speaker=line.speaker, flags=list(line.flags))),
        *_split_long(Line(right[0].start, line.end, right, speaker=line.speaker, flags=list(line.flags))),
    ]


def _merge_fragments(lines: list[Line]) -> list[Line]:
    merged: list[Line] = []
    for line in lines:
        if merged:
            prev = merged[-1]
            gap = line.start - prev.end
            short = prev.duration < MIN_FRAGMENT_SECONDS or line.duration < MIN_FRAGMENT_SECONDS
            unfinished = not SENTENCE_END.search(prev.render_text())
            if (
                prev.speaker == line.speaker
                and line.end - prev.start <= MAX_LINE_SECONDS
                and ((short and gap < MERGE_GAP_SECONDS) or (unfinished and gap < SENTENCE_JOIN_GAP_SECONDS))
            ):
                prev.text = f"{prev.render_text()} {line.render_text()}".strip()
                if prev.words and line.words:
                    prev.words.extend(line.words)
                else:
                    # A side without words (a zero-length segment) would vanish from a word render.
                    prev.words = []
                prev.end = max(prev.end, line.end)
                prev.flags = sorted(set(prev.flags) | set(line.flags))
                continue
        merged.append(line)
    return merged


def tighten_bounds(lines: list[Line], audio, sr: int, pad: float = 0.08) -> None:
    """Move each line's edges in to the first and last voiced 20 ms frame.

    ``audio`` is mono speech (the vocals stem when there is one). A frame is
    voiced when it is within 30 dB of the line's loudest frame. Lines never grow.
    """
    import numpy as np

    frame = max(int(0.02 * sr), 1)
    for line in lines:
        lo, hi = int(line.start * sr), min(int(line.end * sr), len(audio))
        n = (hi - lo) // frame
        if n < 3:
            continue
        frames = audio[lo:lo + n * frame].reshape(n, frame)
        rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-9
        db = 20 * np.log10(rms)
        voiced = np.nonzero(db > db.max() - 30)[0]
        if not len(voiced) or db.max() < -60:
            continue
        start = line.start + max(voiced[0] * frame / sr - pad, 0.0)
        end = line.start + min((voiced[-1] + 1) * frame / sr + pad, line.end - line.start)
        if end - start >= MIN_LINE_SECONDS:
            line.start, line.end = start, end


def _normalise(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _flags(seg: dict, text: str, previous: list[str]) -> list[str]:
    flags: list[str] = []
    no_speech = seg.get("no_speech_prob")
    logprob = seg.get("avg_logprob")
    ratio = seg.get("compression_ratio")
    norm = _normalise(text)
    if (
        (no_speech is not None and no_speech > 0.6 and (logprob is None or logprob < -1.0))
        or (ratio is not None and ratio > 2.4)
        or norm in HALLUCINATIONS
        or (norm and previous[-2:] == [norm, norm])
    ):
        flags.append("low_confidence")
    return flags


def shape(segments: list[dict], turns: list[tuple[float, float, str]] | None = None,
          default_speaker: str | None = None, audio=None, sr: int = 16000) -> list[Line]:
    """Build dub lines from transcript segments (dicts with start, end, text, words?)."""
    raw: list[Line] = []
    seen: list[str] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        words = [
            Word(str(w.get("word") or ""), float(w["start"]), float(w["end"]))
            for w in seg.get("words") or []
            if str(w.get("word") or "").strip()
        ]
        if words:
            start, end = words[0].start, words[-1].end
        else:
            # Segment times are Whisper's own; approximate words never move them.
            words = approximate_words(text, float(seg["start"]), float(seg["end"]))
            start, end = float(seg["start"]), float(seg["end"])
        line = Line(start, max(end, start), words, text=text, flags=_flags(seg, text, seen))
        seen.append(_normalise(text))
        raw.append(line)

    all_words = [w for line in raw for w in line.words]
    assign_speakers(all_words, turns)

    lines: list[Line] = []
    for line in raw:
        line.speaker = default_speaker
        for part in _split_by_speaker(line):
            part.speaker = part.speaker or default_speaker
            part.flags = list(line.flags)
            lines.extend(_split_long(part))
    lines = _merge_fragments(lines)
    if audio is not None:
        tighten_bounds(lines, audio, sr)
    for line in lines:
        line.text = line.render_text()
        if line.end - line.start < MIN_LINE_SECONDS:
            line.end = line.start + MIN_LINE_SECONDS
        line.start, line.end = round(line.start, 3), round(line.end, 3)
    return [line for line in lines if line.text]


def to_rows(lines: list[Line], speaker_ids: dict[str | None, str] | None = None) -> list[dict]:
    rows = []
    for line in lines:
        rows.append({
            "start": line.start,
            "end": line.end,
            "text": line.text,
            "words": [
                {"word": w.text, "start": round(w.start, 3), "end": round(w.end, 3)} for w in line.words
            ] if line.words and not any(w.approx for w in line.words) else None,
            "flags": line.flags,
            "speaker_id": (speaker_ids or {}).get(line.speaker),
        })
    return rows
