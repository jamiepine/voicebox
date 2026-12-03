"""Read SRT and WebVTT into cues, tolerating the variations real files have."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})"
_ARROW = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")
_TAG = re.compile(r"</?(?:[ibu]|font|c|lang|ruby|rt)(?:[.\s][^>]*)?>", re.IGNORECASE)
_VOICE = re.compile(r"<v(?:\.[^\s>]*)?\s+([^>]+)>", re.IGNORECASE)
_TIMESTAMP_TAG = re.compile(r"<\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3}>")
_ASS_OVERRIDE = re.compile(r"\{\\[^}]*\}")


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str
    speaker: str | None = None


def _seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def _clean(text: str) -> tuple[str, str | None]:
    speaker = None
    voice = _VOICE.search(text)
    if voice:
        speaker = voice.group(1).strip()
    text = _VOICE.sub("", text).replace("</v>", "")
    text = _TIMESTAMP_TAG.sub("", text)
    text = _TAG.sub("", text)
    text = _ASS_OVERRIDE.sub("", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return " ".join(lines), speaker


def parse(text: str) -> list[Cue]:
    """Parse SRT or VTT. Cue numbers are optional; blocks without a timing line are skipped."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text)
    cues: list[Cue] = []
    for block in blocks:
        rows = [row for row in block.split("\n") if row.strip()]
        if not rows:
            continue
        head = rows[0].strip()
        if head.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        timing_at = next((i for i, row in enumerate(rows[:3]) if _ARROW.match(row)), None)
        if timing_at is None:
            continue
        match = _ARROW.match(rows[timing_at])
        g = match.groups()
        start = _seconds(g[0], g[1], g[2], g[3])
        end = _seconds(g[4], g[5], g[6], g[7])
        body, speaker = _clean("\n".join(rows[timing_at + 1:]))
        if not body:
            continue
        cues.append(Cue(index=len(cues) + 1, start=round(start, 3), end=round(max(end, start), 3), text=body,
                        speaker=speaker))
    cues.sort(key=lambda c: (c.start, c.end))
    for i, cue in enumerate(cues, start=1):
        cue.index = i
    return cues


def looks_like_subtitles(text: str) -> bool:
    return any(_ARROW.match(row) for row in text.replace("\r", "").split("\n")[:50])
