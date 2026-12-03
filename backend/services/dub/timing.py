"""Slots and character budgets: how much time each line has, and how much text fits.

A line's slot runs from its source start to its source end, plus silence it can
borrow after it: up to 600 ms or half the gap to the next line, whichever is
smaller, always leaving 80 ms of clearance. The budget is the slot times the
voice's speaking rate in characters per second, which starts from a
per-language default and is recalibrated per speaker from real takes.
"""

from __future__ import annotations

MAX_BORROW_SECONDS = 0.6
CLEARANCE_SECONDS = 0.08
CALIBRATION_TAKES = 5

# Characters per second of natural TTS speech, spaces and punctuation included.
# Starting points only; each speaker is recalibrated from its first takes.
DEFAULT_RATES = {
    "en": 15.0, "es": 15.5, "fr": 15.0, "it": 15.0, "pt": 15.0, "de": 14.0, "nl": 14.0,
    "sv": 14.0, "da": 14.0, "no": 14.0, "fi": 13.0, "pl": 13.5, "ru": 13.5, "uk": 13.5,
    "tr": 13.5, "el": 13.5, "ms": 15.0, "id": 15.0, "sw": 14.0, "ar": 12.0, "he": 12.0,
    "hi": 13.0, "ja": 8.0, "zh": 5.5, "ko": 7.0, "th": 11.0, "vi": 13.0,
}
FALLBACK_RATE = 14.0


def default_rate(language: str) -> float:
    return DEFAULT_RATES.get(language.split("-")[0].lower(), FALLBACK_RATE)


def slot_seconds(start: float, end: float, next_start: float | None) -> float:
    """Seconds a line's dub may use, including borrowed silence after it."""
    base = max(end - start, 0.0)
    if next_start is None:
        return round(base + MAX_BORROW_SECONDS, 3)
    gap = next_start - end
    if gap <= CLEARANCE_SECONDS:
        return round(max(base - max(CLEARANCE_SECONDS - gap, 0.0), 0.1), 3)
    borrow = min(MAX_BORROW_SECONDS, gap / 2, gap - CLEARANCE_SECONDS)
    return round(base + max(borrow, 0.0), 3)


def slots(lines) -> dict[str, float]:
    """Slot per line id for lines ordered by start time (any speaker counts as 'next')."""
    ordered = sorted(lines, key=lambda line: (line.start, line.end))
    result: dict[str, float] = {}
    for index, line in enumerate(ordered):
        next_start = ordered[index + 1].start if index + 1 < len(ordered) else None
        result[line.id] = slot_seconds(line.start, line.end, next_start)
    return result


def budget_chars(slot: float, rate: float) -> int:
    return max(int(round(slot * rate)), 4)


def calibrated_rate(language: str, samples: list[tuple[int, float]]) -> float:
    """Rate from (characters, seconds of speech) of the first takes, blended with the default.

    With fewer than CALIBRATION_TAKES samples the default keeps some weight, so
    one odd take can't swing every budget.
    """
    default = default_rate(language)
    usable = [(chars, secs) for chars, secs in samples if chars > 0 and secs > 0.2]
    if not usable:
        return default
    measured = sum(c for c, _ in usable) / sum(s for _, s in usable)
    weight = min(len(usable), CALIBRATION_TAKES) / CALIBRATION_TAKES
    rate = weight * measured + (1 - weight) * default
    return round(min(max(rate, default * 0.5), default * 2.0), 2)
