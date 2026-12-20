"""Fit each take into its line's slot without cutting words or slowing speech.

After synthesis the take's leading and trailing silence is trimmed, pauses
inside it longer than MAX_PAUSE_SECONDS are shortened to that, and its length d
is compared with the slot: r = d / slot.

  r <= 1.0        placed at the source onset as-is          Fits
  1.0 < r <= 1.15 compressed to fit (pitch kept)            Fits
  1.15 < r <= 1.35 compressed to fit                        Tight
  r > 1.35        compressed by 1.35, the tail overruns     Overflow

Consecutive lines of one speaker's turn share one compression factor, the
largest any of them needs, so the pace doesn't jump between adjacent lines.
Nothing is ever slowed down. Compression uses Signalsmith Stretch (MIT, via
python-stretch); ffmpeg's atempo is the fallback.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

OUTPUT_RATE = 48000
FITS_MAX = 1.15
TIGHT_MAX = 1.35
TURN_GAP_SECONDS = 0.6
SILENCE_DB = -45.0
EDGE_PAD_SECONDS = 0.03
# TTS engines often leave long gaps at sentence breaks; a dub keeps the source's pace instead.
MAX_PAUSE_SECONDS = 0.3
PAUSE_DB = -40.0


def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = SILENCE_DB) -> np.ndarray:
    """Drop leading and trailing audio quieter than ``threshold_db`` below the peak."""
    if not len(audio):
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0:
        return audio[:0]
    frame = max(int(0.01 * sr), 1)
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt((audio[: n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(axis=1))
    loud = np.nonzero(20 * np.log10(rms / peak + 1e-12) > threshold_db)[0]
    if not len(loud):
        return audio[:0]
    pad = int(EDGE_PAD_SECONDS * sr)
    start = max(loud[0] * frame - pad, 0)
    end = min((loud[-1] + 1) * frame + pad, len(audio))
    return audio[start:end]


def shorten_pauses(audio: np.ndarray, sr: int, max_pause: float = MAX_PAUSE_SECONDS,
                   threshold_db: float = PAUSE_DB) -> np.ndarray:
    """Cut each inner pause longer than ``max_pause`` down to ``max_pause``, crossfading the joins."""
    frame = max(int(0.01 * sr), 1)
    n = len(audio) // frame
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if n < 3 or peak <= 0:
        return audio
    rms = np.sqrt((audio[: n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(axis=1))
    quiet = 20 * np.log10(rms / peak + 1e-12) <= threshold_db
    keep_frames = max(int(max_pause * sr / frame), 2)
    fade = min(frame, int(0.005 * sr)) or 1
    pieces: list[np.ndarray] = []
    cursor = 0
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if i > 0 and j < n and j - i > keep_frames:
            half = keep_frames // 2
            cut_from = (i + half) * frame
            cut_to = (j - (keep_frames - half)) * frame
            head = audio[cursor:cut_from].copy()
            tail_start = cut_to
            ramp = np.linspace(1.0, 0.0, fade, dtype=audio.dtype)
            head[-fade:] = head[-fade:] * ramp + audio[tail_start - fade:tail_start] * ramp[::-1]
            pieces.append(head)
            cursor = tail_start
        i = j
    if not pieces:
        return audio
    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def tidy(audio: np.ndarray, sr: int) -> np.ndarray:
    """The take as it's measured and placed: edges trimmed, long inner pauses shortened."""
    return shorten_pauses(trim_silence(audio, sr), sr)


def classify(ratio: float) -> str:
    if ratio <= FITS_MAX:
        return "fits"
    if ratio <= TIGHT_MAX:
        return "tight"
    return "overflow"


def needed_factor(ratio: float) -> float:
    return min(max(ratio, 1.0), TIGHT_MAX)


@dataclass
class FitItem:
    line_id: str
    speaker_id: str | None
    start: float
    end: float
    duration: float
    slot: float

    @property
    def ratio(self) -> float:
        return self.duration / self.slot if self.slot > 0 else float("inf")


def phrase_factors(items: list[FitItem], phrase_pace: bool = True) -> dict[str, float]:
    """Compression factor per line; a speaker's turn shares its largest factor."""
    ordered = sorted(items, key=lambda item: item.start)
    factors = {item.line_id: needed_factor(item.ratio) for item in ordered}
    if not phrase_pace:
        return factors
    turn: list[FitItem] = []

    def close() -> None:
        if len(turn) > 1:
            shared = max(factors[item.line_id] for item in turn)
            for item in turn:
                factors[item.line_id] = shared

    for item in ordered:
        if turn and (item.speaker_id != turn[-1].speaker_id or item.start - turn[-1].end > TURN_GAP_SECONDS):
            close()
            turn = []
        turn.append(item)
    close()
    return factors


def stretch(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Shorten ``audio`` by ``factor`` (1.2 means 20% faster), keeping pitch."""
    if factor <= 1.0005 or not len(audio):
        return audio
    try:
        import python_stretch as ps

        stretcher = ps.Signalsmith.Stretch()
        stretcher.preset(1, sr)
        # timeFactor is playback speed: output length = input length / timeFactor.
        stretcher.timeFactor = factor
        out = stretcher.process(audio.astype(np.float32)[np.newaxis, :])
        return np.asarray(out, dtype=np.float32).reshape(-1)
    except ImportError:
        return _atempo(audio, sr, factor)


def _atempo(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    from ...utils.ffmpeg import tool_env
    from ...utils.media import require

    cmd = [require(), "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
           "-filter:a", f"atempo={factor:.4f}", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"]
    result = subprocess.run(cmd, input=audio.astype(np.float32).tobytes(), capture_output=True, check=True, env=tool_env())
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def resample(audio: np.ndarray, sr: int, target: int = OUTPUT_RATE) -> np.ndarray:
    if sr == target or not len(audio):
        return audio.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, target)
    return resample_poly(audio, target // g, sr // g).astype(np.float32)


def fitted_take(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Tidied, compressed and resampled to 48 kHz mono."""
    return resample(stretch(tidy(audio, sr), sr, factor), sr)
