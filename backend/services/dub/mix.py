"""Mix the dub: fitted takes on the dub bus, the background bed under them, a limiter on top.

- Dub bus: each fitted take at its line's onset. Each speaker is matched to the
  loudness of their own source speech (LUFS over their lines), plus the Cast gain.
- Bed: "separate" uses the separated background at background_level (0-200%),
  optionally ducked under the dub; "voice_over" uses the original mix ducked
  by 15 dB wherever the dub speaks; "voice_only" has no bed.
- Master: the sum through a true-peak limiter at -1 dBTP (4x oversampled peak
  detection, 5 ms look-ahead), written as 48 kHz stereo.

Everything streams in blocks, so an hour-long source never sits in memory twice.
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from sqlalchemy.orm import Session

from ...database import DubProject
from . import projects, store
from .generate import fitted_path, usable_takes
from .jobs import JobContext, StageError, stage

logger = logging.getLogger(__name__)

RATE = 48000
BLOCK_SECONDS = 20.0
CEILING_DBTP = -1.0
LOOKAHEAD_SECONDS = 0.005
RELEASE_SECONDS = 0.08
VOICE_OVER_DUCK_DB = -15.0
BED_DUCK_DB = -6.0
DUCK_ATTACK_SECONDS = 0.05
DUCK_RELEASE_SECONDS = 0.3
MAX_MATCH_GAIN_DB = 20.0
DEFAULT_SPEECH_LUFS = -20.0
MEASURE_SECONDS = 600.0


def _lufs(audio: np.ndarray, rate: int) -> float | None:
    import pyloudnorm

    if len(audio) < int(0.5 * rate):
        return None
    try:
        value = pyloudnorm.Meter(rate).integrated_loudness(audio.astype(np.float64))
    except ValueError:
        return None
    return float(value) if np.isfinite(value) else None


def speaker_source_lufs(project: DubProject, lines, speaker_id) -> float | None:
    """Loudness of a speaker's source speech, measured on the vocals (or the mix)."""
    path = store.artifact_path(project, "vocals") or store.artifact_path(project, "hq")
    if path is None:
        return None
    parts = []
    with sf.SoundFile(str(path)) as handle:
        rate = handle.samplerate
        budget = int(MEASURE_SECONDS * rate)
        for line in lines:
            if line.speaker_id != speaker_id or budget <= 0:
                continue
            handle.seek(int(line.start * rate))
            frames = min(int((line.end - line.start) * rate), budget)
            parts.append(handle.read(frames, dtype="float32", always_2d=True))
            budget -= frames
    if not parts:
        return None
    return _lufs(np.concatenate(parts), rate)


class Ducker:
    """Streaming 0..1 envelope from a boolean activity mask (one-pole attack/release).

    Rises fast where the dub starts and falls slowly after it ends: a slow filter
    runs on the max of the mask and a fast one, so onsets duck in time. Filter
    state carries across blocks, so any block size gives the same result.
    """

    def __init__(self, rate: int, attack: float, release: float):
        self.up = 1 - np.exp(-1 / max(attack * rate, 1))
        self.down = 1 - np.exp(-1 / max(release * rate, 1))
        self.fast_state = np.zeros(1)
        self.slow_state = np.zeros(1)

    def process(self, active: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        target = active.astype(np.float64)
        fast, self.fast_state = lfilter([self.up], [1, self.up - 1], target, zi=self.fast_state)
        slow, self.slow_state = lfilter([self.down], [1, self.down - 1], np.maximum(target, fast),
                                        zi=self.slow_state)
        return np.clip(np.maximum(fast, slow), 0, 1).astype(np.float32)


def envelope(active: np.ndarray, rate: int, attack: float, release: float) -> np.ndarray:
    """0..1 smoothed from a boolean activity mask, in one go (see Ducker)."""
    return Ducker(rate, attack, release).process(active)


class TruePeakLimiter:
    """Streaming look-ahead limiter with 4x oversampled peak detection."""

    def __init__(self, rate: int, ceiling_db: float = CEILING_DBTP):
        self.rate = rate
        self.ceiling = 10 ** (ceiling_db / 20)
        self.lookahead = max(int(LOOKAHEAD_SECONDS * rate), 1)
        self.release = np.exp(-1 / (RELEASE_SECONDS * rate))
        self.gain = 1.0
        self.delay = np.zeros((self.lookahead, 2), dtype=np.float32)
        self.pending = np.ones(self.lookahead, dtype=np.float32)
        # The look-ahead delays the signal; drop that much from the start so
        # the output lines up with the input sample for sample.
        self.skip = self.lookahead

    def _true_peaks(self, block: np.ndarray) -> np.ndarray:
        from scipy.signal import resample_poly

        up = resample_poly(block, 4, 1, axis=0)
        peaks = np.abs(up).max(axis=1).reshape(-1, 4).max(axis=1)
        return np.maximum(peaks[: len(block)], np.abs(block).max(axis=1))

    def process(self, block: np.ndarray) -> np.ndarray:
        """Limit a (n, 2) block. Output is aligned with the input; flush() returns the tail."""
        n = len(block)
        if n == 0:
            return block
        needed = np.minimum(1.0, self.ceiling / np.maximum(self._true_peaks(block), 1e-9)).astype(np.float32)
        wanted = np.concatenate([self.pending, needed])
        # Each output sample takes the smallest gain over its look-ahead window.
        from scipy.ndimage import minimum_filter1d

        window_min = minimum_filter1d(wanted, size=self.lookahead + 1, origin=-(self.lookahead // 2))[:n]
        gains = np.empty(n, dtype=np.float32)
        g = self.gain
        for i in range(n):
            target = window_min[i]
            g = target if target < g else target + (g - target) * self.release
            gains[i] = g
        self.gain = g
        self.pending = wanted[n:]
        audio = np.concatenate([self.delay, block])
        out = audio[:n] * gains[:, None]
        self.delay = audio[n:]
        if self.skip:
            dropped = min(self.skip, len(out))
            out = out[dropped:]
            self.skip -= dropped
        return out

    def flush(self) -> np.ndarray:
        tail = self.delay * self.pending[: len(self.delay), None] * min(self.gain, 1.0)
        return np.clip(tail, -self.ceiling, self.ceiling)


@dataclass
class _Clip:
    onset: int
    path: Path
    frames: int
    gain: float = 1.0


def _read_mono(path: Path, start: int = 0, frames: int = -1) -> np.ndarray:
    with sf.SoundFile(str(path)) as handle:
        handle.seek(start)
        audio = handle.read(frames, dtype="float32", always_2d=True)
    return audio.mean(axis=1)


def _dub_clips(db: Session, project: DubProject, language: str) -> list[_Clip]:
    """Every usable fitted take as (onset, file, length, gain), sorted by onset. Audio stays on disk."""
    lines = projects.lines_of(db, project.id)
    translations = projects.translations_of(db, project.id, language)
    speakers = {s.id: s for s in projects.speakers_of(db, project.id)}
    usable = usable_takes(db, project, language)
    per_speaker: dict[str | None, list[_Clip]] = {}
    for line in lines:
        path = fitted_path(project, language, line.id)
        if translations.get(line.id) is None or line.id not in usable or not path.exists():
            continue
        frames = sf.info(str(path)).frames
        per_speaker.setdefault(line.speaker_id, []).append(_Clip(int(line.start * RATE), path, frames))
    clips: list[_Clip] = []
    for speaker_id, own in per_speaker.items():
        speaker = speakers.get(speaker_id)
        target = speaker.source_lufs if speaker is not None and speaker.source_lufs is not None else None
        if target is None:
            target = speaker_source_lufs(project, lines, speaker_id) or DEFAULT_SPEECH_LUFS
            if speaker is not None:
                speaker.source_lufs = target
        # Loudness from up to MEASURE_SECONDS of the speaker's takes keeps memory bounded on long dubs.
        sample, budget = [], int(MEASURE_SECONDS * RATE)
        for clip in own:
            if budget <= 0:
                break
            sample.append(_read_mono(clip.path, 0, min(clip.frames, budget)))
            budget -= clip.frames
        measured = _lufs(np.concatenate(sample), RATE) if sample else None
        gain_db = 0.0 if measured is None else float(np.clip(target - measured, -MAX_MATCH_GAIN_DB, MAX_MATCH_GAIN_DB))
        gain_db += speaker.gain_db if speaker is not None else 0.0
        for clip in own:
            clip.gain = 10 ** (gain_db / 20)
        clips.extend(own)
    db.commit()
    return sorted(clips, key=lambda clip: clip.onset)


def _bus_block(clips: list[_Clip], onsets: list[int], longest: int, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """The dub bus and its 'dub is speaking' mask for samples [a, b)."""
    bus = np.zeros(b - a, dtype=np.float32)
    active = np.zeros(b - a, dtype=bool)
    for clip in clips[bisect.bisect_left(onsets, a - longest):bisect.bisect_left(onsets, b)]:
        start, end = max(a, clip.onset), min(b, clip.onset + clip.frames)
        if end <= start:
            continue
        bus[start - a:end - a] += _read_mono(clip.path, start - clip.onset, end - start) * clip.gain
        active[start - a:end - a] = True
    return bus, active


def mix_fingerprint(db: Session, project: DubProject, language: str) -> str:
    options = projects.options_of(project)
    translations = projects.translations_of(db, project.id, language)
    usable = usable_takes(db, project, language)
    takes = sorted(
        (line_id, row.take_fingerprint, row.generation_id, row.fit_factor)
        for line_id, row in translations.items() if line_id in usable
    )
    speakers = [(s.id, s.gain_db) for s in projects.speakers_of(db, project.id)]
    lines = [(line.id, line.start) for line in projects.lines_of(db, project.id)]
    return store.fingerprint("mix", takes, speakers, lines, options.background, options.background_level,
                             options.duck_background, store.artifact_fingerprint(project, "background"),
                             store.artifact_fingerprint(project, "hq"))


def project_duration(db: Session, project: DubProject) -> float:
    duration = float((project.media_info or {}).get("duration") or 0.0)
    if duration <= 0:
        lines = projects.lines_of(db, project.id)
        duration = max((line.end for line in lines), default=0.0) + 1.0
    return duration


def render_mix(db: Session, project: DubProject, language: str, out: Path) -> Path:
    """Write the mix block by block; memory stays bounded whatever the project's length."""
    options = projects.options_of(project)
    clips = _dub_clips(db, project, language)
    onsets = [clip.onset for clip in clips]
    longest = max((clip.frames for clip in clips), default=0)
    # A take that overruns the end of the file extends the mix rather than being cut.
    total = max(int(project_duration(db, project) * RATE), max((c.onset + c.frames for c in clips), default=0))

    bed_path = None
    bed_gain = 1.0
    duck_db = None
    if options.background == "separate":
        bed_path = store.artifact_path(project, "background")
        bed_gain = options.background_level
        duck_db = BED_DUCK_DB if options.duck_background else None
        if bed_path is None:
            projects.add_warning(project, "separation_unavailable",
                                 "The separated background is missing, so this mix plays over the original audio.")
            bed_path, bed_gain, duck_db = store.artifact_path(project, "hq"), 1.0, VOICE_OVER_DUCK_DB
    elif options.background == "voice_over":
        bed_path, duck_db = store.artifact_path(project, "hq"), VOICE_OVER_DUCK_DB
    ducker = Ducker(RATE, DUCK_ATTACK_SECONDS, DUCK_RELEASE_SECONDS) if duck_db is not None else None
    duck_depth = 1 - 10 ** (duck_db / 20) if duck_db is not None else 0.0

    tmp = out.with_name(f".{out.name}.partial")
    limiter = TruePeakLimiter(RATE)
    block = int(BLOCK_SECONDS * RATE)
    bed = sf.SoundFile(str(bed_path)) if bed_path is not None else None
    try:
        with sf.SoundFile(str(tmp), "w", RATE, 2, "FLOAT", format="WAV") as writer:
            for a in range(0, total, block):
                b = min(a + block, total)
                bus, active = _bus_block(clips, onsets, longest, a, b)
                duck = 1 - ducker.process(active) * duck_depth if ducker is not None else None
                chunk = np.repeat(bus[:, None], 2, axis=1)
                if bed is not None:
                    bed_block = bed.read(b - a, dtype="float32", always_2d=True)
                    if bed_block.shape[1] == 1:
                        bed_block = np.repeat(bed_block, 2, axis=1)
                    bed_block = bed_block[:, :2]
                    if len(bed_block) < b - a:
                        bed_block = np.pad(bed_block, ((0, b - a - len(bed_block)), (0, 0)))
                    weight = bed_gain * (duck[:, None] if duck is not None else 1.0)
                    chunk = chunk + bed_block * weight
                writer.write(limiter.process(chunk.astype(np.float32)))
            writer.write(limiter.flush())
    finally:
        if bed is not None:
            bed.close()
    tmp.replace(out)
    return out


async def ensure_mix(ctx: JobContext | None, db: Session, project: DubProject, language: str) -> Path:
    import asyncio

    fp = mix_fingerprint(db, project, language)
    name = f"mix_{language}"
    existing = store.artifact_valid(project, name, fp)
    if existing is not None:
        return existing
    out = store.project_dir(project.id) / f"mix_{language}.wav"
    path = await asyncio.to_thread(render_mix, db, project, language, out)
    store.record_artifact(project, name, path, fp)
    db.commit()
    return path


@stage("mix", "Mixing")
async def run_mix(ctx: JobContext) -> None:
    project = ctx.project()
    language = ctx.language
    if not usable_takes(ctx.db, project, language):
        raise StageError("There are no dubbed lines to mix yet; generate first.", code="nothing_to_mix")
    await ensure_mix(ctx, ctx.db, project, language)
    await ctx.progress(1.0)


