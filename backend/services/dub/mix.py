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

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from sqlalchemy.orm import Session

from ...database import DubProject
from . import projects, store
from .generate import fitted_path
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
        for line in lines:
            if line.speaker_id != speaker_id:
                continue
            handle.seek(int(line.start * rate))
            parts.append(handle.read(int((line.end - line.start) * rate), dtype="float32", always_2d=True))
    if not parts:
        return None
    return _lufs(np.concatenate(parts), rate)


def envelope(active: np.ndarray, rate: int, attack: float, release: float) -> np.ndarray:
    """0..1 smoothed from a boolean activity mask (one-pole attack/release)."""
    from scipy.signal import lfilter

    target = active.astype(np.float64)
    up = 1 - np.exp(-1 / max(attack * rate, 1))
    down = 1 - np.exp(-1 / max(release * rate, 1))
    # Rise fast where the dub starts, fall slowly after it ends: run the slow
    # filter, then take the max with a fast one so onsets duck in time.
    fast = lfilter([up], [1, up - 1], target)
    slow = lfilter([down], [1, down - 1], np.maximum(target, fast))
    return np.clip(np.maximum(fast, slow), 0, 1).astype(np.float32)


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


def _dub_bus(db: Session, project: DubProject, language: str, total: int) -> tuple[np.ndarray, np.ndarray]:
    """Mono dub bus and a boolean 'dub is speaking' mask, both at 48 kHz."""
    lines = projects.lines_of(db, project.id)
    translations = projects.translations_of(db, project.id, language)
    speakers = {s.id: s for s in projects.speakers_of(db, project.id)}
    bus = np.zeros(total, dtype=np.float32)
    active = np.zeros(total, dtype=bool)
    per_speaker: dict[str | None, list[tuple[int, np.ndarray]]] = {}
    for line in lines:
        row = translations.get(line.id)
        path = fitted_path(project, language, line.id)
        if row is None or row.take_status != "ready" or not path.exists():
            continue
        audio, _ = sf.read(str(path), dtype="float32")
        per_speaker.setdefault(line.speaker_id, []).append((int(line.start * RATE), audio))
    for speaker_id, clips in per_speaker.items():
        speaker = speakers.get(speaker_id)
        target = speaker.source_lufs if speaker is not None and speaker.source_lufs is not None else None
        if target is None:
            target = speaker_source_lufs(project, lines, speaker_id) or DEFAULT_SPEECH_LUFS
            if speaker is not None:
                speaker.source_lufs = target
        measured = _lufs(np.concatenate([clip for _, clip in clips]), RATE)
        gain_db = 0.0 if measured is None else float(np.clip(target - measured, -MAX_MATCH_GAIN_DB, MAX_MATCH_GAIN_DB))
        gain_db += speaker.gain_db if speaker is not None else 0.0
        gain = 10 ** (gain_db / 20)
        for onset, clip in clips:
            end = min(onset + len(clip), total)
            if end <= onset:
                continue
            bus[onset:end] += clip[: end - onset] * gain
            active[onset:end] = True
    db.commit()
    return bus, active


def mix_fingerprint(db: Session, project: DubProject, language: str) -> str:
    options = projects.options_of(project)
    translations = projects.translations_of(db, project.id, language)
    takes = sorted(
        (line_id, row.take_fingerprint, row.generation_id, row.fit_factor)
        for line_id, row in translations.items() if row.take_status == "ready"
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
    options = projects.options_of(project)
    duration = project_duration(db, project)
    total = int(duration * RATE)
    bus, active = _dub_bus(db, project, language, total)
    # A take that overruns the end of the file extends the mix rather than being cut.
    last = int(np.nonzero(active)[0][-1]) + 1 if active.any() else 0
    total = max(total, last)
    bus, active = bus[:total], active[:total]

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
    duck = None
    if duck_db is not None:
        duck = 1 - envelope(active, RATE, DUCK_ATTACK_SECONDS, DUCK_RELEASE_SECONDS) * (1 - 10 ** (duck_db / 20))

    tmp = out.with_name(f".{out.name}.partial")
    limiter = TruePeakLimiter(RATE)
    block = int(BLOCK_SECONDS * RATE)
    bed = sf.SoundFile(str(bed_path)) if bed_path is not None else None
    try:
        with sf.SoundFile(str(tmp), "w", RATE, 2, "FLOAT", format="WAV") as writer:
            for a in range(0, total, block):
                b = min(a + block, total)
                chunk = np.repeat(bus[a:b, None], 2, axis=1)
                if bed is not None:
                    bed_block = bed.read(b - a, dtype="float32", always_2d=True)
                    if bed_block.shape[1] == 1:
                        bed_block = np.repeat(bed_block, 2, axis=1)
                    bed_block = bed_block[:, :2]
                    if len(bed_block) < b - a:
                        bed_block = np.pad(bed_block, ((0, b - a - len(bed_block)), (0, 0)))
                    weight = bed_gain * (duck[a:b, None] if duck is not None else 1.0)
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
    translations = projects.translations_of(ctx.db, project.id, language)
    if not any(row.take_status == "ready" for row in translations.values()):
        raise StageError("There are no dubbed lines to mix yet; generate first.", code="nothing_to_mix")
    await ensure_mix(ctx, ctx.db, project, language)
    await ctx.progress(1.0)


