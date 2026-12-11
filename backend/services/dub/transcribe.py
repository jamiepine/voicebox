"""Transcribe the source in windows with timestamps, then build the dub lines.

Whisper runs on the separated vocals when they exist (fewer music
hallucinations) and on the mix otherwise. Audio is cut into windows of about
ten minutes at the quietest moment near each boundary; each window's result is
saved, so a resumed job only transcribes the windows it hadn't finished.

Dubbing asks Whisper for segment times only. Word alignment through
transformers' return_token_timestamps also returns every encoder attention
map, which roughly doubles peak memory (about 10 GB for Whisper turbo on CPU),
and lines only need word times to split long sentences, which segment times
plus punctuation handle.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from ...utils import media
from . import lines as line_shaping, projects, store, subtitles
from .jobs import JobContext, StageError, stage
from .schemas import MAX_SUBTITLE_BYTES

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 600.0
BOUNDARY_SEARCH_SECONDS = 15.0
ANALYSIS_RATE = 16000
# Most accurate first; dubbing defaults to the best Whisper already downloaded.
WHISPER_PREFERENCE = ("turbo", "large", "medium", "small", "base")


def window_bounds(audio: np.ndarray, sr: int, window: float = WINDOW_SECONDS,
                  search: float = BOUNDARY_SEARCH_SECONDS) -> list[tuple[int, int]]:
    """Sample ranges of about ``window`` seconds, cut at the quietest 100 ms nearby."""
    total = len(audio)
    step = int(window * sr)
    if total <= step + int(search * sr):
        return [(0, total)]
    frame = int(0.1 * sr)
    bounds: list[tuple[int, int]] = []
    start = 0
    while total - start > step + int(search * sr):
        target = start + step
        lo, hi = max(start + frame, target - int(search * sr)), min(total - frame, target + int(search * sr))
        region = audio[lo:hi]
        n = len(region) // frame
        if n > 0:
            energy = (region[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame + frame // 2
        else:
            cut = target
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


def pick_whisper_size(stt_backend, requested: str | None) -> str | None:
    if requested:
        return requested if stt_backend._is_model_cached(requested) else None
    for size in WHISPER_PREFERENCE:
        if stt_backend._is_model_cached(size):
            return size
    return None


async def _input_audio(ctx: JobContext, project) -> tuple[Path, str]:
    """16 kHz mono path to transcribe and the fingerprint it was made from."""
    vocals = store.artifact_path(project, "vocals")
    if vocals is not None:
        vocals_fp = store.artifact_fingerprint(project, "vocals")
        fp = store.fingerprint("vocals16", vocals_fp)
        existing = store.artifact_valid(project, "vocals16", fp)
        if existing is not None:
            return existing, fp
        try:
            out = await asyncio.to_thread(
                media.extract_audio, vocals, store.project_dir(project.id) / "vocals16.wav",
                sample_rate=ANALYSIS_RATE, channels=1,
            )
        except media.MediaError as exc:
            raise StageError(str(exc), code=exc.code) from exc
        store.record_artifact(project, "vocals16", out, fp)
        ctx.db.commit()
        return out, fp
    analysis = store.artifact_path(project, "analysis")
    if analysis is None:
        raise StageError("The extracted audio is missing; run Prepare again.", code="artifact_missing")
    return analysis, store.artifact_fingerprint(project, "analysis") or ""


@stage("transcribe", "Transcribing")
async def run_transcribe(ctx: JobContext) -> None:
    from ...backends import (
        WHISPER_HF_REPOS,
        get_stt_backend,
        load_stt_model,
        unload_all_loaded_models,
        unload_when_idle,
    )

    project = ctx.project()
    options = projects.options_of(project)
    audio_path, input_fp = await _input_audio(ctx, project)

    # Building the backend can wait on the accelerator self-test, and the cache scan touches disk.
    stt = await asyncio.to_thread(get_stt_backend)
    size = await asyncio.to_thread(pick_whisper_size, stt, options.whisper_model)
    if size is None:
        wanted = options.whisper_model or "turbo"
        raise StageError(
            f"Speech recognition (Whisper {wanted}) isn't downloaded. Install it in Models, then resume.",
            code="model_missing",
            action={"kind": "install_model", "model": f"whisper-{wanted}"},
        )
    if size not in WHISPER_HF_REPOS:
        raise StageError(f"Unknown Whisper size '{size}'.", code="bad_option")

    language = project.source_language
    transcript_fp = store.fingerprint(input_fp, size, language)
    if store.artifact_valid(project, "transcript", transcript_fp):
        await ctx.progress(1.0)
        return

    audio, sr = await asyncio.to_thread(sf.read, str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    bounds = window_bounds(audio, sr)
    folder = store.project_dir(project.id) / "transcript"
    folder.mkdir(exist_ok=True)

    await ctx.progress(0.01, "Loading speech recognition")
    # One model at a time: a voice model left loaded from an earlier dub would sit beside Whisper.
    await asyncio.to_thread(unload_all_loaded_models)
    try:
        await load_stt_model(stt, size)

        segments: list[dict] = []
        detected: str | None = None
        for index, (lo, hi) in enumerate(bounds):
            ctx.check_cancel()
            offset = lo / sr
            window_fp = store.fingerprint(transcript_fp, lo, hi)
            name = f"transcript_w{index}"
            cached = store.artifact_valid(project, name, window_fp)
            if cached is not None:
                data = store.read_json(cached)
            else:
                await ctx.progress(index / len(bounds), f"Transcribing {_clock(offset)}–{_clock(hi / sr)}")  # noqa: RUF001
                wav = folder / f"w{index}.wav"
                await asyncio.to_thread(sf.write, str(wav), audio[lo:hi], sr)
                try:
                    result = await stt.transcribe_timed(str(wav), language or detected, size, word_timestamps=False)
                finally:
                    wav.unlink(missing_ok=True)
                data = {
                    "language": result.language,
                    "segments": [_offset(seg.model_dump(), offset) for seg in result.segments],
                }
                out = store.write_json(folder / f"w{index}.json", data)
                store.record_artifact(project, name, out, window_fp)
                ctx.db.commit()
            detected = detected or data.get("language")
            segments.extend(data["segments"])

        transcript = {"language": language or detected, "model": f"whisper-{size}", "segments": segments}
        out = store.write_json(store.project_dir(project.id) / "transcript.json", transcript)
        store.record_artifact(project, "transcript", out, transcript_fp)
        if not project.source_language and detected:
            project.detected_language = detected
        ctx.db.commit()
    finally:
        # Only Whisper: waits for other transcriptions using it, leaves other models alone.
        await asyncio.to_thread(unload_when_idle, stt)
    await ctx.progress(1.0)


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def _offset(seg: dict, offset: float) -> dict:
    seg = dict(seg)
    seg["start"] = round(seg["start"] + offset, 3)
    seg["end"] = round(seg["end"] + offset, 3)
    if seg.get("words"):
        seg["words"] = [
            {**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)} for w in seg["words"]
        ]
    return seg


def speaker_turns(project) -> list[tuple[float, float, str]] | None:
    """Diarization slot. Speaker detection arrives in a later release; until then
    every line belongs to Speaker 1 and the editor says so."""
    return None


@stage("lines", "Building lines")
async def run_lines(ctx: JobContext) -> None:
    project = ctx.project()
    if store.artifact_path(project, "lines_imported") is not None:
        # The lines came from an imported subtitle file after this job started; keep them.
        await ctx.progress(1.0)
        return
    transcript_path = store.artifact_path(project, "transcript")
    if transcript_path is None:
        raise StageError("The transcript is missing; resume to transcribe again.", code="artifact_missing")
    transcript_fp = store.artifact_fingerprint(project, "transcript")
    lines_fp = store.fingerprint("lines", transcript_fp)
    if store.artifact_fingerprint(project, "lines") == lines_fp:
        await ctx.progress(1.0)
        return

    data = store.read_json(transcript_path)
    speakers = projects.speakers_of(ctx.db, project.id)
    turns = speaker_turns(project)
    if turns is None:
        projects.add_warning(
            project,
            "single_speaker",
            "Every line is assigned to Speaker 1. Detecting several speakers comes in a later update.",
        )
    default = speakers[0].label if speakers else None
    speech_path, _ = await _input_audio(ctx, project)
    speech, sr = await asyncio.to_thread(sf.read, str(speech_path), dtype="float32")
    if speech.ndim > 1:
        speech = speech.mean(axis=1)
    shaped = line_shaping.shape(data.get("segments") or [], turns, default_speaker=default, audio=speech, sr=sr)
    rows = line_shaping.to_rows(shaped, {s.label: s.id for s in speakers})
    projects.replace_lines(ctx.db, project, rows)
    if not rows:
        projects.add_warning(project, "no_speech", "No speech was found in this file.")
    store.record_artifact(project, "lines", transcript_path, lines_fp)
    ctx.db.commit()
    await ctx.progress(1.0)


def lines_from_cues(db, project, cues: list[subtitles.Cue], role: str, language: str | None) -> int:
    """Replace the project's lines with subtitle cues.

    A source-language file gives source text. A target-language file gives the
    target translation directly (origin "srt"), so transcription and
    translation are both skipped.
    """
    speakers = projects.speakers_of(db, project.id)
    by_name = {s.name.lower(): s.id for s in speakers}
    rows = [
        {
            "start": cue.start,
            "end": cue.end if cue.end > cue.start else cue.start + 1.0,
            "text": cue.text if role == "source" else "",
            "speaker_id": by_name.get((cue.speaker or "").lower()),
        }
        for cue in cues
    ]
    # Pair each cue with its row and order both the way replace_lines does (normalized times, stable).
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["start"], rows[i]["end"]))
    rows = [rows[i] for i in order]
    ordered_cues = [cues[i] for i in order]
    created = projects.replace_lines(db, project, rows)
    if role == "target" and language:
        for line, cue in zip(created, ordered_cues, strict=True):
            row = projects.translation_for(db, line, language)
            row.text = cue.text
            row.origin = "srt"
            row.status = "ready"
    return len(created)




def _read_cues(path: Path) -> list[subtitles.Cue]:
    return subtitles.parse(path.read_text(encoding="utf-8-sig", errors="replace"))


@stage("subtitles", "Reading subtitles")
async def run_subtitles(ctx: JobContext) -> None:
    project = ctx.project()
    if store.artifact_path(project, "lines_imported") is not None:
        # Subtitles were imported after this job started; keep them.
        await ctx.progress(1.0)
        return
    spec = ctx.params.get("subtitles") or {}
    path = store.artifact_path(project, "subtitles_in")
    if path is None:
        if project.source_kind == "subtitles":
            path = store.source_path(project)
        if path is None:
            raise StageError("The subtitle file is missing.", code="artifact_missing")
    fp = store.fingerprint("subtitles", store.file_fingerprint(path), spec.get("role"), spec.get("language"))
    if store.artifact_fingerprint(project, "lines") == fp:
        await ctx.progress(1.0)
        return
    if path.stat().st_size > MAX_SUBTITLE_BYTES:
        raise StageError("The subtitle file is larger than 5 MB.", code="bad_subtitles")
    cues = await asyncio.to_thread(_read_cues, path)
    if not cues:
        raise StageError("No subtitle cues were found in that file.", code="bad_subtitles")
    role = spec.get("role", "source")
    lines_from_cues(ctx.db, project, cues, role, spec.get("language"))
    store.record_artifact(project, "lines", path, fp)
    ctx.db.commit()
    await ctx.progress(1.0)
