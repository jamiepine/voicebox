"""Synthesize each line's take through Voicebox's generation queue, then fit it.

Every take is an ordinary Generation (source "dub", hidden from History) made
by the same queue interactive Generate and MCP speak use. The dub job
enqueues one line at a time and waits for it, so a user's own generation
never waits behind more than one dub line.

A take is current when its fingerprint (text, voice, engine, language,
direction) matches the line's; edits change the fingerprint, which makes the
take stale, and Generate re-renders only stale lines.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

import soundfile as sf
from sqlalchemy.orm import Session

from ... import config
from ...database import DubLine, DubLineTranslation, DubProject, DubSpeaker
from ...database import Generation as DBGeneration
from . import fit, projects, store, timing, voice
from .jobs import JobContext, StageError, stage

logger = logging.getLogger(__name__)

RUNAWAY_FACTOR = 2.5
MAX_FIT_ROUNDS = 2


def _engine_for(db: Session, project: DubProject, profile_id: str, language: str) -> tuple[str, str | None]:
    """Engine for a voice: a library voice keeps its own engine when it can speak the language."""
    from ...backends import engine_has_model_sizes
    from ...database import VoiceProfile
    from .. import profiles as profiles_service

    options = projects.options_of(project)
    profile = db.get(VoiceProfile, profile_id)
    if profile is not None and profile.voice_type in ("preset", "designed"):
        engine = profiles_service.default_engine_for_profile(profile)
        if language.split("-")[0] not in voice.engine_languages(engine):
            raise StageError(f"The voice '{profile.name}' can't speak {language}.", code="engine_language")
        return engine, ("1.7B" if engine_has_model_sizes(engine) else None)
    return voice.choose_engine(language, options)


def take_fingerprint(text: str, profile_id: str | None, engine: str | None, model_size: str | None,
                     language: str, direction: str | None) -> str:
    return store.fingerprint("take", text.strip(), profile_id, engine, model_size, language, direction or None)


def current_fingerprints(db: Session, project: DubProject, language: str) -> dict[str, str | None]:
    """The fingerprint each line's take should have right now (None when it can't be voiced yet)."""
    speakers = {s.id: s for s in projects.speakers_of(db, project.id)}
    translations = projects.translations_of(db, project.id, language)
    result: dict[str, str | None] = {}
    voices: dict[str | None, tuple] = {}
    for line in projects.lines_of(db, project.id):
        row = translations.get(line.id)
        if row is None or not row.text.strip():
            result[line.id] = None
            continue
        key = line.voice_profile_id or line.speaker_id
        if key not in voices:
            profile_id = line.voice_profile_id or voice.voice_for(db, project, speakers.get(line.speaker_id))
            try:
                engine, size = _engine_for(db, project, profile_id, language) if profile_id else (None, None)
            except StageError:
                engine, size = None, None
            voices[key] = (profile_id, engine, size)
        profile_id, engine, size = voices[key]
        result[line.id] = (
            take_fingerprint(row.text, profile_id, engine, size, language, line.direction) if profile_id else None
        )
    return result


def take_state(row: DubLineTranslation | None, current: str | None) -> str:
    if row is None or not row.text.strip():
        return "none"
    if row.take_status in ("queued", "failed"):
        return row.take_status
    if row.take_status != "ready":
        return "none"
    return "ready" if current is not None and row.take_fingerprint == current else "stale"


def usable_takes(db: Session, project: DubProject, language: str) -> set[str]:
    """Lines whose take is ready and still matches the line (text, voice, engine, direction).

    Fit, mix and export all use this, so a take the line API shows as stale is never mixed.
    """
    translations = projects.translations_of(db, project.id, language)
    current = current_fingerprints(db, project, language)
    return {line_id for line_id, row in translations.items() if take_state(row, current.get(line_id)) == "ready"}


async def _await_generation(ctx: JobContext | None, generation_id: str) -> DBGeneration:
    """Wait for the queued generation to finish, cancelling it if the job is cancelled."""
    from ...services import task_queue
    from .jobs import JobCancelled

    while True:
        await asyncio.sleep(0.25)
        db = ctx.db if ctx is not None else None
        db.expire_all()
        gen = db.get(DBGeneration, generation_id)
        if gen is not None and gen.status in ("completed", "failed"):
            return gen
        if ctx is not None:
            try:
                ctx.check_cancel()
            except JobCancelled:
                task_queue.cancel_generation(generation_id)
                raise
            position = task_queue.get_queue_position(generation_id)
            if position:
                await ctx.progress(_fraction(ctx), "Waiting for the voice engine")


def _fraction(ctx: JobContext) -> float:
    state = ctx.params.get("_progress") or {}
    return state.get("fraction", 0.0)


async def synthesize(ctx: JobContext, db: Session, project: DubProject, line: DubLine, row: DubLineTranslation,
                     profile_id: str, engine: str, model_size: str | None, language: str, slot: float) -> None:
    """One take for one line, through the shared generation queue."""
    from ...services import history
    from ...services.generation import run_generation
    from ...services.task_queue import enqueue_generation
    from ...utils.tasks import get_task_manager

    instruct = line.direction if engine in ("qwen_custom_voice", "qwen_voice_design") else None
    fingerprint = take_fingerprint(row.text, profile_id, engine, model_size, language, line.direction)
    for attempt in range(2):
        generation_id = str(uuid.uuid4())
        await history.create_generation(
            profile_id=profile_id, text=row.text, language=language.split("-")[0], audio_path="", duration=0,
            seed=None, db=db, instruct=instruct, generation_id=generation_id, status="generating", engine=engine,
            model_size=model_size, source="dub",
        )
        row.take_status = "queued"
        row.take_error = None
        db.commit()
        get_task_manager().start_generation(task_id=generation_id, profile_id=profile_id, text=row.text)
        enqueue_generation(
            generation_id,
            run_generation(
                generation_id=generation_id, profile_id=profile_id, text=row.text, language=language.split("-")[0],
                engine=engine, model_size=model_size, seed=None, instruct=instruct, mode="generate",
            ),
        )
        gen = await _await_generation(ctx, generation_id)
        if gen.status != "completed":
            row.take_status = "failed"
            row.take_error = gen.error or "Generation failed"
            await _drop_generation(db, generation_id)
            db.commit()
            return
        audio_path = config.resolve_storage_path(gen.audio_path)
        audio, sr = await asyncio.to_thread(sf.read, str(audio_path), dtype="float32", always_2d=True)
        trimmed = fit.tidy(audio.mean(axis=1), sr)
        duration = len(trimmed) / sr
        if attempt == 0 and slot > 0 and duration > RUNAWAY_FACTOR * slot and duration > 3.0:
            logger.info("Take for line %s ran %.1fs for a %.1fs slot; retrying once", line.id, duration, slot)
            await _drop_generation(db, generation_id)
            continue
        previous = row.generation_id
        row.generation_id = generation_id
        row.take_fingerprint = fingerprint
        row.take_status = "ready"
        row.take_duration = round(duration, 3)
        row.fit_status = None
        db.commit()
        if previous and previous != generation_id:
            await _drop_generation(db, previous)
        record_rate_sample(db, project, line.speaker_id, language, len(row.text), duration)
        return


async def _drop_generation(db: Session, generation_id: str) -> None:
    from ...services import history

    try:
        await history.delete_generation(generation_id, db)
    except Exception as exc:  # noqa: BLE001 - a leftover take only costs disk
        logger.debug("Couldn't delete superseded take %s: %s", generation_id, exc)


def record_rate_sample(db: Session, project: DubProject, speaker_id: str | None, language: str, chars: int,
                       seconds: float) -> None:
    """Recalibrate the speaker's speaking rate from its first takes."""
    speaker = db.get(DubSpeaker, speaker_id) if speaker_id else None
    if speaker is None:
        return
    samples = dict(speaker.rate_samples or {})
    mine = list(samples.get(language) or [])
    if len(mine) >= timing.CALIBRATION_TAKES:
        return
    mine.append([chars, round(seconds, 3)])
    samples[language] = mine
    speaker.rate_samples = samples
    rates = dict(speaker.rates or {})
    rates[language] = timing.calibrated_rate(language, [tuple(s) for s in mine])
    speaker.rates = rates
    db.commit()


def lines_to_generate(db: Session, project: DubProject, language: str, scope: str | list[str]) -> list[DubLine]:
    current = current_fingerprints(db, project, language)
    translations = projects.translations_of(db, project.id, language)
    chosen = []
    for line in projects.lines_of(db, project.id):
        row = translations.get(line.id)
        if row is None or not row.text.strip():
            continue
        if isinstance(scope, list):
            if line.id in scope:
                chosen.append(line)
            continue
        if line.locked:
            continue
        if scope == "all" or take_state(row, current.get(line.id)) != "ready":
            chosen.append(line)
    return chosen


async def generate_lines(ctx: JobContext, db: Session, project: DubProject, language: str,
                         lines: list[DubLine], label: str = "Generating") -> int:
    speakers = {s.id: s for s in projects.speakers_of(db, project.id)}
    slot_by_id = timing.slots(projects.lines_of(db, project.id))
    made = 0
    for index, line in enumerate(lines):
        ctx.check_cancel()
        ctx.params["_progress"] = {"fraction": index / max(len(lines), 1)}
        await ctx.progress(index / max(len(lines), 1), f"{label} {index + 1} of {len(lines)}")
        row = projects.translation_for(db, line, language)
        profile_id = line.voice_profile_id or voice.voice_for(db, project, speakers.get(line.speaker_id))
        if not profile_id:
            row.take_status = "failed"
            row.take_error = "This line's speaker has no voice yet."
            db.commit()
            continue
        engine, size = _engine_for(db, project, profile_id, language)
        await asyncio.to_thread(voice.require_installed, engine, size)
        await synthesize(ctx, db, project, line, row, profile_id, engine, size, language, slot_by_id.get(line.id, 0))
        made += 1
    return made


@stage("generate", "Generating")
async def run_generate(ctx: JobContext) -> None:
    project = ctx.project()
    language = ctx.language
    scope = ctx.params.get("line_ids") or ctx.params.get("scope") or "stale"
    lines = lines_to_generate(ctx.db, project, language, scope)
    made = await generate_lines(ctx, ctx.db, project, language, lines)
    job = ctx.job()
    job.result = {**(job.result or {}), "generated": (job.result or {}).get("generated", 0) + made}
    ctx.db.commit()
    await ctx.progress(1.0)


# -- fit ---------------------------------------------------------------------------


def take_audio_path(db: Session, row: DubLineTranslation) -> Path | None:
    if not row.generation_id:
        return None
    gen = db.get(DBGeneration, row.generation_id)
    if gen is None or not gen.audio_path:
        return None
    from ...services import versions

    default = versions.get_default_version(gen.id, db)
    path = config.resolve_storage_path(default.audio_path if default else gen.audio_path)
    return path if path is not None and path.exists() else None


def fitted_path(project: DubProject, language: str, line_id: str) -> Path:
    folder = store.project_dir(project.id) / "takes" / language
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{line_id}.wav"


def fit_language(db: Session, project: DubProject, language: str) -> dict:
    """Measure every ready take, apply shared turn factors and write fitted 48 kHz takes."""
    options = projects.options_of(project)
    lines = projects.lines_of(db, project.id)
    slot_by_id = timing.slots(lines)
    translations = projects.translations_of(db, project.id, language)
    usable = usable_takes(db, project, language)
    items: list[fit.FitItem] = []
    for line in lines:
        row = translations.get(line.id)
        if row is None or line.id not in usable or row.take_duration is None:
            continue
        items.append(fit.FitItem(line.id, line.speaker_id, line.start, line.end, row.take_duration,
                                 slot_by_id[line.id]))
    factors = fit.phrase_factors(items, options.phrase_pace)
    counts = {"fits": 0, "tight": 0, "overflow": 0}
    for item in items:
        row = translations[item.line_id]
        factor = round(factors[item.line_id], 4)
        ratio = item.ratio
        row.slot_seconds = item.slot
        row.fit_ratio = round(ratio, 3)
        row.fit_factor = factor
        row.fit_status = fit.classify(ratio)
        counts[row.fit_status] += 1
        out = fitted_path(project, language, item.line_id)
        marker = store.fingerprint(row.take_fingerprint, row.generation_id, factor)
        stamp = out.with_suffix(".fp")
        if out.exists() and stamp.exists() and stamp.read_text() == marker:
            continue
        src = take_audio_path(db, row)
        if src is None:
            row.take_status = "failed"
            row.take_error = "The take's audio is missing; generate it again."
            continue
        audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
        fitted = fit.fitted_take(audio.mean(axis=1), sr, factor)
        sf.write(str(out), fitted, fit.OUTPUT_RATE, subtype="FLOAT")
        stamp.write_text(marker)
    db.commit()
    return counts


@stage("fit", "Fitting timing")
async def run_fit(ctx: JobContext) -> None:
    project = ctx.project()
    counts = await asyncio.to_thread(fit_language, ctx.db, project, ctx.language)
    job = ctx.job()
    job.result = {**(job.result or {}), "fit": counts}
    ctx.db.commit()
    await ctx.progress(1.0)


@stage("autofit", "Fitting automatically")
async def run_autofit(ctx: JobContext) -> None:
    """Shorten and regenerate overflowing lines, at most twice per line."""
    from . import translate

    project = ctx.project()
    language = ctx.language
    if not projects.options_of(project).fit_auto:
        await ctx.progress(1.0)
        return
    for round_number in range(MAX_FIT_ROUNDS):
        translations = projects.translations_of(ctx.db, project.id, language)
        lines = [
            line for line in projects.lines_of(ctx.db, project.id)
            if (row := translations.get(line.id)) is not None
            and row.fit_status == "overflow" and not row.allow_overlap and not line.locked
            and row.shorten_attempts < MAX_FIT_ROUNDS
        ]
        if not lines:
            break
        await ctx.progress(round_number / MAX_FIT_ROUNDS, f"Shortening {len(lines)} long line(s)")
        try:
            await translate.translate_lines(ctx, ctx.db, project, language, lines, shorten=True)
        except StageError as exc:
            projects.add_warning(project, "autofit_unavailable", f"Couldn't shorten long lines automatically: {exc}")
            ctx.db.commit()
            break
        shortened = []
        for line in lines:
            row = projects.translation_for(ctx.db, line, language)
            row.shorten_attempts += 1
            if row.suggestion and len(row.suggestion) < len(row.text):
                row.text = row.suggestion
                row.suggestion = None
                shortened.append(line)
        ctx.db.commit()
        if not shortened:
            continue
        await generate_lines(ctx, ctx.db, project, language, shortened, label="Regenerating shortened line")
        await asyncio.to_thread(fit_language, ctx.db, project, language)
    await ctx.progress(1.0)


def overflow_count(db: Session, project: DubProject, language: str) -> int:
    return sum(
        1 for row in projects.translations_of(db, project.id, language).values()
        if row.fit_status == "overflow" and not row.allow_overlap
    )


def fit_summary(db: Session, project: DubProject, language: str) -> dict:
    rows = projects.translations_of(db, project.id, language).values()
    statuses = [row.fit_status for row in rows if row.fit_status]
    return {status: statuses.count(status) for status in ("fits", "tight", "overflow")}


