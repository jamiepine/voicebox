"""Audiobook projects: zip import, resumable per-chapter generation, mastering and export."""

import asyncio
import functools
import json
import logging
import math
import random
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy.orm import Session, defer

from .. import config
from ..database import (
    AudiobookChapter as DBAudiobookChapter,
    AudiobookChunk as DBAudiobookChunk,
    AudiobookProject as DBAudiobookProject,
    ProfileSample as DBProfileSample,
    VoiceProfile as DBVoiceProfile,
    session as db_session,
)
from ..models import (
    AudiobookChange,
    AudiobookChapterDetail,
    AudiobookChapterSummary,
    AudiobookChunk,
    AudiobookProjectDetail,
    AudiobookProjectSummary,
    AudiobookProjectUpdate,
    AudiobookSettings,
)
from ..utils.audio import has_tts_runaway, save_audio, trim_tts_output
from . import audiobook_qa, task_queue

logger = logging.getLogger(__name__)

# Take verification / stutter alignment. A module-level hook so tests can swap in a fake with the
# same functions (transcribe_words, stutter_cut_points, unload, is_loaded, WhisperUnavailableError).
qa = audiobook_qa

SAMPLE_RATE = 24000
WORDS_PER_SECOND = 2.6
MAX_SEED = 2**31 - 1
RETRY_SEED_STEP = 1000

# Accepted chunk duration relative to the words-per-second estimate. The
# absolute slack keeps one- and two-word heading chunks from failing on the
# model's natural lead-in and tail.
MIN_DURATION_RATIO = 0.35
MAX_DURATION_RATIO = 2.6
DURATION_SLACK_SECONDS = 1.0

# Silence kept after each chunk's last speech frame. Short on purpose: the
# planned sentence/paragraph/heading gaps are inserted explicitly at stitch time.
CHUNK_TAIL_MS = 80

FADE_IN_MS = 8
FADE_OUT_MS = 12
MAX_CHUNK_GAIN_DB = 6.0
MAX_LOUDNESS_GAIN_DB = 30.0
LIMITER_CEILING_DB = -1.0
LIMITER_KNEE_RATIO = 0.8

REGENERATE_WAIT_SECONDS = 900
MAX_TITLE_SLUG_CHARS = 40
# File names tried for a chapter master while older ones are open (Windows).
MAX_MASTER_VERSIONS = 10

ACTIVE_CHAPTER_STATUSES = ("queued", "running")
TEXT_SETTING_KEYS = ("stutter_style", "expand_numbers", "expand_abbreviations", "split_fused_headings", "lexicon")
# Gaps are not planned in any more: each chunk stores its boundary and the stitcher applies the
# current gap settings, so a gap change needs a restitch, not a replan.
PLAN_SETTING_KEYS = ("target_chars", "min_chars", "max_chars")
SAMPLING_SETTING_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty")
TEMPERATURE_SETTING_KEYS = (
    "auto_temperature",
    "temperature_base",
    "expressiveness",
    "temperature_min",
    "temperature_max",
)
# Gap defaults before v2. Stored v1 settings that still hold exactly these (and no v2 key) load
# with the v2 defaults, since v1 saved every default into the project.
V1_GAP_DEFAULTS = {"sentence_gap_ms": 250, "paragraph_gap_ms": 450, "heading_gap_ms": 800}
V2_SETTINGS_MARKER = "stutter_pause_ms"

# Qwen's own sampling temperature: what a take used when none was passed.
DEFAULT_MODEL_TEMPERATURE = 0.9
DIRTY_TOLERANCE = 0.005
# Fades around an inserted stutter pause.
STUTTER_FADE_MS = 8
# Whisper WER over whitespace-split words is meaningless for scripts without spaces.
NO_WER_LANGUAGES = frozenset({"zh", "ja"})

# Chapters whose job must stop before its next chunk. This is how a running
# chapter is paused: its asyncio task is never cancelled, because the engine
# call runs in a thread that cancellation cannot stop, and the serial worker
# would start the next job on the same model while that thread still runs.
_cancelled_chapters: set[str] = set()
# Chapters whose run_chapter job has claimed them and not exited yet. A paused
# chapter stays here until the chunk that was in flight finishes.
_running_chapter_jobs: set[str] = set()
# Chunks whose single-chunk regeneration job is executing.
_running_chunk_jobs: set[str] = set()
# chunk_id -> future a regenerate request is waiting on. A queued job that is
# dropped before it starts never runs its ``finally``, so whoever drops it
# resolves the future instead (see delete_project).
_chunk_waiters: dict[str, asyncio.Future] = {}
# chapter_id -> chunk_index currently being synthesized (progress display only).
_current_chunk: dict[str, int] = {}
# Take checks / stitch-time stutter analyses using the verification model right now (event loop only).
_qa_users = 0


class AudiobookNotFoundError(LookupError):
    """Raised when a project, chapter or chunk does not exist."""


class AudiobookConflictError(RuntimeError):
    """Raised when an operation is not allowed while generation is active."""


class _ChapterCancelled(Exception):
    """Internal signal: the chapter's cancel flag was raised between chunks."""


@dataclass
class _JobContext:
    project_id: str
    chapter_id: str
    profile_id: str
    ref_sample_id: str | None
    engine: str
    model_size: str
    language: str
    seed: int
    settings: AudiobookSettings
    chapter_dir: Path


@dataclass
class _ChunkWork:
    id: str
    chunk_index: int
    text: str
    max_new_tokens: int
    seed: int
    est_seconds: float
    temperature: float | None = None  # passed to the engine; None = model default


@dataclass
class _TakeAnalysis:
    """Whisper check of one take."""

    transcript: str
    wer: float | None
    cuts: list[int] | None  # None: the stutter search failed, search again at the next stitch
    # Stutters in the text that got no cut (no clean break between fragment and word).
    stutter_misses: int = 0


@dataclass
class _BestTake:
    """Best take among those rejected by the Whisper check (WER or stutter breaks)."""

    audio: np.ndarray
    analysis: _TakeAnalysis
    seed: int
    reason: str = ""


def _now() -> datetime:
    return datetime.now(UTC)


def _open_session() -> Session:
    # Read the module attribute at call time: init_db() (or a test) installs
    # the sessionmaker after this module is imported.
    if db_session.SessionLocal is None:
        raise RuntimeError("Database has not been initialized")
    return db_session.SessionLocal()


@contextmanager
def _session_scope():
    """Short-lived session for background jobs: commit on success, always close."""
    db = _open_session()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _chapter_job_id(chapter_id: str) -> str:
    return f"audiobook:{chapter_id}"


def _chunk_job_id(chunk_id: str) -> str:
    return f"audiobook-chunk:{chunk_id}"


def _json_list(raw: str | None) -> list:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def _word_count(text: str) -> int:
    return len(text.split())


def _est_seconds(words: int) -> float:
    return words / WORDS_PER_SECOND


def _max_new_tokens_for(words: int) -> int:
    """Token budget for a chunk: 12 Hz codec frames with 60% headroom (mirrors plan_chunks)."""
    tokens = math.ceil(words / WORDS_PER_SECOND * 12 * 1.6) + 48
    return max(96, min(4096, tokens))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    slug = slug[:MAX_TITLE_SLUG_CHARS].strip("-")
    return slug or "chapter"


def _safe_filename(text: str) -> str:
    """Windows-safe file name that keeps the title readable (``& , ; '`` are legal)."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    return cleaned[:120] or "Chapter"


def _load_settings(project: DBAudiobookProject) -> AudiobookSettings:
    stored: dict = {}
    if project.settings:
        try:
            loaded = json.loads(project.settings)
            if isinstance(loaded, dict):
                stored = loaded
        except ValueError:
            logger.warning("Invalid settings JSON on audiobook project %s, using defaults", project.id)
    if (
        stored
        and V2_SETTINGS_MARKER not in stored
        and all(stored.get(key) == value for key, value in V1_GAP_DEFAULTS.items())
    ):
        # Saved by v1 with its untouched (too short) gap defaults: use the v2 defaults.
        stored = {key: value for key, value in stored.items() if key not in V1_GAP_DEFAULTS}
    try:
        return AudiobookSettings.model_validate(stored)
    except ValidationError as e:
        logger.warning("Stored settings for audiobook project %s are invalid (%s), using defaults", project.id, e)
        return AudiobookSettings()


def _effective_seed(project_seed: int, chunk: DBAudiobookChunk) -> int:
    if chunk.seed is not None:
        return int(chunk.seed)
    return int(project_seed) + int(chunk.chunk_index)


def _sanitize_options(settings: AudiobookSettings):
    from ..utils.script_text import SanitizeOptions

    return SanitizeOptions(
        stutter_style=settings.stutter_style,
        expand_numbers=settings.expand_numbers,
        expand_abbreviations=settings.expand_abbreviations,
        split_fused_headings=settings.split_fused_headings,
        lexicon=dict(settings.lexicon),
    )


def _plan_options(settings: AudiobookSettings):
    from ..utils.script_text import PlanOptions

    return PlanOptions(
        target_chars=settings.target_chars,
        min_chars=settings.min_chars,
        max_chars=settings.max_chars,
        sentence_gap_ms=settings.sentence_gap_ms,
        paragraph_gap_ms=settings.paragraph_gap_ms,
        heading_gap_ms=settings.heading_gap_ms,
        words_per_second=WORDS_PER_SECOND,
    )


def _sanitize(paragraphs: list[str], settings: AudiobookSettings):
    """Run the sanitizer and return (clean_text, changes, warnings, plans)."""
    from ..utils.script_text import plan_chunks, sanitize_paragraphs

    result = sanitize_paragraphs(paragraphs, _sanitize_options(settings))
    plans = plan_chunks(result.paragraphs, _plan_options(settings))
    changes = [
        {"rule": c.rule, "before": c.before, "after": c.after, "paragraph": int(c.paragraph)}
        for c in result.changes
    ]
    return result.clean_text, changes, list(result.warnings), plans


def _plan_clean_text(clean_text: str, settings: AudiobookSettings) -> list:
    from ..utils.script_text import parse_clean_text, plan_chunks

    paragraphs = parse_clean_text(clean_text, detect_headings=settings.split_fused_headings)
    return plan_chunks(paragraphs, _plan_options(settings))


def _temperature_options(settings: AudiobookSettings):
    from ..utils.script_text import TemperatureOptions

    return TemperatureOptions(
        base=settings.temperature_base,
        expressiveness=settings.expressiveness,
        t_min=settings.temperature_min,
        t_max=settings.temperature_max,
    )


def _apply_temperature_pass(
    chunks: list[DBAudiobookChunk],
    settings: AudiobookSettings,
    *,
    only_ids: set[str] | None = None,
) -> None:
    """Preset ``auto_temperature`` / ``temperature`` of a chapter's chunks (caller commits).

    The pass always sees the whole chapter (neighbour smoothing); ``only_ids`` limits which rows
    are written. Locked chunks keep their temperature. With ``auto_temperature`` off, the presets
    are cleared and unlocked chunks fall back to the project temperature / model default.
    """
    from ..utils.script_text import plan_temperatures

    ordered = sorted(chunks, key=lambda c: c.chunk_index)
    if settings.auto_temperature and ordered:
        choices = plan_temperatures(
            [c.text or "" for c in ordered],
            [c.kind or "body" for c in ordered],
            _temperature_options(settings),
        )
    else:
        choices = [None] * len(ordered)
    for chunk, choice in zip(ordered, choices, strict=True):
        if only_ids is not None and chunk.id not in only_ids:
            continue
        chunk.auto_temperature = choice.value if choice is not None else None
        chunk.temperature_note = choice.note if choice is not None else None
        if not chunk.temperature_locked:
            chunk.temperature = chunk.auto_temperature


def _backfill_temperature_presets(chunks: list[DBAudiobookChunk], settings: AudiobookSettings) -> bool:
    """Preset chunks that never had the expressiveness pass (imported before v2); caller commits.

    Only unlocked chunks that are not done are written, so finished takes do not turn dirty.
    Returns True when any row changed.
    """
    if not settings.auto_temperature:
        return False
    missing = {c.id for c in chunks if c.auto_temperature is None and not c.temperature_locked and c.status != "done"}
    if not missing:
        return False
    _apply_temperature_pass(chunks, settings, only_ids=missing)
    return True


def _chapter_chunks(db: Session, chapter_id: str) -> list[DBAudiobookChunk]:
    return (
        db.query(DBAudiobookChunk)
        .filter(DBAudiobookChunk.chapter_id == chapter_id)
        .order_by(DBAudiobookChunk.chunk_index)
        .all()
    )


def _gen_temperature(chunk_temperature: float | None, settings: AudiobookSettings) -> float | None:
    """Temperature passed to the engine: the chunk's, else the project's, else None (model default)."""
    if chunk_temperature is not None:
        return float(chunk_temperature)
    if settings.temperature is not None:
        return float(settings.temperature)
    return None


def _effective_temperature(chunk_temperature: float | None, settings: AudiobookSettings) -> float:
    value = _gen_temperature(chunk_temperature, settings)
    return DEFAULT_MODEL_TEMPERATURE if value is None else value


def _is_dirty(status: str, temperature: float | None, temperature_used: float | None, settings) -> bool:
    """A finished take whose temperature differs from what the chunk is now set to.

    A take from before v2 has no ``temperature_used``; it was made at the project temperature
    when one was set, else at the model default.
    """
    if status != "done":
        return False
    if temperature_used is None:
        used = _effective_temperature(None, settings)
    else:
        used = float(temperature_used)
    return abs(_effective_temperature(temperature, settings) - used) > DIRTY_TOLERANCE


def _json_cuts(raw: str | None) -> list[int] | None:
    """Stored stutter cuts; None when the take was never analysed."""
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list):
        return None
    return [int(v) for v in value if isinstance(v, int | float) and v >= 0]


def _chunk_boundary(chunks: list[DBAudiobookChunk], i: int) -> str:
    from ..utils.script_text import BOUNDARIES, infer_boundary

    chunk = chunks[i]
    if chunk.boundary in BOUNDARIES:
        return chunk.boundary
    return infer_boundary(
        is_last=i == len(chunks) - 1,
        next_kind=chunks[i + 1].kind if i + 1 < len(chunks) else None,
        pause_after_ms=chunk.pause_after_ms,
    )


def _gap_ms(boundary: str | None, settings: AudiobookSettings) -> int:
    from ..utils.script_text import boundary_gap_ms

    return boundary_gap_ms(
        boundary,
        sentence_gap_ms=settings.sentence_gap_ms,
        paragraph_gap_ms=settings.paragraph_gap_ms,
        heading_gap_ms=settings.heading_gap_ms,
    )


def _replace_chunks(
    db: Session,
    chapter: DBAudiobookChapter,
    plans: list,
    settings: AudiobookSettings | None = None,
) -> None:
    """Swap a chapter's chunk rows for a fresh plan, preset temperatures and reset its progress."""
    db.query(DBAudiobookChunk).filter(DBAudiobookChunk.chapter_id == chapter.id).delete(synchronize_session=False)
    rows = []
    for plan in plans:
        row = DBAudiobookChunk(
            id=str(uuid.uuid4()),
            chapter_id=chapter.id,
            chunk_index=int(plan.index),
            text=plan.text,
            kind=plan.kind,
            boundary=getattr(plan, "boundary", None),
            pause_after_ms=int(plan.pause_after_ms),
            max_new_tokens=int(plan.max_new_tokens),
            seed=None,
            status="pending",
            attempts=0,
            temperature_locked=False,
        )
        rows.append(row)
        db.add(row)
    _apply_temperature_pass(rows, settings or AudiobookSettings())
    chapter.words = sum(int(p.words) for p in plans)
    chapter.chunks_total = len(plans)
    chapter.chunks_done = 0
    chapter.status = "pending"
    chapter.output_path = None
    chapter.duration = None
    chapter.error = None
    chapter.started_at = None
    chapter.finished_at = None
    chapter.gen_seconds = 0.0


def _resolve_under_audiobooks(path: Path | None) -> Path | None:
    """Return ``path`` only when it lives inside the audiobooks dir (guards rmtree/unlink)."""
    if path is None:
        return None
    root = config.get_audiobooks_dir().resolve()
    try:
        resolved = path.resolve()
    except OSError:
        return None
    if resolved == root or not resolved.is_relative_to(root):
        return None
    return resolved


def _chapter_dir(db: Session, chapter: DBAudiobookChapter) -> Path:
    """Directory holding a chapter's chunk wavs (stable across reorders once audio exists)."""
    row = (
        db.query(DBAudiobookChunk.audio_path)
        .filter(DBAudiobookChunk.chapter_id == chapter.id, DBAudiobookChunk.audio_path.is_not(None))
        .first()
    )
    if row is not None:
        resolved = config.resolve_storage_path(row[0])
        if resolved is not None:
            return resolved.parent
    if chapter.output_path:
        resolved = config.resolve_storage_path(chapter.output_path)
        if resolved is not None:
            return resolved.with_name(_master_base(resolved))

    project_dir = config.get_audiobooks_dir() / chapter.project_id
    candidate = project_dir / f"{chapter.chapter_index + 1:02d}-{_slugify(chapter.title)}"
    # This chapter has no audio yet, so an existing folder with that name
    # belongs to another chapter (e.g. same title after a reorder).
    if candidate.exists():
        candidate = project_dir / f"{candidate.name}-{chapter.id[:8]}"
    return candidate


def _master_base(path: Path) -> str:
    """``<NN>-<slug>`` of a chapter master (``<NN>-<slug>.wav`` or a ``<NN>-<slug>.<n>.wav`` version).

    Chapter folder names never contain a dot (see ``_slugify``).
    """
    return path.name.split(".", 1)[0]


def _remove_masters(chapter_dir: Path, keep: Path | None = None) -> None:
    """Best-effort delete of a chapter's stitched wav/mp3 files, every version except ``keep``.

    A file the chapter player is still streaming cannot be deleted on
    Windows; it is left behind and removed by a later call.
    """
    for path in chapter_dir.parent.glob(f"{chapter_dir.name}.*"):
        if path.suffix not in (".wav", ".mp3") or path.with_suffix(".wav") == keep:
            continue
        try:
            path.unlink()
        except OSError as e:
            logger.debug("Could not delete old chapter audio %s: %s", path.name, e)


def _delete_chapter_files(db: Session, chapter: DBAudiobookChapter) -> None:
    chapter_dir = _resolve_under_audiobooks(_chapter_dir(db, chapter))
    if chapter_dir is None:
        return
    if chapter_dir.is_dir():
        shutil.rmtree(chapter_dir, ignore_errors=True)
    _remove_masters(chapter_dir)


def _count_done(db: Session, chapter_id: str) -> int:
    return (
        db.query(func.count(DBAudiobookChunk.id))
        .filter(DBAudiobookChunk.chapter_id == chapter_id, DBAudiobookChunk.status == "done")
        .scalar()
        or 0
    )


def _derive_project_status(statuses: list[str]) -> str:
    if not statuses:
        return "draft"
    if "running" in statuses:
        return "running"
    if "queued" in statuses:
        return "queued"
    if all(s == "completed" for s in statuses):
        return "completed"
    if "failed" in statuses:
        return "failed"
    if any(s in ("paused", "interrupted", "completed") for s in statuses):
        return "paused"
    return "draft"


def _refresh_project_status(db: Session, project_id: str) -> None:
    """Recompute the project status from its included chapters (caller commits)."""
    db.flush()
    project = db.query(DBAudiobookProject).filter_by(id=project_id).first()
    if project is None:
        return
    statuses = [
        status
        for (status,) in db.query(DBAudiobookChapter.status).filter(
            DBAudiobookChapter.project_id == project_id,
            DBAudiobookChapter.include == True,  # noqa: E712 -- SQL comparison, not identity
        )
    ]
    project.status = _derive_project_status(statuses)
    project.updated_at = _now()


def _get_project(db: Session, project_id: str) -> DBAudiobookProject:
    project = db.query(DBAudiobookProject).filter_by(id=project_id).first()
    if project is None:
        raise AudiobookNotFoundError(f"Audiobook project not found: {project_id}")
    return project


def _get_chapter(db: Session, chapter_id: str) -> DBAudiobookChapter:
    chapter = db.query(DBAudiobookChapter).filter_by(id=chapter_id).first()
    if chapter is None:
        raise AudiobookNotFoundError(f"Chapter not found: {chapter_id}")
    return chapter


def _get_chunk(db: Session, chunk_id: str) -> DBAudiobookChunk:
    chunk = db.query(DBAudiobookChunk).filter_by(id=chunk_id).first()
    if chunk is None:
        raise AudiobookNotFoundError(f"Chunk not found: {chunk_id}")
    return chunk


def _file_exists(stored_path: str | None) -> bool:
    if not stored_path:
        return False
    resolved = config.resolve_storage_path(stored_path)
    return resolved is not None and resolved.is_file()


def import_zip(
    upload_path: str | Path | bytes,
    filename: str,
    profile_id: str | None = None,
    name: str | None = None,
) -> str:
    """Parse a zip of chapter scripts into a draft project.

    Every chapter is sanitized and planned into chunks with the default
    settings. Runs synchronously (CPU-bound parsing); call it through
    ``asyncio.to_thread`` from request handlers.

    Args:
        upload_path: Path to the uploaded zip on disk, or its bytes.
        filename: Original upload name, stored for display.
        profile_id: Optional voice profile to preselect.
        name: Optional project name; defaults to the zip's stem.

    Returns:
        The new project's id.

    Raises:
        ValueError: If the zip is unreadable, has no .docx scripts, or the profile does not exist.
    """
    from ..utils.script_text import read_script_zip

    source = upload_path if isinstance(upload_path, bytes) else str(upload_path)
    try:
        chapters, import_warnings = read_script_zip(source)
    except zipfile.BadZipFile as e:
        raise ValueError(f"Not a valid zip file: {e}") from e
    if not chapters:
        raise ValueError("No .docx chapter scripts were found in the zip")

    settings = AudiobookSettings()
    prepared = []
    for source_chapter in chapters:
        paragraphs = [p for p in source_chapter.paragraphs if p and p.strip()]
        clean_text, changes, warnings, plans = _sanitize(paragraphs, settings)
        warnings = list(source_chapter.warnings) + warnings
        if not plans:
            warnings.append("No narratable text found in this chapter")
        prepared.append((source_chapter, paragraphs, clean_text, changes, warnings, plans))

    db = _open_session()
    try:
        if profile_id and db.query(DBVoiceProfile).filter_by(id=profile_id).first() is None:
            raise ValueError(f"Profile not found: {profile_id}")

        project_name = (name or "").strip() or Path(filename or "").stem.strip() or "Audiobook"
        project = DBAudiobookProject(
            id=str(uuid.uuid4()),
            name=project_name[:200],
            profile_id=profile_id or None,
            ref_sample_id=None,
            engine="qwen",
            model_size="1.7B",
            language="en",
            seed=random.randint(0, MAX_SEED),
            settings=json.dumps(settings.model_dump()),
            source_filename=filename,
            import_warnings=json.dumps(list(import_warnings)),
            status="draft",
        )
        db.add(project)

        for index, (source_chapter, paragraphs, clean_text, changes, warnings, plans) in enumerate(prepared):
            chapter = DBAudiobookChapter(
                id=str(uuid.uuid4()),
                project_id=project.id,
                chapter_index=index,
                include=True,
                title=(source_chapter.title or f"Chapter {index + 1}")[:300],
                source_key=source_chapter.key,
                raw_text="\n\n".join(paragraphs),
                clean_text=clean_text,
                changes=json.dumps(changes),
                warnings=json.dumps(warnings),
            )
            db.add(chapter)
            _replace_chunks(db, chapter, plans, settings)

        db.commit()
        return project.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _chunk_response(
    chunk: DBAudiobookChunk,
    project_seed: int,
    settings: AudiobookSettings | None = None,
    *,
    boundary: str | None = None,
) -> AudiobookChunk:
    from ..utils.script_text import find_stutters

    settings = settings or AudiobookSettings()
    boundary = boundary or chunk.boundary or "sentence"
    cuts = _json_cuts(chunk.stutter_cuts)
    stutter_count = len(find_stutters(chunk.text or ""))
    if cuts is not None:
        cuts_count = len(cuts)
    elif stutter_count == 0 and chunk.status == "done":
        cuts_count = 0  # nothing to analyse
    else:
        cuts_count = None
    # A stitched chunk shows the gap the chapter file actually has; otherwise the gap its boundary
    # gets with the current settings.
    pause_after_ms = chunk.pause_after_ms if chunk.offset_seconds is not None else _gap_ms(boundary, settings)
    return AudiobookChunk(
        id=chunk.id,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        kind=chunk.kind or "body",
        pause_after_ms=pause_after_ms or 0,
        seed=_effective_seed(project_seed, chunk),
        status=chunk.status,
        attempts=chunk.attempts or 0,
        duration=chunk.duration,
        error=chunk.error,
        has_audio=_file_exists(chunk.audio_path),
        boundary=boundary,
        temperature=chunk.temperature,
        auto_temperature=chunk.auto_temperature,
        temperature_locked=bool(chunk.temperature_locked),
        temperature_note=chunk.temperature_note,
        temperature_used=chunk.temperature_used,
        effective_temperature=round(_effective_temperature(chunk.temperature, settings), 4),
        is_dirty=_is_dirty(chunk.status, chunk.temperature, chunk.temperature_used, settings),
        wer=chunk.wer,
        transcript=chunk.transcript,
        stutter_count=stutter_count,
        stutter_cuts_count=cuts_count,
        offset_seconds=chunk.offset_seconds,
    )


def _chunk_stats(rows, settings: AudiobookSettings) -> dict[str, Any]:
    """``dirty_count`` / ``avg_wer`` from (status, temperature, temperature_used, wer) tuples."""
    dirty = 0
    wers = []
    for status, temperature, temperature_used, wer in rows:
        if _is_dirty(status, temperature, temperature_used, settings):
            dirty += 1
        if wer is not None:
            wers.append(float(wer))
    return {"dirty_count": dirty, "avg_wer": round(sum(wers) / len(wers), 4) if wers else None}


def _chapter_summary_fields(
    chapter: DBAudiobookChapter,
    realtime_factor: float | None,
    *,
    changes: list,
    warnings: list,
    chunk_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    est_seconds = _est_seconds(chapter.words or 0)
    eta_seconds = None
    if chapter.status in ACTIVE_CHAPTER_STATUSES and realtime_factor and chapter.chunks_total:
        remaining = est_seconds * (1.0 - (chapter.chunks_done or 0) / chapter.chunks_total)
        eta_seconds = max(0.0, remaining / realtime_factor)
    return {
        "id": chapter.id,
        "chapter_index": chapter.chapter_index,
        "include": bool(chapter.include),
        "title": chapter.title,
        "words": chapter.words or 0,
        "chunks_total": chapter.chunks_total or 0,
        "chunks_done": chapter.chunks_done or 0,
        "status": chapter.status,
        "duration": chapter.duration,
        "error": chapter.error,
        "has_audio": chapter.status == "completed" and _file_exists(chapter.output_path),
        "warnings_count": len(warnings),
        "changes_count": len(changes),
        "est_seconds": round(est_seconds, 1),
        "gen_seconds": chapter.gen_seconds,
        "eta_seconds": eta_seconds,
        **(chunk_stats or {"dirty_count": 0, "avg_wer": None}),
    }


def _realtime_factor(db: Session, chapters: list[DBAudiobookChapter]) -> float | None:
    """Audio seconds produced per wall-clock second of generation, measured."""
    gen_seconds = sum(c.gen_seconds or 0.0 for c in chapters)
    if gen_seconds <= 0:
        return None
    chapter_ids = [c.id for c in chapters]
    audio_seconds = (
        db.query(func.sum(DBAudiobookChunk.duration))
        .filter(DBAudiobookChunk.chapter_id.in_(chapter_ids), DBAudiobookChunk.status == "done")
        .scalar()
        or 0.0
    )
    if audio_seconds <= 0:
        return None
    return round(float(audio_seconds) / gen_seconds, 3)


def _profile_names(db: Session, profile_ids: set[str]) -> dict[str, str]:
    if not profile_ids:
        return {}
    rows = db.query(DBVoiceProfile.id, DBVoiceProfile.name).filter(DBVoiceProfile.id.in_(profile_ids)).all()
    return {pid: pname for pid, pname in rows}


def list_projects(db: Session) -> list[AudiobookProjectSummary]:
    """List all audiobook projects, most recently updated first."""
    projects = db.query(DBAudiobookProject).order_by(DBAudiobookProject.updated_at.desc()).all()
    names = _profile_names(db, {p.profile_id for p in projects if p.profile_id})

    counts: dict[str, list[int]] = {}
    rows = (
        db.query(DBAudiobookChapter.project_id, DBAudiobookChapter.status, func.count(DBAudiobookChapter.id))
        .filter(DBAudiobookChapter.include == True)  # noqa: E712 -- SQL comparison, not identity
        .group_by(DBAudiobookChapter.project_id, DBAudiobookChapter.status)
        .all()
    )
    for project_id, status, count in rows:
        total_done = counts.setdefault(project_id, [0, 0])
        total_done[0] += count
        if status == "completed":
            total_done[1] += count

    return [
        AudiobookProjectSummary(
            id=p.id,
            name=p.name,
            profile_id=p.profile_id,
            profile_name=names.get(p.profile_id) if p.profile_id else None,
            status=p.status,
            chapters_total=counts.get(p.id, [0, 0])[0],
            chapters_done=counts.get(p.id, [0, 0])[1],
            created_at=p.created_at,
            updated_at=p.updated_at,
        )
        for p in projects
    ]


def get_project_detail(project_id: str, db: Session) -> AudiobookProjectDetail:
    """Project snapshot with per-chapter progress; cheap enough to poll (no texts)."""
    project = _get_project(db, project_id)
    chapters = (
        db.query(DBAudiobookChapter)
        .options(defer(DBAudiobookChapter.raw_text), defer(DBAudiobookChapter.clean_text))
        .filter(DBAudiobookChapter.project_id == project_id)
        .order_by(DBAudiobookChapter.chapter_index)
        .all()
    )
    realtime_factor = _realtime_factor(db, chapters)
    settings = _load_settings(project)
    chunk_rows: dict[str, list[tuple]] = {}
    if chapters:
        for chapter_id, *values in db.query(
            DBAudiobookChunk.chapter_id,
            DBAudiobookChunk.status,
            DBAudiobookChunk.temperature,
            DBAudiobookChunk.temperature_used,
            DBAudiobookChunk.wer,
        ).filter(DBAudiobookChunk.chapter_id.in_([c.id for c in chapters])):
            chunk_rows.setdefault(chapter_id, []).append(tuple(values))
    summaries = [
        AudiobookChapterSummary(
            **_chapter_summary_fields(
                c,
                realtime_factor,
                changes=_json_list(c.changes),
                warnings=_json_list(c.warnings),
                chunk_stats=_chunk_stats(chunk_rows.get(c.id, []), settings),
            )
        )
        for c in chapters
    ]

    current_chapter_id = next((c.id for c in chapters if c.status == "running"), None)
    included = [c for c in chapters if c.include]
    profile_name = _profile_names(db, {project.profile_id}).get(project.profile_id) if project.profile_id else None

    return AudiobookProjectDetail(
        id=project.id,
        name=project.name,
        profile_id=project.profile_id,
        profile_name=profile_name,
        status=project.status,
        chapters_total=len(included),
        chapters_done=sum(1 for c in included if c.status == "completed"),
        created_at=project.created_at,
        updated_at=project.updated_at,
        ref_sample_id=project.ref_sample_id,
        engine=project.engine,
        model_size=project.model_size,
        language=project.language,
        seed=project.seed,
        settings=settings,
        source_filename=project.source_filename,
        chapters=summaries,
        current_chapter_id=current_chapter_id,
        current_chunk_index=_current_chunk.get(current_chapter_id) if current_chapter_id else None,
        realtime_factor=realtime_factor,
        import_warnings=[str(w) for w in _json_list(project.import_warnings)],
    )


def get_chapter_detail(chapter_id: str, db: Session) -> AudiobookChapterDetail:
    """Full chapter view: texts, change log, warnings and chunks."""
    chapter = _get_chapter(db, chapter_id)
    project = _get_project(db, chapter.project_id)
    settings = _load_settings(project)
    chunks = _chapter_chunks(db, chapter_id)
    if not _is_generating(chapter) and _backfill_temperature_presets(chunks, settings):
        db.commit()  # pre-v2 chapter: the equalizer shows its presets before generation
    siblings = db.query(DBAudiobookChapter).filter(DBAudiobookChapter.project_id == project.id).all()
    changes = _json_list(chapter.changes)
    warnings = _json_list(chapter.warnings)
    stats = _chunk_stats([(c.status, c.temperature, c.temperature_used, c.wer) for c in chunks], settings)
    fields = _chapter_summary_fields(
        chapter,
        _realtime_factor(db, siblings),
        changes=changes,
        warnings=warnings,
        chunk_stats=stats,
    )

    change_models = []
    for change in changes:
        if not isinstance(change, dict):
            continue
        change_models.append(
            AudiobookChange(
                rule=str(change.get("rule", "")),
                before=str(change.get("before", "")),
                after=str(change.get("after", "")),
                paragraph=int(change.get("paragraph", 0) or 0),
            )
        )

    return AudiobookChapterDetail(
        **fields,
        raw_text=chapter.raw_text or "",
        clean_text=chapter.clean_text or "",
        changes=change_models,
        warnings=[str(w) for w in warnings],
        chunks=[
            _chunk_response(c, project.seed, settings, boundary=_chunk_boundary(chunks, i))
            for i, c in enumerate(chunks)
        ],
    )


def _blank_to_none(value):
    if isinstance(value, str):
        return value.strip() or None
    return value


def _is_generating(chapter: DBAudiobookChapter) -> bool:
    """Queued, running, or paused with its last chunk still in flight."""
    return chapter.status in ACTIVE_CHAPTER_STATUSES or chapter.id in _running_chapter_jobs


def _has_active_chapters(db: Session, project_id: str) -> bool:
    rows = (
        db.query(DBAudiobookChapter.id, DBAudiobookChapter.status)
        .filter(DBAudiobookChapter.project_id == project_id)
        .all()
    )
    return any(status in ACTIVE_CHAPTER_STATUSES or chapter_id in _running_chapter_jobs for chapter_id, status in rows)


def _reset_partial_chapters(db: Session, project_id: str) -> None:
    """Drop the audio of chapters generated part-way, so resuming cannot switch voices mid-chapter.

    Completed chapters are whole and keep their audio.
    """
    chapters = (
        db.query(DBAudiobookChapter)
        .filter(
            DBAudiobookChapter.project_id == project_id,
            DBAudiobookChapter.status != "completed",
            DBAudiobookChapter.chunks_done > 0,
        )
        .all()
    )
    for chapter in chapters:
        _delete_chapter_files(db, chapter)
        db.query(DBAudiobookChunk).filter(DBAudiobookChunk.chapter_id == chapter.id).update(
            {
                "status": "pending",
                "attempts": 0,
                "audio_path": None,
                "duration": None,
                "error": None,
                "temperature_used": None,
                "wer": None,
                "transcript": None,
                "stutter_cuts": None,
                "offset_seconds": None,
            },
            synchronize_session=False,
        )
        chapter.chunks_done = 0
        chapter.status = "pending"
        chapter.output_path = None
        chapter.duration = None
        chapter.error = None
        chapter.started_at = None
        chapter.finished_at = None
        chapter.gen_seconds = 0.0
    db.flush()


def update_project(project_id: str, data: AudiobookProjectUpdate, db: Session) -> AudiobookProjectDetail:
    """Apply a partial project update.

    When text settings change, every not-started chapter (no finished chunks,
    not queued/running) is re-sanitized from its source text and replanned;
    when only chunking/gap settings change, those chapters are replanned from
    their current clean text so manual script edits survive. Changing the
    voice, reference sample, engine, model size or language drops the audio of
    chapters generated part-way (completed chapters keep theirs), so a resumed
    chapter never switches voice in the middle.

    Raises:
        AudiobookNotFoundError: Unknown project.
        AudiobookConflictError: Voice settings changed while chapters are generating.
        ValueError: Invalid profile, sample or settings.
    """
    project = _get_project(db, project_id)
    fields = data.model_fields_set

    def changed(field: str) -> bool:
        value = getattr(data, field)
        return field in fields and value is not None and _blank_to_none(value) != getattr(project, field)

    voice_switched = any(changed(f) for f in ("profile_id", "ref_sample_id", "engine", "model_size", "language"))
    if (voice_switched or changed("seed")) and _has_active_chapters(db, project_id):
        raise AudiobookConflictError("Pause generation before changing the voice, engine, language or seed")

    if "name" in fields and data.name is not None:
        name = data.name.strip()
        if not name:
            raise ValueError("Project name cannot be empty")
        project.name = name

    if "profile_id" in fields and data.profile_id is not None:
        new_profile_id = data.profile_id.strip() or None
        if new_profile_id and db.query(DBVoiceProfile).filter_by(id=new_profile_id).first() is None:
            raise ValueError(f"Profile not found: {new_profile_id}")
        if new_profile_id != project.profile_id:
            project.ref_sample_id = None
        project.profile_id = new_profile_id

    if "ref_sample_id" in fields and data.ref_sample_id is not None:
        sample_id = data.ref_sample_id.strip() or None
        if sample_id:
            sample = db.query(DBProfileSample).filter_by(id=sample_id).first()
            if sample is None or sample.profile_id != project.profile_id:
                raise ValueError("Reference sample must belong to the selected profile")
        project.ref_sample_id = sample_id

    if data.engine is not None:
        project.engine = data.engine
    if data.model_size is not None:
        project.model_size = data.model_size
    if data.language is not None:
        project.language = data.language
    if data.seed is not None:
        project.seed = data.seed

    old_settings = new_settings = None
    if data.settings is not None:
        old_settings = _load_settings(project)
        merged = {**old_settings.model_dump(), **data.settings}
        try:
            new_settings = AudiobookSettings.model_validate(merged)
        except ValidationError as e:
            raise ValueError(f"Invalid settings: {e}") from e

    # Only after every validation above: this deletes files.
    if voice_switched:
        _reset_partial_chapters(db, project.id)

    if new_settings is not None:
        project.settings = json.dumps(new_settings.model_dump())

        text_changed = any(getattr(old_settings, k) != getattr(new_settings, k) for k in TEXT_SETTING_KEYS)
        plan_changed = any(getattr(old_settings, k) != getattr(new_settings, k) for k in PLAN_SETTING_KEYS)
        if text_changed or plan_changed:
            _replan_untouched_chapters(db, project.id, new_settings, resanitize=text_changed)
        if any(getattr(old_settings, k) != getattr(new_settings, k) for k in TEMPERATURE_SETTING_KEYS):
            # Every chapter, generated ones included (their unlocked chunks may become dirty).
            db.flush()
            _rerun_temperature_pass(db, project.id, new_settings)

    project.updated_at = _now()
    _refresh_project_status(db, project.id)
    db.commit()
    return get_project_detail(project.id, db)


def _replan_untouched_chapters(
    db: Session,
    project_id: str,
    settings: AudiobookSettings,
    *,
    resanitize: bool,
) -> None:
    chapters = (
        db.query(DBAudiobookChapter)
        .filter(
            DBAudiobookChapter.project_id == project_id,
            DBAudiobookChapter.status.not_in(ACTIVE_CHAPTER_STATUSES),
            DBAudiobookChapter.chunks_done == 0,
        )
        .all()
    )
    for chapter in chapters:
        if chapter.id in _running_chapter_jobs:
            continue  # paused, but its last chunk is still being generated
        if resanitize:
            paragraphs = [p for p in (chapter.raw_text or "").split("\n\n") if p.strip()]
            clean_text, changes, warnings, plans = _sanitize(paragraphs, settings)
            chapter.clean_text = clean_text
            chapter.changes = json.dumps(changes)
            chapter.warnings = json.dumps(warnings)
        else:
            plans = _plan_clean_text(chapter.clean_text or "", settings)
        _delete_chapter_files(db, chapter)
        _replace_chunks(db, chapter, plans, settings)


def _rerun_temperature_pass(db: Session, project_id: str, settings: AudiobookSettings) -> None:
    """Re-run the expressiveness pass for the unlocked chunks of every chapter (caller commits)."""
    chapter_ids = [
        cid for (cid,) in db.query(DBAudiobookChapter.id).filter(DBAudiobookChapter.project_id == project_id)
    ]
    if not chapter_ids:
        return
    by_chapter: dict[str, list[DBAudiobookChunk]] = {}
    for chunk in db.query(DBAudiobookChunk).filter(DBAudiobookChunk.chapter_id.in_(chapter_ids)):
        by_chapter.setdefault(chunk.chapter_id, []).append(chunk)
    for chunks in by_chapter.values():
        _apply_temperature_pass(chunks, settings)


def reorder_chapters(project_id: str, chapter_ids: list[str], db: Session) -> AudiobookProjectDetail:
    """Set the book order. ``chapter_ids`` must list every chapter of the project exactly once."""
    project = _get_project(db, project_id)
    chapters = db.query(DBAudiobookChapter).filter(DBAudiobookChapter.project_id == project.id).all()
    by_id = {c.id: c for c in chapters}
    if len(chapter_ids) != len(set(chapter_ids)) or set(chapter_ids) != set(by_id):
        raise ValueError("chapter_ids must contain every chapter of the project exactly once")
    for index, chapter_id in enumerate(chapter_ids):
        by_id[chapter_id].chapter_index = index
    project.updated_at = _now()
    db.commit()
    return get_project_detail(project.id, db)


def update_chapter(
    chapter_id: str,
    db: Session,
    *,
    title: str | None = None,
    include: bool | None = None,
) -> AudiobookChapterDetail:
    """Rename a chapter or toggle whether it is part of the book."""
    chapter = _get_chapter(db, chapter_id)
    if title is not None:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Chapter title cannot be empty")
        chapter.title = cleaned
    if include is not None:
        chapter.include = include
    _refresh_project_status(db, chapter.project_id)
    db.commit()
    return get_chapter_detail(chapter.id, db)


def update_chapter_text(chapter_id: str, clean_text: str, db: Session) -> AudiobookChapterDetail:
    """Replace a chapter's clean script, replan its chunks and drop its audio.

    Raises:
        AudiobookConflictError: The chapter is queued or running.
        ValueError: The text yields no chunks.
    """
    chapter = _get_chapter(db, chapter_id)
    if _is_generating(chapter):
        raise AudiobookConflictError("Pause this chapter before editing its script")
    project = _get_project(db, chapter.project_id)
    normalized = clean_text.replace("\r\n", "\n").strip()
    plans = _plan_clean_text(normalized, _load_settings(project))
    if not plans:
        raise ValueError("The script is empty after parsing")

    _delete_chapter_files(db, chapter)
    chapter.clean_text = normalized
    _replace_chunks(db, chapter, plans, _load_settings(project))
    _refresh_project_status(db, project.id)
    db.commit()
    return get_chapter_detail(chapter.id, db)


def set_chunk_temperatures(chapter_id: str, items: list, db: Session) -> AudiobookChapterDetail:
    """Apply equalizer edits: a value locks the chunk at it, ``None`` unlocks it back to the auto preset.

    Only the settings change; a finished chunk whose temperature now differs from its take's becomes
    dirty (see ``regenerate_dirty``).

    Args:
        items: Objects with ``chunk_id`` and ``temperature`` (``AudiobookTemperatureItem``).

    Raises:
        AudiobookNotFoundError: Unknown chapter, or a chunk that is not part of it.
    """
    chapter = _get_chapter(db, chapter_id)
    settings = _load_settings(_get_project(db, chapter.project_id))
    chunks = _chapter_chunks(db, chapter.id)
    by_id = {c.id: c for c in chunks}
    for item in items:
        if item.chunk_id not in by_id:
            raise AudiobookNotFoundError(f"Chunk not found in this chapter: {item.chunk_id}")

    unlocked: set[str] = set()
    for item in items:
        chunk = by_id[item.chunk_id]
        if item.temperature is None:
            chunk.temperature_locked = False
            unlocked.add(chunk.id)
        else:
            chunk.temperature_locked = True
            chunk.temperature = round(float(item.temperature), 3)
    if unlocked:
        _apply_temperature_pass(chunks, settings, only_ids=unlocked)
    db.commit()
    return get_chapter_detail(chapter.id, db)


def apply_auto_temperatures(chapter_id: str, db: Session) -> AudiobookChapterDetail:
    """Re-run the expressiveness pass for a chapter's unlocked chunks."""
    chapter = _get_chapter(db, chapter_id)
    settings = _load_settings(_get_project(db, chapter.project_id))
    _apply_temperature_pass(_chapter_chunks(db, chapter.id), settings)
    db.commit()
    return get_chapter_detail(chapter.id, db)


def regenerate_dirty(chapter_id: str, db: Session) -> AudiobookChapterDetail:
    """Queue regeneration of the chunks whose take used a different temperature, then a restitch.

    Dirty chunks go back to ``pending`` (their seed is kept, so only the temperature changes) and
    keep their old wav until the new take replaces it. The chapter is queued as an ordinary
    chapter job, which generates every unfinished chunk and stitches. Nothing happens when no
    chunk is dirty.

    Raises:
        AudiobookConflictError: The chapter is queued or running.
        ValueError: No voice profile selected.
    """
    chapter = _get_chapter(db, chapter_id)
    if _is_generating(chapter):
        raise AudiobookConflictError("Chapter is generating")
    project = _get_project(db, chapter.project_id)
    if not project.profile_id or db.query(DBVoiceProfile).filter_by(id=project.profile_id).first() is None:
        raise ValueError("Select a voice profile before regenerating")
    settings = _load_settings(project)
    dirty = [
        c for c in _chapter_chunks(db, chapter.id) if _is_dirty(c.status, c.temperature, c.temperature_used, settings)
    ]
    if not dirty:
        return get_chapter_detail(chapter.id, db)

    for chunk in dirty:
        chunk.status = "pending"
        chunk.attempts = 0
        chunk.error = None
    db.flush()
    chapter.chunks_done = _count_done(db, chapter.id)
    chapter.status = "queued"
    chapter.error = None
    _cancelled_chapters.discard(chapter.id)
    _refresh_project_status(db, project.id)
    db.commit()

    task_queue.enqueue_generation(_chapter_job_id(chapter.id), run_chapter(chapter.id))
    return get_chapter_detail(chapter.id, db)


def start(project_id: str, chapter_ids: list[str] | None, db: Session) -> AudiobookProjectDetail:
    """Queue chapters for generation, one queue job per chapter.

    Each chapter is its own ``task_queue`` job, so ordinary generations can
    interleave between chapters. Already finished chunks are kept: starting a
    paused, interrupted or failed chapter resumes it.

    Args:
        project_id: Project to start.
        chapter_ids: Specific chapters; ``None`` means every included chapter that is not completed.
        db: Request session.

    Raises:
        AudiobookNotFoundError: Unknown project or chapter.
        ValueError: No voice profile selected.
    """
    project = _get_project(db, project_id)
    if not project.profile_id or db.query(DBVoiceProfile).filter_by(id=project.profile_id).first() is None:
        raise ValueError("Select a voice profile before starting generation")

    chapters = (
        db.query(DBAudiobookChapter)
        .filter(DBAudiobookChapter.project_id == project.id)
        .order_by(DBAudiobookChapter.chapter_index)
        .all()
    )
    if chapter_ids is not None:
        known = {c.id for c in chapters}
        missing = [cid for cid in chapter_ids if cid not in known]
        if missing:
            raise AudiobookNotFoundError(f"Chapter not found: {missing[0]}")
        wanted = set(chapter_ids)
        targets = [c for c in chapters if c.id in wanted]
    else:
        targets = [c for c in chapters if c.include and c.status != "completed"]

    to_enqueue = []
    for chapter in targets:
        if chapter.status in ACTIVE_CHAPTER_STATUSES or not chapter.chunks_total:
            continue
        chapter.error = None
        _cancelled_chapters.discard(chapter.id)
        if chapter.id in _running_chapter_jobs:
            # Paused while a chunk was in flight and the job has not exited
            # yet: with the stop flag cleared it simply carries on.
            chapter.status = "running"
            continue
        chapter.status = "queued"
        to_enqueue.append(chapter.id)

    _refresh_project_status(db, project.id)
    db.commit()

    # Commit before enqueueing: the worker's own session must see "queued".
    for chapter_id in to_enqueue:
        task_queue.enqueue_generation(_chapter_job_id(chapter_id), run_chapter(chapter_id))

    return get_project_detail(project.id, db)


def start_chapter(chapter_id: str, db: Session) -> AudiobookChapterDetail:
    """Queue (or resume) a single chapter."""
    chapter = _get_chapter(db, chapter_id)
    start(chapter.project_id, [chapter.id], db)
    db.expire_all()
    return get_chapter_detail(chapter_id, db)


def cancel(project_id: str, db: Session) -> AudiobookProjectDetail:
    """Stop a project's generation: running chapters pause, queued ones are unqueued.

    An unqueued chapter becomes ``paused`` when it has finished chunks, else ``pending``.

    Chunks already generated are kept, so starting again resumes. A running
    chapter's job is only flagged, not cancelled: the chunk in flight
    finishes and is saved, then the job exits before the next chunk. The
    engine call runs in a thread that task cancellation cannot stop, so
    cancelling would let the queue start another inference on the same model
    while that thread is still busy.
    """
    project = _get_project(db, project_id)
    chapters = db.query(DBAudiobookChapter).filter(DBAudiobookChapter.project_id == project.id).all()
    for chapter in chapters:
        if chapter.status == "queued":
            _cancelled_chapters.add(chapter.id)
            task_queue.cancel_generation(_chapter_job_id(chapter.id))
            chapter.status = "paused" if chapter.chunks_done else "pending"
        elif chapter.status == "running":
            _cancelled_chapters.add(chapter.id)
            chapter.status = "paused"
    _refresh_project_status(db, project.id)
    db.commit()
    return get_project_detail(project.id, db)


def delete_project(project_id: str, db: Session) -> None:
    """Stop a project's jobs and delete its rows; then call ``delete_project_files``.

    Queued jobs are dropped. A job that is generating is only flagged (see
    ``cancel``): it finds its rows gone, discards its last chunk and removes
    whatever it wrote when it exits. Runs on the event loop (it touches the
    task queue); the slow file removal is split out so it can run in a thread.
    """
    project = _get_project(db, project_id)
    chapters = db.query(DBAudiobookChapter).filter(DBAudiobookChapter.project_id == project.id).all()
    chapter_ids = [c.id for c in chapters]
    for chapter_id in chapter_ids:
        _cancelled_chapters.add(chapter_id)
        if chapter_id not in _running_chapter_jobs:
            task_queue.cancel_generation(_chapter_job_id(chapter_id))
    if chapter_ids:
        chunk_ids = [
            cid
            for (cid,) in db.query(DBAudiobookChunk.id).filter(DBAudiobookChunk.chapter_id.in_(chapter_ids))
        ]
        for chunk_id in chunk_ids:
            if chunk_id not in _running_chunk_jobs:
                task_queue.cancel_generation(_chunk_job_id(chunk_id))
                waiter = _chunk_waiters.get(chunk_id)
                if waiter is not None and not waiter.done():
                    waiter.set_result(None)
        db.query(DBAudiobookChunk).filter(DBAudiobookChunk.chapter_id.in_(chapter_ids)).delete(
            synchronize_session=False
        )
        db.query(DBAudiobookChapter).filter(DBAudiobookChapter.id.in_(chapter_ids)).delete(synchronize_session=False)
    db.delete(project)
    db.commit()


def delete_project_files(project_id: str) -> None:
    """Remove a project's audio directory (blocking; run it in a thread)."""
    project_dir = _resolve_under_audiobooks(config.get_audiobooks_dir() / project_id)
    if project_dir is not None and project_dir.is_dir():
        shutil.rmtree(project_dir, ignore_errors=True)


def _remove_files_if_project_deleted(project_id: str) -> None:
    """After a job exits: a project deleted while the job was generating leaves its last files behind."""
    try:
        with _session_scope() as db:
            exists = db.query(DBAudiobookProject.id).filter(DBAudiobookProject.id == project_id).first() is not None
        if not exists:
            delete_project_files(project_id)
    except Exception:
        logger.exception("Could not clean up files of deleted audiobook project %s", project_id)


def sweep_interrupted_jobs(db: Session) -> tuple[int, int]:
    """Startup cleanup: jobs live in the in-memory queue, so active rows are leftovers.

    Chapters that were queued or running become ``interrupted`` (resumable,
    finished chunks kept); their projects become ``paused``.

    Returns:
        Tuple of (chapters swept, projects swept). The caller commits.
    """
    chapters = (
        db.query(DBAudiobookChapter)
        .filter(DBAudiobookChapter.status.in_(ACTIVE_CHAPTER_STATUSES))
        .update({"status": "interrupted"}, synchronize_session=False)
    )
    projects = (
        db.query(DBAudiobookProject)
        .filter(DBAudiobookProject.status.in_(("running", "queued")))
        .update({"status": "paused"}, synchronize_session=False)
    )
    return chapters, projects


def get_chapter_audio_path(chapter_id: str, audio_format: str, db: Session) -> Path:
    """Stitched chapter file (``wav`` or ``mp3``).

    Raises:
        AudiobookNotFoundError: Unknown chapter or no audio in that format.
    """
    chapter = _get_chapter(db, chapter_id)
    wav = config.resolve_storage_path(chapter.output_path) if chapter.output_path else None
    if wav is None:
        raise AudiobookNotFoundError("Chapter has no audio yet")
    path = wav.with_suffix(".mp3") if audio_format == "mp3" else wav
    if not path.is_file():
        raise AudiobookNotFoundError(f"Chapter {audio_format} file not found")
    return path


def get_chunk_audio_path(chunk_id: str, db: Session) -> Path:
    """Generated wav of one chunk.

    Raises:
        AudiobookNotFoundError: Unknown chunk or no audio yet.
    """
    chunk = _get_chunk(db, chunk_id)
    path = config.resolve_storage_path(chunk.audio_path) if chunk.audio_path else None
    if path is None or not path.is_file():
        raise AudiobookNotFoundError("Chunk has no audio yet")
    return path


def prepare_export(project_id: str, db: Session) -> tuple[list[tuple[Path, str]], str]:
    """Collect finished chapter files for the export zip.

    Returns:
        Tuple of ([(source path, name inside zip)], download filename).

    Raises:
        AudiobookNotFoundError: Unknown project.
        ValueError: No chapter has finished audio yet.
    """
    project = _get_project(db, project_id)
    settings = _load_settings(project)
    chapters = (
        db.query(DBAudiobookChapter)
        .options(defer(DBAudiobookChapter.raw_text), defer(DBAudiobookChapter.clean_text))
        .filter(DBAudiobookChapter.project_id == project.id, DBAudiobookChapter.status == "completed")
        .order_by(DBAudiobookChapter.chapter_index)
        .all()
    )
    entries: list[tuple[Path, str]] = []
    for chapter in chapters:
        wav = config.resolve_storage_path(chapter.output_path) if chapter.output_path else None
        if wav is None or not wav.is_file():
            continue
        base = f"{chapter.chapter_index + 1:02d} - {_safe_filename(chapter.title)}"
        mp3 = wav.with_suffix(".mp3")
        has_mp3 = mp3.is_file()
        if settings.output_format in ("wav", "both") or not has_mp3:
            entries.append((wav, f"{base}.wav"))
        if settings.output_format in ("mp3", "both") and has_mp3:
            entries.append((mp3, f"{base}.mp3"))
    if not entries:
        raise ValueError("No finished chapters to export yet")
    return entries, f"{_safe_filename(project.name) or 'Audiobook'}.zip"


def write_export_zip(entries: list[tuple[Path, str]]) -> Path:
    """Write the export zip to a temp file (stored, audio does not compress) and return its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for source, arcname in entries:
                zf.write(source, arcname=arcname)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _resolve_backend(engine: str):
    from ..backends import get_tts_backend_for_engine

    return get_tts_backend_for_engine(engine)


async def _load_model(engine: str, model_size: str) -> None:
    from ..backends import load_engine_model

    await load_engine_model(engine, model_size)


def _release_memory(tts_backend) -> None:
    try:
        from .generation import release_generation_memory

        release_generation_memory(tts_backend)
    except Exception as e:
        logger.debug("audiobook memory cleanup failed: %s", e)


async def _build_voice_prompt(tts_backend, ctx: _JobContext):
    """Voice prompt built once per job: the chosen reference sample, else the profile default."""
    if ctx.ref_sample_id:
        with _session_scope() as db:
            sample = db.query(DBProfileSample).filter_by(id=ctx.ref_sample_id).first()
            if sample is None:
                raise ValueError("The selected reference sample no longer exists")
            sample_path = config.resolve_storage_path(sample.audio_path)
            reference_text = sample.reference_text
        if sample_path is None or not sample_path.is_file():
            raise ValueError("Reference sample audio file is missing")
        voice_prompt, _was_cached = await tts_backend.create_voice_prompt(
            str(sample_path),
            reference_text,
            use_cache=True,
        )
        return voice_prompt

    from . import profiles

    db = _open_session()
    try:
        return await profiles.create_voice_prompt_for_profile(
            ctx.profile_id,
            db,
            use_cache=True,
            engine=ctx.engine,
        )
    finally:
        db.close()


def _gen_kwargs(
    settings: AudiobookSettings,
    max_new_tokens: int | None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Engine sampling kwargs; ``temperature`` (the chunk's effective one) overrides the project's."""
    kwargs: dict[str, Any] = {}
    for key in SAMPLING_SETTING_KEYS:
        value = getattr(settings, key)
        if value is not None:
            kwargs[key] = value
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    if max_new_tokens:
        kwargs["max_new_tokens"] = int(max_new_tokens)
    return kwargs


async def _synthesize(tts_backend, text: str, voice_prompt, *, language: str, seed: int, gen_kwargs: dict):
    if getattr(tts_backend, "supports_gen_kwargs", False):
        return await tts_backend.generate(text, voice_prompt, language=language, seed=seed, gen_kwargs=gen_kwargs)
    return await tts_backend.generate(text, voice_prompt, language=language, seed=seed)


def _to_mono_float(audio, sample_rate: int) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim > 1:
        # Channels are the short axis whichever way the engine laid them out.
        data = data.mean(axis=0 if data.shape[0] < data.shape[1] else 1)
    data = data.reshape(-1)
    if sample_rate != SAMPLE_RATE and data.size:
        import librosa  # lazy: heavy import

        data = librosa.resample(data, orig_sr=sample_rate, target_sr=SAMPLE_RATE).astype(np.float32)
    return data


def _postprocess(
    audio,
    sample_rate: int,
    est_seconds: float,
    validate_duration: bool,
) -> tuple[np.ndarray | None, str | None]:
    """Validate one generated chunk and trim its edges.

    Returns:
        (trimmed audio, None) when accepted, else (None, reason).
    """
    data = _to_mono_float(audio, sample_rate)
    if data.size == 0:
        return None, "Engine returned no audio"
    if not np.all(np.isfinite(data)):
        return None, "Engine returned invalid samples"
    if has_tts_runaway(data, SAMPLE_RATE):
        return None, "Runaway output detected (speech resumed after a long silence)"

    trimmed = trim_tts_output(
        data,
        SAMPLE_RATE,
        min_silence_ms=CHUNK_TAIL_MS,
        max_internal_silence_ms=None,
    )
    duration = len(trimmed) / SAMPLE_RATE
    if duration <= 0:
        return None, "Chunk is silent"
    if validate_duration and est_seconds > 0:
        low = est_seconds * MIN_DURATION_RATIO
        high = est_seconds * MAX_DURATION_RATIO + DURATION_SLACK_SECONDS
        if not low <= duration <= high:
            return None, f"Duration {duration:.1f}s outside the expected {low:.1f}-{high:.1f}s"
    return trimmed.astype(np.float32, copy=False), None


def _raise_if_cancelled(chapter_id: str) -> None:
    if chapter_id in _cancelled_chapters:
        raise _ChapterCancelled(chapter_id)


def _store_chunk_audio(
    ctx: _JobContext,
    item: _ChunkWork,
    audio: np.ndarray,
    *,
    attempts: int,
    gen_seconds: float,
    seed: int | None = None,
    analysis: _TakeAnalysis | None = None,
    note: str | None = None,
) -> None:
    """Save a chunk's wav and mark it done.

    Args:
        seed: The seed that produced this take when it differs from the
            chunk's own (a retry), so the stored seed reproduces it.
        analysis: Whisper check of this take (None when not verified):
            its WER, transcript and stutter cut points are stored with it.
        note: Kept in ``error`` on a done chunk (e.g. best take kept despite a high WER).
    """
    path = ctx.chapter_dir / f"chunk_{item.chunk_index + 1:04d}.wav"
    save_audio(audio, str(path), SAMPLE_RATE)
    with _session_scope() as db:
        chunk = db.query(DBAudiobookChunk).filter_by(id=item.id).first()
        chapter = db.query(DBAudiobookChapter).filter_by(id=ctx.chapter_id).first()
        if chunk is None or chapter is None:
            # Replanned or deleted while this chunk was generating.
            path.unlink(missing_ok=True)
            return
        chunk.status = "done"
        chunk.attempts = attempts
        if seed is not None:
            chunk.seed = seed
        chunk.audio_path = config.to_storage_path(path)
        chunk.duration = len(audio) / SAMPLE_RATE
        chunk.error = note
        chunk.temperature_used = item.temperature if item.temperature is not None else DEFAULT_MODEL_TEMPERATURE
        chunk.wer = analysis.wer if analysis is not None else None
        chunk.transcript = analysis.transcript if analysis is not None else None
        chunk.stutter_cuts = json.dumps(analysis.cuts) if analysis is not None and analysis.cuts is not None else None
        db.flush()
        chapter.chunks_done = _count_done(db, chapter.id)
        chapter.gen_seconds = (chapter.gen_seconds or 0.0) + gen_seconds


def _record_failed_attempt(
    ctx: _JobContext,
    item: _ChunkWork,
    *,
    attempts: int,
    error: str,
    gen_seconds: float,
) -> None:
    with _session_scope() as db:
        chunk = db.query(DBAudiobookChunk).filter_by(id=item.id).first()
        chapter = db.query(DBAudiobookChapter).filter_by(id=ctx.chapter_id).first()
        if chunk is not None:
            chunk.attempts = attempts
            chunk.error = error
        if chapter is not None:
            chapter.gen_seconds = (chapter.gen_seconds or 0.0) + gen_seconds


def _mark_chunk_failed(ctx: _JobContext, item: _ChunkWork, error: str) -> None:
    with _session_scope() as db:
        chunk = db.query(DBAudiobookChunk).filter_by(id=item.id).first()
        if chunk is not None:
            chunk.status = "failed"
            chunk.error = error
            db.flush()
            chapter = db.query(DBAudiobookChapter).filter_by(id=ctx.chapter_id).first()
            if chapter is not None:
                chapter.chunks_done = _count_done(db, chapter.id)


async def _generate_chunk(
    tts_backend,
    voice_prompt,
    ctx: _JobContext,
    item: _ChunkWork,
    *,
    first_attempt: int = 0,
    last_error: str | None = None,
    check_cancel: bool = True,
    best: _BestTake | None = None,
) -> bool:
    """Generate one chunk with seeded retries; persist it on success.

    A take that passes validation is checked with Whisper when ``verify_with_whisper`` is on; a
    word error rate above ``max_wer`` rejects it like any other failure. When every attempt was
    rejected and some only for their WER, the lowest-WER take is kept with a note in ``error``.

    Returns:
        True when the chunk was stored, False when every attempt failed (chunk marked failed).
    """
    settings = ctx.settings
    for attempt in range(first_attempt, settings.max_retries + 1):
        if check_cancel:
            _raise_if_cancelled(ctx.chapter_id)
        seed = (item.seed + RETRY_SEED_STEP * attempt) % (MAX_SEED + 1)
        started = time.perf_counter()
        processed = None
        analysis = None
        try:
            audio, sample_rate = await _synthesize(
                tts_backend,
                item.text,
                voice_prompt,
                language=ctx.language,
                seed=seed,
                gen_kwargs=_gen_kwargs(settings, item.max_new_tokens, item.temperature),
            )
            processed, error = await asyncio.to_thread(
                _postprocess, audio, sample_rate, item.est_seconds, settings.validate_duration
            )
            if processed is not None:
                processed, error, analysis, best = await _verify_take(ctx, item, processed, seed, best)
        except Exception as e:
            logger.warning("Audiobook chunk %s attempt %d raised: %s", item.id, attempt + 1, e)
            error = f"{type(e).__name__}: {e}"
        elapsed = time.perf_counter() - started

        if processed is not None:
            _store_chunk_audio(
                ctx,
                item,
                processed,
                attempts=attempt + 1,
                gen_seconds=elapsed,
                seed=seed if seed != item.seed else None,
                analysis=analysis,
            )
            return True

        last_error = error
        logger.info("Audiobook chunk %d rejected (attempt %d): %s", item.chunk_index + 1, attempt + 1, error)
        _record_failed_attempt(ctx, item, attempts=attempt + 1, error=error or "Unknown error", gen_seconds=elapsed)

    attempts = max(settings.max_retries + 1, first_attempt)
    if best is not None:
        # Every take failed the Whisper check; keep the best one rather than failing the chapter
        # (Whisper also mishears names and terms, and a stutter without a pause is still correct).
        logger.info("Audiobook chunk %d: keeping best take (%s)", item.chunk_index + 1, best.reason)
        _store_chunk_audio(
            ctx,
            item,
            best.audio,
            attempts=attempts,
            gen_seconds=0.0,
            seed=best.seed if best.seed != item.seed else None,
            analysis=best.analysis,
            note=f"Kept best of {attempts} take(s): {best.reason}",
        )
        return True
    _mark_chunk_failed(ctx, item, f"Failed after {attempts} attempt(s): {last_error or 'unknown error'}")
    return False


async def _verify_take(
    ctx: _JobContext,
    item: _ChunkWork,
    processed: np.ndarray,
    seed: int,
    best: _BestTake | None,
) -> tuple[np.ndarray | None, str | None, _TakeAnalysis | None, _BestTake | None]:
    """Whisper check of an accepted take: (take or None, rejection reason, analysis, best rejected take).

    A take is rejected when its WER is above ``max_wer``, or (with stutter pauses on) when a
    stutter has no clean break to put the pause in: a new seed usually renders it with one.
    """
    settings = ctx.settings
    if not settings.verify_with_whisper:
        return processed, None, None, best
    analysis = await _analyse_take(processed, item.text, ctx.language)
    if analysis is None:
        return processed, None, analysis, best
    if analysis.wer is not None and analysis.wer > settings.max_wer:
        # Too far from the script: the stutter search had nothing reliable to anchor on either.
        reason = f"Whisper WER {analysis.wer:.0%} > {settings.max_wer:.0%}"
    elif settings.stutter_pause_ms > 0 and analysis.stutter_misses:
        reason = f"{analysis.stutter_misses} stutter(s) without a clean break for the pause"
    else:
        return processed, None, analysis, best
    if best is None or _take_rank(analysis, settings) < _take_rank(best.analysis, settings):
        best = _BestTake(audio=processed, analysis=analysis, seed=seed, reason=reason)
    return None, reason, analysis, best


def _take_rank(analysis: _TakeAnalysis, settings: AudiobookSettings) -> tuple:
    """Sort key among rejected takes: a WER failure is worst (then lowest WER wins); among takes
    that pass WER, fewer stutters without a break, then lower WER."""
    wer = analysis.wer if analysis.wer is not None else 0.0
    if wer > settings.max_wer:
        return (True, 0, wer)
    return (False, analysis.stutter_misses if settings.stutter_pause_ms > 0 else 0, wer)


async def _analyse_take(audio: np.ndarray, text: str, language: str | None) -> _TakeAnalysis | None:
    """Transcribe a take with word timestamps; WER against its text and its stutter cut points.

    Returns None when the verification model is unavailable or fails (verification is skipped).
    Whisper (and the stutter break search, which transcribes short clips) runs in worker threads.
    """
    from ..utils.script_text import find_stutters, word_error_rate

    try:
        with _using_qa():
            transcript = await asyncio.to_thread(qa.transcribe_words, audio, SAMPLE_RATE, language)
    except qa.WhisperUnavailableError:
        return None
    except Exception as e:
        logger.warning("Audiobook take verification failed, skipping it: %s", e)
        return None
    wer = None if (language or "").lower() in NO_WER_LANGUAGES else round(word_error_rate(text, transcript.text), 4)
    stutters = find_stutters(text)
    cuts: list[int] | None = []
    misses = 0
    if stutters:
        try:
            with _using_qa():
                cuts, warnings = await asyncio.to_thread(
                    qa.stutter_cut_points,
                    transcript,
                    stutters,
                    SAMPLE_RATE,
                    text=text,
                    audio=audio,
                    transcribe=functools.partial(qa.transcribe_words, language=language),
                )
            # Only a stutter without a clean break is worth a new take; a corrected word Whisper
            # never matches (a name, a numeral) would fail the same way on every seed.
            misses = sum(audiobook_qa.NO_BREAK_WARNING in warning for warning in warnings)
            for warning in warnings:
                logger.debug("Audiobook stutter alignment: %s", warning)
        except Exception as e:
            # The take itself checked out. Leave its cuts unknown (stored as NULL) so the next
            # stitch searches again, rather than recording "no pauses" for good.
            logger.warning("Audiobook stutter break search failed, will retry at stitch: %s", e)
            cuts = None
    return _TakeAnalysis(transcript=transcript.text, wer=wer, cuts=cuts, stutter_misses=misses)


@contextmanager
def _using_qa():
    """Mark the verification model as in use (a take check or a stitch's stutter analysis)."""
    global _qa_users
    _qa_users += 1
    try:
        yield
    finally:
        _qa_users -= 1


async def _release_qa() -> None:
    """Free the verification model unless another job or stitch is still using it.

    The unload waits for a transcription in flight and runs gc/empty_cache, so it runs in a
    worker thread rather than on the event loop.
    """
    if _qa_users:
        return
    try:
        if qa.is_loaded():
            await asyncio.to_thread(qa.unload)
    except Exception as e:
        logger.debug("audiobook QA unload failed: %s", e)


async def _generate_group(tts_backend, voice_prompt, ctx: _JobContext, group: list[_ChunkWork]) -> bool:
    """Generate a batch of chunks (one temperature) in one engine call, retrying rejects one by one."""
    if len(group) == 1:
        return await _generate_chunk(tts_backend, voice_prompt, ctx, group[0])

    _raise_if_cancelled(ctx.chapter_id)
    settings = ctx.settings
    started = time.perf_counter()
    results: list[tuple[np.ndarray | None, str | None]]
    try:
        outputs = await tts_backend.generate_batch(
            [item.text for item in group],
            voice_prompt,
            language=ctx.language,
            seed=group[0].seed,
            gen_kwargs=_gen_kwargs(settings, max(item.max_new_tokens for item in group), group[0].temperature),
        )
        if len(outputs) != len(group):
            raise RuntimeError(f"Batch returned {len(outputs)} results for {len(group)} chunks")
        results = []
        for item, (audio, sample_rate) in zip(group, outputs, strict=True):
            results.append(
                await asyncio.to_thread(_postprocess, audio, sample_rate, item.est_seconds, settings.validate_duration)
            )
    except Exception as e:
        logger.warning("Audiobook batch of %d chunks failed: %s", len(group), e)
        results = [(None, f"Batch failed: {type(e).__name__}: {e}")] * len(group)
    share = (time.perf_counter() - started) / len(group)

    for item, (processed, error) in zip(group, results, strict=True):
        analysis = best = None
        if processed is not None:
            processed, error, analysis, best = await _verify_take(ctx, item, processed, item.seed, None)
        if processed is not None:
            _store_chunk_audio(ctx, item, processed, attempts=1, gen_seconds=share, analysis=analysis)
            continue
        _record_failed_attempt(ctx, item, attempts=1, error=error or "Unknown error", gen_seconds=share)
        if not await _generate_chunk(
            tts_backend, voice_prompt, ctx, item, first_attempt=1, last_error=error, best=best
        ):
            return False
    return True


def _group_work(work: list[_ChunkWork], batch_size: int) -> list[list[_ChunkWork]]:
    """Consecutive batches of up to ``batch_size`` chunks; a batch never mixes temperatures."""
    groups: list[list[_ChunkWork]] = []
    for item in work:
        if groups and len(groups[-1]) < max(1, batch_size) and groups[-1][0].temperature == item.temperature:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _job_context(db: Session, chapter: DBAudiobookChapter, project: DBAudiobookProject) -> _JobContext:
    return _JobContext(
        project_id=project.id,
        chapter_id=chapter.id,
        profile_id=project.profile_id,
        ref_sample_id=project.ref_sample_id,
        engine=project.engine or "qwen",
        model_size=project.model_size or "1.7B",
        language=project.language or "en",
        seed=int(project.seed or 0),
        settings=_load_settings(project),
        chapter_dir=_chapter_dir(db, chapter),
    )


def _claim_chapter(chapter_id: str) -> _JobContext | None:
    """Move a queued chapter to running; None when the job should not run."""
    with _session_scope() as db:
        chapter = db.query(DBAudiobookChapter).filter_by(id=chapter_id).first()
        if chapter is None or chapter.status != "queued":
            return None
        project = db.query(DBAudiobookProject).filter_by(id=chapter.project_id).first()
        if project is None:
            return None
        if chapter_id in _cancelled_chapters:
            _cancelled_chapters.discard(chapter_id)
            chapter.status = "paused" if chapter.chunks_done else "pending"
            _refresh_project_status(db, project.id)
            return None
        if not project.profile_id:
            chapter.status = "failed"
            chapter.error = "No voice profile selected"
            _refresh_project_status(db, project.id)
            return None

        chapter.status = "running"
        chapter.error = None
        chapter.started_at = chapter.started_at or _now()
        chapter.finished_at = None
        # Failed chunks get a fresh round of attempts on resume.
        db.query(DBAudiobookChunk).filter(
            DBAudiobookChunk.chapter_id == chapter_id,
            DBAudiobookChunk.status == "failed",
        ).update({"status": "pending", "error": None, "attempts": 0}, synchronize_session=False)
        # Chapters imported before v2 never had the expressiveness pass: preset them now.
        _backfill_temperature_presets(_chapter_chunks(db, chapter_id), _load_settings(project))
        _refresh_project_status(db, project.id)
        return _job_context(db, chapter, project)


def _pending_work(ctx: _JobContext) -> list[_ChunkWork]:
    with _session_scope() as db:
        chunks = (
            db.query(DBAudiobookChunk)
            .filter(DBAudiobookChunk.chapter_id == ctx.chapter_id, DBAudiobookChunk.status != "done")
            .order_by(DBAudiobookChunk.chunk_index)
            .all()
        )
        return [
            _ChunkWork(
                id=c.id,
                chunk_index=c.chunk_index,
                text=c.text,
                max_new_tokens=c.max_new_tokens or _max_new_tokens_for(_word_count(c.text)),
                seed=_effective_seed(ctx.seed, c),
                est_seconds=_est_seconds(_word_count(c.text)),
                temperature=_gen_temperature(c.temperature, ctx.settings),
            )
            for c in chunks
        ]


def _set_chapter_state(
    chapter_id: str,
    status: str,
    *,
    error: str | None = None,
    only_if: tuple[str, ...] = (),
) -> None:
    with _session_scope() as db:
        chapter = db.query(DBAudiobookChapter).filter_by(id=chapter_id).first()
        if chapter is None:
            return
        if only_if and chapter.status not in only_if:
            return
        chapter.status = status
        chapter.error = error
        if status in ("failed", "completed"):
            chapter.finished_at = _now()
        _refresh_project_status(db, chapter.project_id)


async def run_chapter(chapter_id: str) -> None:
    """Queue job: generate every pending chunk of a chapter, then stitch it.

    Resumable: done chunks are skipped. Runs inside the single generation
    queue worker; every DB access uses its own short-lived session.
    """
    ctx = _claim_chapter(chapter_id)
    if ctx is None:
        return

    _running_chapter_jobs.add(chapter_id)
    tts_backend = None
    try:
        tts_backend = _resolve_backend(ctx.engine)
        await _load_model(ctx.engine, ctx.model_size)
        voice_prompt = await _build_voice_prompt(tts_backend, ctx)

        work = _pending_work(ctx)
        batch_size = ctx.settings.batch_size if getattr(tts_backend, "supports_batch", False) else 1
        for group in _group_work(work, batch_size):
            _raise_if_cancelled(chapter_id)
            _current_chunk[chapter_id] = group[0].chunk_index
            if not await _generate_group(tts_backend, voice_prompt, ctx, group):
                failed = group[0].chunk_index
                with _session_scope() as db:
                    row = (
                        db.query(DBAudiobookChunk)
                        .filter(DBAudiobookChunk.chapter_id == chapter_id, DBAudiobookChunk.status == "failed")
                        .order_by(DBAudiobookChunk.chunk_index)
                        .first()
                    )
                    if row is not None:
                        failed = row.chunk_index
                        reason = row.error or "generation failed"
                    else:
                        reason = "generation failed"
                _set_chapter_state(chapter_id, "failed", error=f"Chunk {failed + 1}: {reason}")
                return

        _raise_if_cancelled(chapter_id)
        _current_chunk.pop(chapter_id, None)
        await stitch_chapter(chapter_id)
    except (asyncio.CancelledError, _ChapterCancelled):
        logger.info("Audiobook chapter %s paused", chapter_id)
        _set_chapter_state(chapter_id, "paused", only_if=("running", "paused"))
    except Exception as e:
        logger.exception("Audiobook chapter %s failed", chapter_id)
        _set_chapter_state(chapter_id, "failed", error=str(e) or type(e).__name__)
    finally:
        _running_chapter_jobs.discard(chapter_id)
        _cancelled_chapters.discard(chapter_id)
        _current_chunk.pop(chapter_id, None)
        if tts_backend is not None:
            _release_memory(tts_backend)
        _remove_files_if_project_deleted(ctx.project_id)
        await _release_qa()


def _read_chunk_wav(path: Path) -> np.ndarray:
    import soundfile as sf  # lazy: only needed for stitching

    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    return _to_mono_float(data, sample_rate)


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def _apply_fades(clip: np.ndarray) -> None:
    fade_in = min(int(SAMPLE_RATE * FADE_IN_MS / 1000), clip.size // 2)
    fade_out = min(int(SAMPLE_RATE * FADE_OUT_MS / 1000), clip.size // 2)
    if fade_in > 0:
        clip[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        clip[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)


def _valid_cuts(cuts, size: int) -> list[int]:
    """Sorted, unique cut offsets strictly inside a clip of ``size`` samples."""
    return sorted({int(c) for c in (cuts or ()) if 0 < int(c) < size})


def _assemble(
    clips: list[tuple],
    *,
    stutter_pause_ms: int = 0,
    offsets: list[float] | None = None,
) -> np.ndarray:
    """Join chunks with fades, chapter-median RMS matching and explicit pauses.

    Each clip is ``(audio, pause_after_ms)`` or ``(audio, pause_after_ms, stutter_cuts)``. Each
    stutter cut (a sample offset in that chunk) becomes a pause of at least ``stutter_pause_ms``:
    silence tops up the quiet break already there, with a short fade-out before and fade-in after
    it. When ``offsets`` is given, each chunk's start time in seconds is appended to it.

    The output is preallocated: repeated ``np.concatenate`` would copy the
    whole chapter once per chunk.
    """
    audios = [clip[0] for clip in clips]
    levels = [_rms(audio) for audio in audios]
    voiced = [level for level in levels if level > 1e-6]
    median = float(np.median(voiced)) if voiced else 0.0
    max_gain = 10 ** (MAX_CHUNK_GAIN_DB / 20)
    last = len(clips) - 1
    pauses = [int(SAMPLE_RATE * max(0, clip[1]) / 1000) if i < last else 0 for i, clip in enumerate(clips)]
    stutter_samples = int(SAMPLE_RATE * max(0, stutter_pause_ms) / 1000)
    cut_lists = [
        _valid_cuts(clip[2] if len(clip) > 2 else None, audio.size) if stutter_samples else []
        for clip, audio in zip(clips, audios, strict=True)
    ]
    # Silence added at each cut: the pause length minus the break the take already has there.
    inserts = [
        [max(0, stutter_samples - audiobook_qa.quiet_span(audio, cut, SAMPLE_RATE)) for cut in cuts]
        for audio, cuts in zip(audios, cut_lists, strict=True)
    ]
    fade = int(SAMPLE_RATE * STUTTER_FADE_MS / 1000)

    total = sum(audio.size for audio in audios) + sum(pauses) + sum(sum(i) for i in inserts)
    out = np.zeros(total, dtype=np.float32)
    pos = 0
    for audio, level, pause, cuts, insert in zip(audios, levels, pauses, cut_lists, inserts, strict=True):
        if offsets is not None:
            offsets.append(pos / SAMPLE_RATE)
        clip = audio.astype(np.float32, copy=True)
        if median > 0 and level > 1e-6:
            clip *= float(np.clip(median / level, 1 / max_gain, max_gain))
        _apply_fades(clip)
        bounds = [0, *cuts, clip.size]
        for k in range(len(bounds) - 1):
            piece = clip[bounds[k] : bounds[k + 1]]
            if k > 0:  # after a stutter pause
                n = min(fade, piece.size // 2)
                if n > 0:
                    piece[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
            if k < len(bounds) - 2:  # before a stutter pause
                n = min(fade, piece.size // 2)
                if n > 0:
                    piece[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
            out[pos : pos + piece.size] = piece
            pos += piece.size
            if k < len(bounds) - 2:
                pos += insert[k]
        pos += pause
    return out


def _normalize_loudness(audio: np.ndarray, target_lufs: float) -> np.ndarray:
    """Integrated-loudness normalization (pyloudnorm), falling back to RMS."""
    if audio.size == 0 or not np.any(audio):
        return audio
    gain_db = None
    try:
        import pyloudnorm as pyln  # lazy: optional dependency

        loudness = pyln.Meter(SAMPLE_RATE).integrated_loudness(audio.astype(np.float64))
        if np.isfinite(loudness):
            gain_db = target_lufs - float(loudness)
    except ImportError:
        logger.debug("pyloudnorm not installed, using RMS loudness")
    except Exception as e:
        logger.warning("pyloudnorm failed (%s), using RMS loudness", e)
    if gain_db is None:
        rms = _rms(audio)
        if rms <= 0:
            return audio
        gain_db = target_lufs - 20 * math.log10(rms)
    gain_db = max(-MAX_LOUDNESS_GAIN_DB, min(MAX_LOUDNESS_GAIN_DB, gain_db))
    return (audio * (10 ** (gain_db / 20))).astype(np.float32)


def _soft_limit(audio: np.ndarray) -> np.ndarray:
    """Tanh knee that approaches -1 dBFS asymptotically instead of hard clipping."""
    ceiling = 10 ** (LIMITER_CEILING_DB / 20)
    knee = ceiling * LIMITER_KNEE_RATIO
    magnitude = np.abs(audio)
    over = magnitude > knee
    if not np.any(over):
        return audio
    span = ceiling - knee
    limited = audio.copy()
    limited[over] = np.sign(audio[over]) * (knee + span * np.tanh((magnitude[over] - knee) / span))
    return limited


def _render_chapter(
    chunk_files: list[tuple],
    settings: AudiobookSettings,
    effects_chain: list | None,
    out_wav: Path,
    offsets: list[float] | None = None,
) -> tuple[float, Path]:
    """Master a chapter from its chunk wavs and write it.

    Args:
        chunk_files: ``(wav path, pause after in ms[, stutter cuts])`` per chunk, in order.
        offsets: Filled with each chunk's start time in the chapter (seconds).

    Returns:
        Tuple of (duration in seconds, wav actually written; see ``_save_master``).
    """
    clips = []
    for path, pause_ms, *rest in chunk_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing chunk audio: {path.name}")
        clips.append((_read_chunk_wav(path), pause_ms, rest[0] if rest else None))

    audio = _assemble(clips, stutter_pause_ms=settings.stutter_pause_ms, offsets=offsets)
    if effects_chain:
        from ..utils.effects import apply_effects  # lazy: pedalboard

        audio = np.asarray(apply_effects(audio, SAMPLE_RATE, effects_chain), dtype=np.float32)
    audio = _normalize_loudness(audio, settings.target_lufs)
    audio = _soft_limit(audio)
    out_wav = _save_master(audio, out_wav)

    mp3_path = out_wav.with_suffix(".mp3")
    if settings.output_format in ("mp3", "both"):
        from ..utils.ffmpeg import encode_audio, find_ffmpeg

        if find_ffmpeg() is None:
            logger.warning("ffmpeg not found; chapter %s saved as WAV only", out_wav.name)
        else:
            try:
                encode_audio(out_wav, mp3_path, "mp3")
            except RuntimeError as e:
                logger.warning("MP3 encode failed for %s: %s", out_wav.name, e)
    return audio.size / SAMPLE_RATE, out_wav


def _save_master(audio: np.ndarray, out_wav: Path) -> Path:
    """Write a chapter master and return its path.

    Windows cannot replace or delete a file that is open, and the chapter
    player keeps the stitched file open while it streams. When
    ``<NN>-<slug>.wav`` (or its ``.mp3``) is in use, the master is written
    to ``<NN>-<slug>.<n>.wav`` instead; the caller removes the old versions.
    """
    for version in range(MAX_MASTER_VERSIONS):
        path = out_wav if version == 0 else out_wav.with_name(f"{out_wav.stem}.{version}.wav")
        try:
            path.with_suffix(".mp3").unlink(missing_ok=True)
            save_audio(audio, str(path), SAMPLE_RATE)
            return path
        except OSError as e:
            in_use = isinstance(e, PermissionError) or isinstance(e.__cause__, PermissionError)
            if not in_use:
                raise
            logger.info("%s is in use, writing the chapter to another file", path.name)
    raise OSError(f"Could not write {out_wav.name}: every version of the file is in use")


def _profile_effects_chain(db: Session, profile_id: str | None) -> list | None:
    if not profile_id:
        return None
    profile = db.query(DBVoiceProfile).filter_by(id=profile_id).first()
    if profile is None or not profile.effects_chain:
        return None
    try:
        chain = json.loads(profile.effects_chain)
    except ValueError:
        logger.warning("Invalid effects chain on profile %s, skipping", profile_id)
        return None
    if not isinstance(chain, list) or not any(isinstance(e, dict) and e.get("enabled", True) for e in chain):
        return None

    from ..utils.effects import validate_effects_chain  # lazy: pedalboard

    error = validate_effects_chain(chain)
    if error:
        logger.warning("Invalid effects chain on profile %s, skipping: %s", profile_id, error)
        return None
    return chain


async def stitch_chapter(chapter_id: str) -> None:
    """Master a chapter's chunks into one file and mark the chapter completed.

    Per chunk: fades, RMS match to the chapter median (within +-6 dB), a
    ``stutter_pause_ms`` silence at each stutter cut, then the gap its
    boundary gets with the CURRENT settings (so a restitch re-times a finished
    chapter). Then the profile effects chain once, loudness normalization to
    ``target_lufs`` and a soft limiter. Writes ``<NN>-<slug>.wav`` next to the
    chunk folder (plus ``.mp3`` when requested and ffmpeg is available), or a
    ``<NN>-<slug>.<n>.wav`` version while the previous file is being played.
    Records each chunk's start (``offset_seconds``) and gap (``pause_after_ms``).

    Stutter cuts of takes generated before they were stored (or without
    Whisper verification) are computed here, once, and saved.

    Raises:
        AudiobookNotFoundError: Unknown chapter.
        ValueError: Some chunks are not generated yet.
    """
    from ..utils.script_text import find_stutters

    with _session_scope() as db:
        chapter = _get_chapter(db, chapter_id)
        project = _get_project(db, chapter.project_id)
        chunks = _chapter_chunks(db, chapter_id)
        unfinished = [c for c in chunks if c.status != "done" or not c.audio_path]
        if not chunks or unfinished:
            raise ValueError(f"{len(unfinished)} chunk(s) are not generated yet")
        settings = _load_settings(project)
        language = project.language or "en"
        effects_chain = _profile_effects_chain(db, project.profile_id) if settings.apply_profile_effects else None
        entries = []  # [chunk id, wav path, gap ms, cuts | None, text]
        for i, chunk in enumerate(chunks):
            resolved = config.resolve_storage_path(chunk.audio_path)
            if resolved is None:
                raise ValueError(f"Chunk {chunk.chunk_index + 1} has no audio")
            gap = 0 if i == len(chunks) - 1 else _gap_ms(_chunk_boundary(chunks, i), settings)
            entries.append([chunk.id, resolved, gap, _json_cuts(chunk.stutter_cuts), chunk.text or ""])
        chapter_dir = _chapter_dir(db, chapter)

    if settings.stutter_pause_ms > 0:
        with _using_qa():
            await _analyse_missing_cuts(entries, language, find_stutters)

    out_wav = chapter_dir.parent / f"{chapter_dir.name}.wav"
    chunk_files = [(path, gap, cuts or []) for _id, path, gap, cuts, _text in entries]
    offsets: list[float] = []
    duration, out_wav = await asyncio.to_thread(_render_chapter, chunk_files, settings, effects_chain, out_wav, offsets)

    with _session_scope() as db:
        chapter = db.query(DBAudiobookChapter).filter_by(id=chapter_id).first()
        if chapter is None:
            return
        chapter.status = "completed"
        chapter.output_path = config.to_storage_path(out_wav)
        chapter.duration = duration
        chapter.error = None
        chapter.finished_at = _now()
        chapter.chunks_done = _count_done(db, chapter.id)
        rows = {c.id: c for c in _chapter_chunks(db, chapter.id)}
        for (chunk_id, _path, gap, _cuts, _text), offset in zip(entries, offsets, strict=True):
            row = rows.get(chunk_id)
            if row is not None:
                row.offset_seconds = round(offset, 4)
                row.pause_after_ms = gap
        _refresh_project_status(db, chapter.project_id)
    _remove_masters(chapter_dir, keep=out_wav)


async def _analyse_missing_cuts(entries: list[list], language: str, find_stutters) -> None:
    """Whisper the takes whose text has stutters but no stored cut points; save what it finds.

    ``entries`` rows are ``[chunk id, wav path, gap, cuts | None, text]`` and get their cuts filled
    in. When the model is unavailable the chunks are left unanalysed (no pauses, retried next time).
    """
    for entry in entries:
        chunk_id, path, _gap, cuts, text = entry
        if cuts is not None or not find_stutters(text):
            continue
        try:
            audio = await asyncio.to_thread(_read_chunk_wav, path)
        except Exception as e:
            logger.warning("Could not read %s for stutter analysis: %s", path.name, e)
            continue
        analysis = await _analyse_take(audio, text, language)
        if analysis is None:
            return  # model unavailable: no point trying the other chunks
        if analysis.cuts is None:
            continue  # the search failed: no pauses this time, searched again next stitch
        if analysis.stutter_misses:
            logger.info("Chunk %s: %d stutter(s) without a clean break get no pause", path.name, analysis.stutter_misses)
        entry[3] = analysis.cuts
        with _session_scope() as db:
            row = db.query(DBAudiobookChunk).filter_by(id=chunk_id).first()
            if row is not None and row.text == text:
                row.stutter_cuts = json.dumps(analysis.cuts)
                row.transcript = analysis.transcript
                row.wer = analysis.wer


async def restitch(chapter_id: str, db: Session) -> AudiobookChapterDetail:
    """Re-master a chapter whose chunks are all generated (e.g. after changing gaps or LUFS).

    Raises:
        AudiobookConflictError: The chapter is queued or running.
    """
    chapter = _get_chapter(db, chapter_id)
    if _is_generating(chapter):
        raise AudiobookConflictError("Chapter is generating")
    try:
        await stitch_chapter(chapter_id)
    finally:
        if not _running_chapter_jobs and not _running_chunk_jobs:
            await _release_qa()  # a generating job keeps using it
    db.expire_all()
    return get_chapter_detail(chapter_id, db)


def _claim_chunk(chunk_id: str) -> tuple[_JobContext, _ChunkWork] | None:
    with _session_scope() as db:
        chunk = db.query(DBAudiobookChunk).filter_by(id=chunk_id).first()
        if chunk is None:
            return None
        chapter = db.query(DBAudiobookChapter).filter_by(id=chunk.chapter_id).first()
        if chapter is None:
            return None
        project = db.query(DBAudiobookProject).filter_by(id=chapter.project_id).first()
        if project is None or not project.profile_id:
            return None
        ctx = _job_context(db, chapter, project)
        words = _word_count(chunk.text)
        item = _ChunkWork(
            id=chunk.id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            max_new_tokens=chunk.max_new_tokens or _max_new_tokens_for(words),
            seed=_effective_seed(ctx.seed, chunk),
            est_seconds=_est_seconds(words),
            temperature=_gen_temperature(chunk.temperature, ctx.settings),
        )
        return ctx, item


def _chapter_completed(chapter_id: str) -> bool:
    with _session_scope() as db:
        chapter = db.query(DBAudiobookChapter).filter_by(id=chapter_id).first()
        return chapter is not None and chapter.status == "completed"


async def _run_chunk_job(chunk_id: str, done: asyncio.Future) -> None:
    """Queue job for a single-chunk regeneration; resolves ``done`` when finished."""
    tts_backend = None
    project_id = None
    _running_chunk_jobs.add(chunk_id)
    try:
        claimed = _claim_chunk(chunk_id)
        if claimed is None:
            return
        ctx, item = claimed
        project_id = ctx.project_id
        tts_backend = _resolve_backend(ctx.engine)
        await _load_model(ctx.engine, ctx.model_size)
        voice_prompt = await _build_voice_prompt(tts_backend, ctx)
        ok = await _generate_chunk(tts_backend, voice_prompt, ctx, item, check_cancel=False)
        if ok and _chapter_completed(ctx.chapter_id):
            await stitch_chapter(ctx.chapter_id)
    except asyncio.CancelledError:
        logger.info("Audiobook chunk %s regeneration cancelled", chunk_id)
    except Exception as e:
        logger.exception("Audiobook chunk %s regeneration failed", chunk_id)
        try:
            with _session_scope() as db:
                chunk = db.query(DBAudiobookChunk).filter_by(id=chunk_id).first()
                if chunk is not None and chunk.status != "done":
                    chunk.status = "failed"
                    chunk.error = str(e) or type(e).__name__
        except Exception:
            logger.exception("Could not record failure for audiobook chunk %s", chunk_id)
    finally:
        _running_chunk_jobs.discard(chunk_id)
        if not done.done():
            done.set_result(None)
        if tts_backend is not None:
            _release_memory(tts_backend)
        if project_id is not None:
            _remove_files_if_project_deleted(project_id)
        await _release_qa()


async def regenerate_chunk(
    chunk_id: str,
    db: Session,
    *,
    text: str | None = None,
    seed: int | None = None,
    wait_seconds: float = REGENERATE_WAIT_SECONDS,
) -> AudiobookChunk:
    """Regenerate one chunk through the generation queue and wait for it.

    The job runs as ``audiobook-chunk:<chunk_id>`` on the serial queue. This
    waits up to ``wait_seconds``; on timeout it returns the chunk's current
    state (``pending``) while the job keeps going. A completed chapter is
    restitched after a successful regeneration. Without ``seed`` a new random
    seed is drawn (and stored), since the same text with the same seed and
    voice reproduces the same take.

    Raises:
        AudiobookNotFoundError: Unknown chunk.
        AudiobookConflictError: Its chapter is queued or running.
        ValueError: Edited text is empty.
    """
    chunk = _get_chunk(db, chunk_id)
    chapter = _get_chapter(db, chunk.chapter_id)
    project = _get_project(db, chapter.project_id)
    if _is_generating(chapter):
        raise AudiobookConflictError("Pause this chapter before regenerating a chunk")
    if not project.profile_id:
        raise ValueError("Select a voice profile before regenerating")

    if text is not None:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            raise ValueError("Chunk text cannot be empty")
        text_changed = cleaned != chunk.text
        chunk.text = cleaned
        chunk.max_new_tokens = _max_new_tokens_for(_word_count(cleaned))
        if text_changed:
            # Its own features changed; neighbours keep their presets so they do not turn dirty.
            _apply_temperature_pass(_chapter_chunks(db, chapter.id), _load_settings(project), only_ids={chunk.id})
    chunk.seed = seed if seed is not None else random.randint(0, MAX_SEED)
    chunk.status = "pending"
    chunk.attempts = 0
    chunk.error = None
    db.flush()
    chapter.chunks_done = _count_done(db, chapter.id)
    db.commit()

    done: asyncio.Future = asyncio.get_running_loop().create_future()
    _chunk_waiters[chunk_id] = done
    task_queue.enqueue_generation(_chunk_job_id(chunk_id), _run_chunk_job(chunk_id, done))
    try:
        await asyncio.wait_for(asyncio.shield(done), timeout=wait_seconds)
    except TimeoutError:
        logger.info("Audiobook chunk %s still regenerating after %.0fs", chunk_id, wait_seconds)
    finally:
        if _chunk_waiters.get(chunk_id) is done:
            del _chunk_waiters[chunk_id]

    db.expire_all()
    refreshed = _get_chunk(db, chunk_id)
    project = _get_project(db, project.id)
    siblings = _chapter_chunks(db, refreshed.chapter_id)
    index = next((i for i, c in enumerate(siblings) if c.id == refreshed.id), None)
    boundary = _chunk_boundary(siblings, index) if index is not None else None
    return _chunk_response(refreshed, project.seed, _load_settings(project), boundary=boundary)
