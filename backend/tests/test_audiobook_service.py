"""Tests for the audiobook service: zip import, chapter jobs, retries, cancel/resume, stitching.

A temp SQLite file stands in for the app database and a fake TTS backend
returns a sine tone whose length follows the chunk's word count, so the
whole pipeline (claim -> generate -> validate -> trim -> save -> stitch)
runs without a model.

Usage:
    python -m pytest backend/tests/test_audiobook_service.py -v
"""

import asyncio
import io
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Repo root on sys.path so ``backend`` imports as a package (the services use
# package-relative imports).
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import config
from backend.database import (
    AudiobookChapter,
    AudiobookChunk,
    AudiobookProject,
    Base,
    VoiceProfile,
    session as db_session_module,
)
from backend.models import AudiobookProjectUpdate
from backend.services import audiobook, audiobook_qa

PROFILE_ID = "profile-1"
SMALL_CHUNKS = {"target_chars": 120, "min_chars": 60, "max_chars": 200}

BOOK = {
    "Intro Expand": [
        "Welcome to the intro chapter of this course.",
        "In the intro chapter we look at why planning matters for every growing team.",
        "The intro chapter also explains how budgets connect strategy with daily work.",
        "Each intro example is short so that you can follow along without notes.",
        "By the end of the intro chapter you will know the vocabulary we use later.",
        "The intro chapter closes with a quick recap of the main ideas.",
        "Take a short break after the intro chapter before moving on.",
    ],
    "Second Part Expand": [
        "Welcome to the second part of this course.",
        "The second part builds a simple forecast from the ideas in the intro.",
        "In the second part we compare actual results with the plan each month.",
        "The second part shows how small variances add up over a full year.",
        "Every second part exercise uses the same fictional coffee company.",
        "The second part ends with a checklist you can reuse at work.",
    ],
}


def _docx_bytes(paragraphs: list[str]) -> bytes:
    """Minimal .docx: just word/document.xml with one run per paragraph."""
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{escape(p)}</w:t></w:r></w:p>' for p in paragraphs)
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{ns}"><w:body>{body}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", document)
    return buffer.getvalue()


def _book_zip() -> bytes:
    """Zip shaped like the real input: wrapper folder / chapter folder / one docx."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for folder, paragraphs in BOOK.items():
            stem = folder.split()[0].lower()
            zf.writestr(f"book/{folder}/{stem} voiceover.docx", _docx_bytes(paragraphs))
        zf.writestr("__MACOSX/book/._junk", b"ignored")
    return buffer.getvalue()


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(audiobook.SAMPLE_RATE * seconds)) / audiobook.SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


class FakeBackend:
    """Stands in for a TTS backend: a tone of the expected length per chunk."""

    supports_gen_kwargs = True

    def __init__(self):
        self.calls: list[dict] = []
        self.fail_once: set[str] = set()
        self.always_fail: set[str] = set()
        self.before = None  # optional async hook(call_number)

    async def generate(self, text, voice_prompt, language="en", seed=None, instruct=None, gen_kwargs=None):
        self.calls.append({"text": text, "seed": seed, "gen_kwargs": gen_kwargs})
        if self.before is not None:
            await self.before(len(self.calls))
        if text in self.always_fail:
            raise RuntimeError("simulated engine failure")
        if text in self.fail_once:
            self.fail_once.discard(text)
            raise RuntimeError("simulated engine failure")
        return _tone(len(text.split()) / audiobook.WORDS_PER_SECOND), audiobook.SAMPLE_RATE


class NoWhisper:
    """QA hook stand-in: the verification model is never available, so takes are not checked."""

    WhisperUnavailableError = audiobook_qa.WhisperUnavailableError
    stutter_cut_points = staticmethod(audiobook_qa.stutter_cut_points)

    def transcribe_words(self, audio, sr, language=None):
        raise self.WhisperUnavailableError("disabled in tests")

    def is_loaded(self):
        return False

    def unload(self):
        pass


@pytest.fixture(autouse=True)
def no_whisper(monkeypatch):
    """Never load a real Whisper model (verify_with_whisper defaults to on)."""
    monkeypatch.setattr(audiobook, "qa", NoWhisper())


@pytest.fixture
def db_factory(tmp_path, monkeypatch):
    """Sessionmaker on a temp SQLite file, installed where the service looks for it."""
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(db_session_module, "SessionLocal", factory)
    audiobook._cancelled_chapters.clear()
    audiobook._running_chapter_jobs.clear()
    audiobook._running_chunk_jobs.clear()
    audiobook._chunk_waiters.clear()
    audiobook._current_chunk.clear()

    yield factory

    engine.dispose()


@pytest.fixture
def fake_backend(monkeypatch):
    backend = FakeBackend()

    async def _load_model(engine, model_size):
        return None

    async def _build_voice_prompt(tts_backend, ctx):
        return {"fake": True}

    monkeypatch.setattr(audiobook, "_resolve_backend", lambda engine: backend)
    monkeypatch.setattr(audiobook, "_load_model", _load_model)
    monkeypatch.setattr(audiobook, "_build_voice_prompt", _build_voice_prompt)
    monkeypatch.setattr(audiobook, "_release_memory", lambda tts_backend: None)
    return backend


@pytest.fixture
def queued_jobs(monkeypatch):
    """Capture queue jobs instead of running them on the worker, so tests drive them."""
    jobs: list[tuple[str, object]] = []
    monkeypatch.setattr(audiobook.task_queue, "enqueue_generation", lambda job_id, coro: jobs.append((job_id, coro)))
    monkeypatch.setattr(audiobook.task_queue, "cancel_generation", lambda job_id: None)
    return jobs


async def _drain(jobs: list) -> None:
    while jobs:
        _job_id, coro = jobs.pop(0)
        await coro


def _make_profile(factory) -> None:
    with factory() as db:
        db.add(VoiceProfile(id=PROFILE_ID, name="Narrator", language="en"))
        db.commit()


def _import_book(factory, *, small_chunks: bool = True) -> str:
    _make_profile(factory)
    project_id = audiobook.import_zip(_book_zip(), "book.zip", profile_id=PROFILE_ID)
    if small_chunks:
        with factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings=SMALL_CHUNKS), db)
    return project_id


def _chapter_ids(factory, project_id: str) -> list[str]:
    with factory() as db:
        return [c.id for c in audiobook.get_project_detail(project_id, db).chapters]


def _expected_duration(chapter_detail) -> float:
    chunks = chapter_detail.chunks
    pauses_ms = sum(c.pause_after_ms for c in chunks[:-1])
    return sum(c.duration for c in chunks) + pauses_ms / 1000


class TestImport:
    def test_import_zip_creates_draft_project(self, db_factory):
        _make_profile(db_factory)
        project_id = audiobook.import_zip(_book_zip(), "book.zip", profile_id=PROFILE_ID)

        with db_factory() as db:
            detail = audiobook.get_project_detail(project_id, db)
            assert detail.status == "draft"
            assert detail.name == "book"
            assert detail.profile_name == "Narrator"
            assert detail.engine == "qwen"
            assert detail.model_size == "1.7B"
            assert 0 <= detail.seed <= audiobook.MAX_SEED
            assert [c.title for c in detail.chapters] == ["Intro", "Second Part"]
            assert detail.chapters_total == 2
            assert detail.chapters_done == 0

            for summary in detail.chapters:
                assert summary.status == "pending"
                assert summary.words > 0
                assert summary.chunks_total >= 1
                assert summary.est_seconds > 0

            chapter = audiobook.get_chapter_detail(detail.chapters[0].id, db)
            assert "planning matters" in chapter.raw_text
            assert chapter.clean_text
            assert [c.chunk_index for c in chapter.chunks] == list(range(len(chapter.chunks)))
            assert all(c.status == "pending" for c in chapter.chunks)
            assert all(not c.has_audio for c in chapter.chunks)
            assert chapter.chunks[-1].pause_after_ms == 0
            # Seeds derive from the project seed until a chunk overrides it.
            assert [c.seed for c in chapter.chunks] == [detail.seed + c.chunk_index for c in chapter.chunks]

    def test_import_rejects_unknown_profile(self, db_factory):
        with pytest.raises(ValueError, match="Profile not found"):
            audiobook.import_zip(_book_zip(), "book.zip", profile_id="missing")

    def test_settings_update_replans_untouched_chapters(self, db_factory):
        project_id = _import_book(db_factory, small_chunks=False)
        with db_factory() as db:
            before = {c.id: c.chunks_total for c in audiobook.get_project_detail(project_id, db).chapters}
            detail = audiobook.update_project(project_id, AudiobookProjectUpdate(settings=SMALL_CHUNKS), db)
            after = {c.id: c.chunks_total for c in detail.chapters}
            assert detail.settings.target_chars == SMALL_CHUNKS["target_chars"]
            assert all(after[cid] >= before[cid] for cid in before)
            assert sum(after.values()) > sum(before.values())

    def test_invalid_settings_rejected(self, db_factory):
        project_id = _import_book(db_factory, small_chunks=False)
        with db_factory() as db, pytest.raises(ValueError, match="Invalid settings"):
            audiobook.update_project(
                project_id,
                AudiobookProjectUpdate(settings={"min_chars": 500, "target_chars": 100}),
                db,
            )

    def test_start_without_profile_is_rejected(self, db_factory, queued_jobs):
        project_id = audiobook.import_zip(_book_zip(), "book.zip")
        with db_factory() as db, pytest.raises(ValueError, match="voice profile"):
            audiobook.start(project_id, None, db)
        assert queued_jobs == []


class TestChapterJobs:
    @pytest.mark.asyncio
    async def test_start_generates_every_chunk_and_stitches(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        chapter_ids = _chapter_ids(db_factory, project_id)

        with db_factory() as db:
            detail = audiobook.start(project_id, None, db)
            assert detail.status == "queued"
            assert all(c.status == "queued" for c in detail.chapters)
        assert [job_id for job_id, _ in queued_jobs] == [f"audiobook:{cid}" for cid in chapter_ids]

        await _drain(queued_jobs)

        with db_factory() as db:
            detail = audiobook.get_project_detail(project_id, db)
            seed = detail.seed
            assert detail.status == "completed"
            assert detail.chapters_done == 2
            assert detail.realtime_factor is not None and detail.realtime_factor > 0

            total_chunks = 0
            for summary in detail.chapters:
                assert summary.status == "completed"
                assert summary.chunks_done == summary.chunks_total
                assert summary.has_audio
                total_chunks += summary.chunks_total

                chapter = audiobook.get_chapter_detail(summary.id, db)
                assert all(c.status == "done" and c.has_audio and c.attempts == 1 for c in chapter.chunks)

                wav_path = audiobook.get_chapter_audio_path(summary.id, "wav", db)
                assert wav_path.name.endswith(".wav")
                info = sf.info(str(wav_path))
                assert info.samplerate == audiobook.SAMPLE_RATE
                assert info.channels == 1
                assert info.duration == pytest.approx(_expected_duration(chapter), abs=0.01)
                assert summary.duration == pytest.approx(info.duration, abs=0.01)

        assert len(fake_backend.calls) == total_chunks
        first = fake_backend.calls[0]
        assert first["seed"] == seed
        assert first["gen_kwargs"]["max_new_tokens"] >= 96

    @pytest.mark.asyncio
    async def test_failed_attempt_is_retried_with_new_seed(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        assert len(chapter.chunks) >= 2
        target = chapter.chunks[1]
        fake_backend.fail_once.add(target.text)

        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        assert chapter.status == "completed"
        retried = chapter.chunks[1]
        assert retried.status == "done"
        assert retried.attempts == 2
        assert retried.error is None
        seeds = [call["seed"] for call in fake_backend.calls if call["text"] == target.text]
        assert seeds == [target.seed, target.seed + audiobook.RETRY_SEED_STEP]
        # The stored seed is the one that produced the accepted take.
        assert retried.seed == target.seed + audiobook.RETRY_SEED_STEP

    @pytest.mark.asyncio
    async def test_chunk_failing_every_attempt_fails_chapter(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        target = chapter.chunks[1]
        fake_backend.always_fail.add(target.text)

        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
            project = audiobook.get_project_detail(project_id, db)
        assert chapter.status == "failed"
        assert chapter.error and "Chunk 2" in chapter.error
        assert chapter.chunks[1].status == "failed"
        assert chapter.chunks[1].attempts == 3  # default max_retries=2
        assert all(c.status == "pending" for c in chapter.chunks[2:])
        assert not chapter.has_audio
        assert project.status == "failed"

    @pytest.mark.asyncio
    async def test_cancel_mid_chapter_pauses_and_resume_completes(
        self,
        db_factory,
        fake_backend,
        queued_jobs,
        monkeypatch,
    ):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            chunks_total = audiobook.get_chapter_detail(first_chapter_id, db).chunks_total
        assert chunks_total >= 3
        cancelled_jobs: list[str] = []
        monkeypatch.setattr(audiobook.task_queue, "cancel_generation", cancelled_jobs.append)

        async def cancel_on_second_call(call_number):
            if call_number == 2:
                with db_factory() as db:
                    audiobook.cancel(project_id, db)

        fake_backend.before = cancel_on_second_call
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
            project = audiobook.get_project_detail(project_id, db)
        # The chunk in flight when cancel arrived finishes; the next one never starts.
        assert chapter.status == "paused"
        assert chapter.chunks_done == 2
        assert not chapter.has_audio
        assert project.status == "paused"
        assert len(fake_backend.calls) == 2
        # A running chapter is only flagged: cancelling its task would leave the
        # engine thread running while the queue starts the next inference.
        assert cancelled_jobs == []

        fake_backend.before = None
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        assert chapter.status == "completed"
        assert chapter.chunks_done == chunks_total
        assert chapter.has_audio
        # Resume skipped the two chunks that were already done.
        assert len(fake_backend.calls) == chunks_total

    @pytest.mark.asyncio
    async def test_task_cancellation_pauses_chapter(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        blocked = asyncio.Event()

        async def block_second_call(call_number):
            if call_number == 2:
                blocked.set()
                await asyncio.Event().wait()

        fake_backend.before = block_second_call
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        _job_id, coro = queued_jobs.pop(0)
        task = asyncio.create_task(coro)
        await asyncio.wait_for(blocked.wait(), timeout=5)
        task.cancel()
        await asyncio.wait_for(task, timeout=5)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        assert chapter.status == "paused"
        assert chapter.chunks_done == 1

    @pytest.mark.asyncio
    async def test_regenerate_chunk_restitches_completed_chapter(
        self,
        db_factory,
        fake_backend,
        queued_jobs,
        monkeypatch,
    ):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        # Run regeneration jobs right away, as the real worker would.
        monkeypatch.setattr(
            audiobook.task_queue,
            "enqueue_generation",
            lambda job_id, coro: queued_jobs.append((job_id, asyncio.ensure_future(coro))),
        )
        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
            target = chapter.chunks[0]
            new_text = target.text + " Extra words make this take longer to say."
            result = await audiobook.regenerate_chunk(target.id, db, text=new_text, seed=4242, wait_seconds=10)

        assert result.status == "done"
        assert result.seed == 4242
        assert result.text == new_text
        assert fake_backend.calls[-1]["seed"] == 4242
        assert queued_jobs[-1][0] == f"audiobook-chunk:{target.id}"

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
            assert chapter.status == "completed"
            info = sf.info(str(audiobook.get_chapter_audio_path(first_chapter_id, "wav", db)))
        assert info.duration == pytest.approx(_expected_duration(chapter), abs=0.01)

    @pytest.mark.asyncio
    async def test_regenerate_without_seed_draws_new_seed(self, db_factory, fake_backend, queued_jobs, monkeypatch):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        monkeypatch.setattr(audiobook.random, "randint", lambda low, high: 777)
        monkeypatch.setattr(
            audiobook.task_queue,
            "enqueue_generation",
            lambda job_id, coro: queued_jobs.append((job_id, asyncio.ensure_future(coro))),
        )
        with db_factory() as db:
            target = audiobook.get_chapter_detail(first_chapter_id, db).chunks[0]
            result = await audiobook.regenerate_chunk(target.id, db, wait_seconds=10)

        # Same text, seed and voice would reproduce the same take.
        assert result.status == "done"
        assert result.seed == 777
        assert fake_backend.calls[-1]["seed"] == 777

    @pytest.mark.asyncio
    async def test_deleting_project_releases_waiting_regenerate(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            target = audiobook.get_chapter_detail(first_chapter_id, db).chunks[0]

        async def _regenerate():
            with db_factory() as db:
                return await audiobook.regenerate_chunk(target.id, db, wait_seconds=30)

        # The job stays in the captured queue (never started), like a queued job the worker drops.
        request = asyncio.ensure_future(_regenerate())
        while not queued_jobs:
            await asyncio.sleep(0)
        with db_factory() as db:
            audiobook.delete_project(project_id, db)

        with pytest.raises(audiobook.AudiobookNotFoundError):
            await asyncio.wait_for(request, timeout=5)
        assert target.id not in audiobook._chunk_waiters
        queued_jobs.pop()[1].close()

    @pytest.mark.asyncio
    async def test_restart_while_chunk_in_flight_continues_same_job(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]
        with db_factory() as db:
            chunks_total = audiobook.get_chapter_detail(first_chapter_id, db).chunks_total
        statuses_after_restart: list[str] = []

        async def pause_and_restart(call_number):
            if call_number == 2:
                with db_factory() as db:
                    audiobook.cancel(project_id, db)
                    detail = audiobook.start(project_id, [first_chapter_id], db)
                statuses_after_restart.append(detail.chapters[0].status)

        fake_backend.before = pause_and_restart
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        _job_id, coro = queued_jobs.pop(0)
        await coro

        # No second job was queued: the first one was still running and carried on.
        assert queued_jobs == []
        assert statuses_after_restart == ["running"]
        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
        assert chapter.status == "completed"
        assert len(fake_backend.calls) == chunks_total

    @pytest.mark.asyncio
    async def test_voice_change_resets_partially_generated_chapter(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        first_chapter_id = _chapter_ids(db_factory, project_id)[0]

        async def cancel_on_second_call(call_number):
            if call_number == 2:
                with db_factory() as db:
                    audiobook.cancel(project_id, db)

        fake_backend.before = cancel_on_second_call
        with db_factory() as db:
            audiobook.start(project_id, [first_chapter_id], db)
        await _drain(queued_jobs)

        with db_factory() as db:
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)
            assert chapter.status == "paused"
            assert chapter.chunks_done == 2
            chunk_files = [audiobook.get_chunk_audio_path(c.id, db) for c in chapter.chunks[:2]]
            audiobook.update_project(project_id, AudiobookProjectUpdate(model_size="0.6B"), db)
            chapter = audiobook.get_chapter_detail(first_chapter_id, db)

        # Resuming would otherwise mix two voices in one chapter.
        assert chapter.status == "pending"
        assert chapter.chunks_done == 0
        assert all(c.status == "pending" and not c.has_audio for c in chapter.chunks)
        assert not any(path.exists() for path in chunk_files)


class TestStartupSweep:
    @pytest.mark.asyncio
    async def test_sweep_marks_active_jobs_interrupted_and_resume_works(self, db_factory, fake_backend, queued_jobs):
        project_id = _import_book(db_factory)
        with db_factory() as db:
            chapters = (
                db.query(AudiobookChapter)
                .filter_by(project_id=project_id)
                .order_by(AudiobookChapter.chapter_index)
                .all()
            )
            first_chapter_id = chapters[0].id
            chapters[0].status = "running"
            chapters[1].status = "queued"
            db.query(AudiobookProject).filter_by(id=project_id).update({"status": "running"})
            db.commit()

            swept = audiobook.sweep_interrupted_jobs(db)
            db.commit()
        assert swept == (2, 1)

        with db_factory() as db:
            detail = audiobook.get_project_detail(project_id, db)
        assert detail.status == "paused"
        assert [c.status for c in detail.chapters] == ["interrupted", "interrupted"]

        with db_factory() as db:
            audiobook.start(project_id, None, db)
        await _drain(queued_jobs)

        with db_factory() as db:
            detail = audiobook.get_project_detail(project_id, db)
            chunk_rows = db.query(AudiobookChunk).filter_by(chapter_id=first_chapter_id).all()
        assert detail.status == "completed"
        assert all(row.status == "done" for row in chunk_rows)


class TestMastering:
    def test_soft_limiter_never_reaches_full_scale(self):
        audio = np.linspace(-3.0, 3.0, 10001, dtype=np.float32)
        limited = audiobook._soft_limit(audio)
        ceiling = 10 ** (audiobook.LIMITER_CEILING_DB / 20)
        assert np.max(np.abs(limited)) <= ceiling + 1e-6
        # Below the knee the signal is untouched.
        quiet = np.array([0.1, -0.2, 0.5], dtype=np.float32)
        assert np.array_equal(audiobook._soft_limit(quiet), quiet)

    def test_assemble_inserts_pauses_and_matches_levels(self):
        loud = _tone(1.0) * 2.0
        soft = _tone(1.0) * 0.5
        out = audiobook._assemble([(loud, 500), (soft, 300), (_tone(0.5), 999)])
        expected = loud.size + soft.size + _tone(0.5).size + int(0.5 * 24000) + int(0.3 * 24000)
        assert out.size == expected
        gap = out[loud.size + 100 : loud.size + int(0.5 * 24000) - 100]
        assert np.all(gap == 0)
        # Level matching pulls both clips toward the median, within +-6 dB.
        loud_rms = audiobook._rms(out[1000 : loud.size - 1000])
        soft_start = loud.size + int(0.5 * 24000)
        soft_rms = audiobook._rms(out[soft_start + 1000 : soft_start + soft.size - 1000])
        assert loud_rms / soft_rms < 4.0
