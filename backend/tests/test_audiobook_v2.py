"""Tests for Audiobook Studio v2: per-chunk temperature, Whisper verification, stutter pauses,
stitch-time gaps, regenerate-dirty, the v2 endpoints and the schema migration.

A fake TTS backend renders each distinct chunk text as a tone of its own frequency, and a fake
QA module "transcribes" a take by finding that frequency again and reading the chunk text back
with evenly spaced word timestamps. No model is loaded.

Usage:
    python -m pytest backend/tests/test_audiobook_v2.py -v
"""

import asyncio
import io
import json
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import config
from backend.database import (
    AudiobookChunk,
    AudiobookProject,
    Base,
    VoiceProfile,
    session as db_session_module,
)
from backend.database.migrations import run_migrations
from backend.models import AudiobookProjectUpdate, AudiobookSettings, AudiobookTemperatureItem
from backend.services import audiobook, audiobook_qa

PROFILE_ID = "profile-1"
SR = audiobook.SAMPLE_RATE
SMALL_CHUNKS = {"target_chars": 120, "min_chars": 60, "max_chars": 200}

BOOK = {
    "Intro Expand": [
        "Welcome to the intro chapter of this course.",
        "In the intro chapter we look at why planning matters for every growing team.",
        "Before we start, we need to ev-evaluate how budgets connect strategy with daily work.",
        "Each intro example is short so that you can follow along without notes.",
        "Why does this matter? Imagine a team that never checks its numbers!",
        "It spends two hundred and fifty six dollars on eighty percent of one thousand units.",
        "The intro chapter closes with a quick recap of the main ideas.",
    ],
    "Second Part Expand": [
        "Welcome to the second part of this course.",
        "The second part builds a simple forecast from the ideas in the intro.",
        "The second part ends with a checklist you can reuse at work.",
    ],
}


def _docx_bytes(paragraphs: list[str]) -> bytes:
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
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for folder, paragraphs in BOOK.items():
            zf.writestr(f"book/{folder}/{folder.split()[0].lower()}.docx", _docx_bytes(paragraphs))
    return buffer.getvalue()


class ToneRegistry:
    """Gives every distinct chunk text its own tone frequency, so a take can be traced back to it."""

    def __init__(self):
        self.by_text: dict[str, float] = {}

    def freq(self, text: str) -> float:
        if text not in self.by_text:
            self.by_text[text] = 150.0 + 25.0 * len(self.by_text)
        return self.by_text[text]

    def text_for(self, audio: np.ndarray, sr: int) -> str:
        spectrum = np.abs(np.fft.rfft(audio))
        peak = np.fft.rfftfreq(audio.size, 1 / sr)[int(np.argmax(spectrum))]
        return min(self.by_text, key=lambda t: abs(self.by_text[t] - peak))


class ToneBackend:
    """Fake TTS: a tone of the chunk's own frequency, as long as the word count suggests."""

    supports_gen_kwargs = True

    def __init__(self, registry: ToneRegistry):
        self.registry = registry
        self.calls: list[dict] = []
        self.batch_calls: list[dict] = []
        self.supports_batch = False

    def _tone(self, text: str) -> np.ndarray:
        seconds = len(text.split()) / audiobook.WORDS_PER_SECOND
        t = np.arange(int(SR * seconds)) / SR
        return (0.3 * np.sin(2 * np.pi * self.registry.freq(text) * t)).astype(np.float32)

    async def generate(self, text, voice_prompt, language="en", seed=None, instruct=None, gen_kwargs=None):
        self.calls.append({"text": text, "seed": seed, "gen_kwargs": dict(gen_kwargs or {})})
        return self._tone(text), SR

    async def generate_batch(self, texts, voice_prompt, language="en", seed=None, gen_kwargs=None):
        self.batch_calls.append({"texts": list(texts), "gen_kwargs": dict(gen_kwargs or {})})
        for item in texts:
            self.calls.append({"text": item, "seed": seed, "gen_kwargs": dict(gen_kwargs or {}), "batch": True})
        return [(self._tone(item), SR) for item in texts]


class FakeQA:
    """Stands in for ``audiobook_qa``: reads the chunk text back with evenly spaced word timestamps."""

    WhisperUnavailableError = audiobook_qa.WhisperUnavailableError
    Transcript = audiobook_qa.Transcript

    def __init__(self, registry: ToneRegistry):
        self.registry = registry
        self.calls: list[str] = []
        self.garble: dict[str, int] = {}  # text -> how many more calls return a wrong transcript
        self.no_break: dict[str, int] = {}  # text -> how many more takes have no clean stutter break
        self.not_found = False  # the corrected word is never in the transcript
        self.search_error = False  # the break search raises
        self.cut_calls = 0
        self.unavailable = False
        self.unloads = 0
        self.loaded = False

    def stutter_cut_points(self, transcript, stutters, sr, *, text=None, audio=None, transcribe=None):
        """Tone takes have no quiet breaks to find, so use Whisper timing (the no-``transcribe`` path)."""
        self.cut_calls += 1
        assert transcribe is not None  # the service always asks for the acoustic search
        if self.search_error:
            raise RuntimeError("CUDA out of memory")
        if self.no_break.get(text, 0) > 0:
            self.no_break[text] -= 1
            return [], [f"Stutter: {audiobook_qa.NO_BREAK_WARNING}"] * len(stutters)
        if self.not_found:
            return [], ["Stutter: corrected word not found in transcript"] * len(stutters)
        return audiobook_qa.stutter_cut_points(transcript, stutters, sr, text=text, audio=audio)

    def transcribe_words(self, audio, sr, language=None):
        if self.unavailable:
            raise self.WhisperUnavailableError("offline")
        self.loaded = True
        script = self.registry.text_for(np.asarray(audio, dtype=np.float32), sr)
        self.calls.append(script)
        words = script.split()
        if self.garble.get(script, 0) > 0:
            self.garble[script] -= 1
            words = ["banana"] * len(words)
        step = (len(audio) / sr) / max(1, len(words))
        return audiobook_qa.Transcript(
            text=" ".join(words),
            words=[audiobook_qa.Word(text=w, start=i * step, end=(i + 1) * step) for i, w in enumerate(words)],
        )

    def is_loaded(self):
        return self.loaded

    def unload(self):
        self.unloads += 1
        self.loaded = False


@pytest.fixture
def db_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(db_session_module, "SessionLocal", factory)
    for state in (audiobook._cancelled_chapters, audiobook._running_chapter_jobs, audiobook._running_chunk_jobs):
        state.clear()
    audiobook._chunk_waiters.clear()
    audiobook._current_chunk.clear()
    yield factory
    engine.dispose()


@pytest.fixture
def registry():
    return ToneRegistry()


@pytest.fixture
def backend(monkeypatch, registry):
    tone_backend = ToneBackend(registry)

    async def _load_model(engine, model_size):
        return None

    async def _build_voice_prompt(tts_backend, ctx):
        return {"fake": True}

    monkeypatch.setattr(audiobook, "_resolve_backend", lambda engine: tone_backend)
    monkeypatch.setattr(audiobook, "_load_model", _load_model)
    monkeypatch.setattr(audiobook, "_build_voice_prompt", _build_voice_prompt)
    monkeypatch.setattr(audiobook, "_release_memory", lambda tts_backend: None)
    return tone_backend


@pytest.fixture
def fake_qa(monkeypatch, registry):
    qa = FakeQA(registry)
    monkeypatch.setattr(audiobook, "qa", qa)
    return qa


@pytest.fixture
def queued_jobs(monkeypatch):
    jobs: list[tuple[str, object]] = []
    monkeypatch.setattr(audiobook.task_queue, "enqueue_generation", lambda job_id, coro: jobs.append((job_id, coro)))
    monkeypatch.setattr(audiobook.task_queue, "cancel_generation", lambda job_id: None)
    return jobs


async def _drain(jobs: list) -> None:
    while jobs:
        _job_id, coro = jobs.pop(0)
        await coro


def _import_book(factory, settings: dict | None = None) -> str:
    with factory() as db:
        db.add(VoiceProfile(id=PROFILE_ID, name="Narrator", language="en"))
        db.commit()
    project_id = audiobook.import_zip(_book_zip(), "book.zip", profile_id=PROFILE_ID)
    with factory() as db:
        audiobook.update_project(project_id, AudiobookProjectUpdate(settings={**SMALL_CHUNKS, **(settings or {})}), db)
    return project_id


def _first_chapter(factory, project_id: str):
    with factory() as db:
        chapter_id = audiobook.get_project_detail(project_id, db).chapters[0].id
        return audiobook.get_chapter_detail(chapter_id, db)


async def _generate_first_chapter(factory, project_id: str, jobs: list):
    chapter = _first_chapter(factory, project_id)
    with factory() as db:
        audiobook.start(project_id, [chapter.id], db)
    await _drain(jobs)
    return _first_chapter(factory, project_id)


def _stitched_duration(chapter, settings: AudiobookSettings) -> float:
    """Expected chapter length: takes + boundary gaps + one stutter pause per cut."""
    gaps = {"sentence": settings.sentence_gap_ms, "paragraph": settings.paragraph_gap_ms}
    gaps["heading"] = settings.heading_gap_ms
    gap_ms = sum(gaps.get(c.boundary, 0) for c in chapter.chunks[:-1])
    stutter_ms = settings.stutter_pause_ms * sum(c.stutter_cuts_count or 0 for c in chapter.chunks)
    return sum(c.duration for c in chapter.chunks) + (gap_ms + stutter_ms) / 1000


class TestTemperaturePresets:
    def test_import_presets_temperatures_and_boundaries(self, db_factory):
        project_id = _import_book(db_factory)
        chapter = _first_chapter(db_factory, project_id)
        settings = AudiobookSettings()
        assert chapter.chunks[-1].boundary == "end"
        assert {c.boundary for c in chapter.chunks[:-1]} <= {"sentence", "paragraph", "heading"}
        for chunk in chapter.chunks:
            assert chunk.temperature == chunk.auto_temperature
            assert settings.temperature_min <= chunk.temperature <= settings.temperature_max
            assert chunk.temperature_note
            assert chunk.effective_temperature == chunk.temperature
            assert not chunk.temperature_locked and not chunk.is_dirty
        assert len({c.temperature for c in chapter.chunks}) > 1  # not monotone
        calc = next(c for c in chapter.chunks if "fifty six dollars" in c.text)
        assert calc.temperature < settings.temperature_base
        assert "calc-heavy" in calc.temperature_note or "numbers" in calc.temperature_note

    def test_auto_temperature_off_clears_presets(self, db_factory):
        project_id = _import_book(db_factory)
        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings={"auto_temperature": False}), db)
        chapter = _first_chapter(db_factory, project_id)
        assert all(c.temperature is None and c.auto_temperature is None for c in chapter.chunks)
        assert all(c.effective_temperature == 0.9 for c in chapter.chunks)

    def test_put_temperatures_locks_and_null_unlocks(self, db_factory):
        project_id = _import_book(db_factory)
        chapter = _first_chapter(db_factory, project_id)
        first, second = chapter.chunks[0], chapter.chunks[1]
        with db_factory() as db:
            detail = audiobook.set_chunk_temperatures(
                chapter.id,
                [AudiobookTemperatureItem(chunk_id=first.id, temperature=1.12)],
                db,
            )
        assert detail.chunks[0].temperature == 1.12 and detail.chunks[0].temperature_locked
        # A settings change re-runs the pass but leaves locked chunks alone.
        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings={"expressiveness": 0.0}), db)
            detail = audiobook.get_chapter_detail(chapter.id, db)
        assert detail.chunks[0].temperature == 1.12
        assert all(c.temperature == 0.9 for c in detail.chunks[1:])
        with db_factory() as db:
            detail = audiobook.set_chunk_temperatures(
                chapter.id,
                [AudiobookTemperatureItem(chunk_id=first.id, temperature=None)],
                db,
            )
        assert detail.chunks[0].temperature == 0.9 and not detail.chunks[0].temperature_locked
        with db_factory() as db, pytest.raises(audiobook.AudiobookNotFoundError):
            other = audiobook.get_project_detail(project_id, db).chapters[1].id
            audiobook.set_chunk_temperatures(other, [AudiobookTemperatureItem(chunk_id=second.id, temperature=1.0)], db)

    def test_old_settings_json_loads_with_v2_defaults(self, db_factory):
        project_id = _import_book(db_factory)
        v1 = {"target_chars": 300, "sentence_gap_ms": 250, "paragraph_gap_ms": 450, "heading_gap_ms": 800}
        custom = {"target_chars": 300, "sentence_gap_ms": 400, "paragraph_gap_ms": 450, "heading_gap_ms": 800}
        with db_factory() as db:
            project = db.query(AudiobookProject).filter_by(id=project_id).one()
            project.settings = json.dumps(v1)
            db.commit()
            settings = audiobook.get_project_detail(project_id, db).settings
            assert settings.target_chars == 300
            assert (settings.sentence_gap_ms, settings.paragraph_gap_ms, settings.heading_gap_ms) == (550, 850, 1300)
            assert settings.stutter_pause_ms == 300 and settings.verify_with_whisper and settings.auto_temperature
            project.settings = json.dumps(custom)  # a user-chosen gap is kept
            db.commit()
            assert audiobook.get_project_detail(project_id, db).settings.sentence_gap_ms == 400


class TestGeneration:
    @pytest.mark.asyncio
    async def test_per_chunk_temperature_reaches_gen_kwargs(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        chapter = _first_chapter(db_factory, project_id)
        with db_factory() as db:
            audiobook.set_chunk_temperatures(
                chapter.id, [AudiobookTemperatureItem(chunk_id=chapter.chunks[1].id, temperature=1.2)], db
            )
        expected = {c.text: c.effective_temperature for c in _first_chapter(db_factory, project_id).chunks}
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)

        assert chapter.status == "completed"
        assert {call["text"]: call["gen_kwargs"]["temperature"] for call in backend.calls} == expected
        assert chapter.chunks[1].temperature_used == 1.2
        assert all(c.temperature_used == c.effective_temperature and not c.is_dirty for c in chapter.chunks)
        assert chapter.dirty_count == 0
        assert all(c.wer == 0.0 for c in chapter.chunks)
        assert chapter.avg_wer == 0.0
        assert fake_qa.unloads >= 1  # the verification model is freed when the job ends

    @pytest.mark.asyncio
    async def test_project_temperature_then_model_default(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory, {"auto_temperature": False, "temperature": 0.8})
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        assert {call["gen_kwargs"]["temperature"] for call in backend.calls} == {0.8}
        assert all(c.temperature_used == 0.8 for c in chapter.chunks)

        backend.calls.clear()
        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings={"temperature": None}), db)
            second = audiobook.get_project_detail(project_id, db).chapters[1].id
            audiobook.start(project_id, [second], db)
        await _drain(queued_jobs)
        assert backend.calls and all("temperature" not in call["gen_kwargs"] for call in backend.calls)
        with db_factory() as db:
            chunks = audiobook.get_chapter_detail(second, db).chunks
        assert all(c.temperature_used == 0.9 for c in chunks)

    @pytest.mark.asyncio
    async def test_batches_never_mix_temperatures(self, db_factory, backend, fake_qa, queued_jobs):
        backend.supports_batch = True
        project_id = _import_book(db_factory, {"batch_size": 4, "auto_temperature": False, "temperature": 0.85})
        chapter = _first_chapter(db_factory, project_id)
        assert len(chapter.chunks) >= 5
        locked = [AudiobookTemperatureItem(chunk_id=c.id, temperature=1.0) for c in chapter.chunks[2:4]]
        with db_factory() as db:
            chapter = audiobook.set_chunk_temperatures(chapter.id, locked, db)
        await _generate_first_chapter(db_factory, project_id, queued_jobs)

        temperatures = {c.text: c.effective_temperature for c in chapter.chunks}
        assert [len(batch["texts"]) for batch in backend.batch_calls][:2] == [2, 2]
        for batch in backend.batch_calls:
            assert {temperatures[t] for t in batch["texts"]} == {batch["gen_kwargs"]["temperature"]}
        assert backend.batch_calls[1]["gen_kwargs"]["temperature"] == 1.0
        assert sorted(call["text"] for call in backend.calls) == sorted(temperatures)

    def test_group_work_splits_on_temperature(self):
        def work(i, temperature):
            return audiobook._ChunkWork(str(i), i, "x", 100, i, 1.0, temperature)

        items = [work(0, 0.9), work(1, 0.9), work(2, 0.9), work(3, 1.0), work(4, 1.0), work(5, 0.9)]
        groups = audiobook._group_work(items, 2)
        assert [[w.chunk_index for w in g] for g in groups] == [[0, 1], [2], [3, 4], [5]]
        assert [[w.chunk_index for w in g] for g in audiobook._group_work(items, 1)] == [[i] for i in range(6)]

    @pytest.mark.asyncio
    async def test_high_wer_take_is_retried_with_next_seed(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        target = _first_chapter(db_factory, project_id).chunks[1]
        fake_qa.garble[target.text] = 1
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)

        assert chapter.status == "completed"
        retried = chapter.chunks[1]
        assert retried.attempts == 2
        assert retried.error is None and retried.wer == 0.0
        seeds = [call["seed"] for call in backend.calls if call["text"] == target.text]
        assert seeds == [target.seed, target.seed + audiobook.RETRY_SEED_STEP]
        assert retried.seed == target.seed + audiobook.RETRY_SEED_STEP

    @pytest.mark.asyncio
    async def test_best_take_kept_when_every_take_fails_wer(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        target = _first_chapter(db_factory, project_id).chunks[1]
        fake_qa.garble[target.text] = 99
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)

        assert chapter.status == "completed"
        kept = chapter.chunks[1]
        assert kept.status == "done" and kept.has_audio
        assert kept.attempts == 3
        assert kept.wer > 0.9
        assert kept.error and kept.error.startswith("Kept best of 3 take(s): Whisper WER ")
        assert kept.error.endswith("% > 15%")

    @pytest.mark.asyncio
    async def test_stutter_without_clean_break_is_retried(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        target = next(c for c in _first_chapter(db_factory, project_id).chunks if c.stutter_count)
        fake_qa.no_break[target.text] = 1
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)

        retried = next(c for c in chapter.chunks if c.id == target.id)
        assert retried.attempts == 2 and retried.error is None
        assert retried.stutter_cuts_count == 1
        seeds = [call["seed"] for call in backend.calls if call["text"] == target.text]
        assert seeds == [target.seed, target.seed + audiobook.RETRY_SEED_STEP]

    @pytest.mark.asyncio
    async def test_best_take_kept_when_no_take_has_a_clean_break(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        target = next(c for c in _first_chapter(db_factory, project_id).chunks if c.stutter_count)
        fake_qa.no_break[target.text] = 99
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)

        assert chapter.status == "completed"
        kept = next(c for c in chapter.chunks if c.id == target.id)
        assert kept.status == "done" and kept.has_audio and kept.attempts == 3
        assert kept.stutter_cuts_count == 0 and kept.wer == 0.0
        assert kept.error == "Kept best of 3 take(s): 1 stutter(s) without a clean break for the pause"

    @pytest.mark.asyncio
    async def test_missing_break_is_not_retried_with_pauses_off(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory, {"stutter_pause_ms": 0})
        target = next(c for c in _first_chapter(db_factory, project_id).chunks if c.stutter_count)
        fake_qa.no_break[target.text] = 99
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        kept = next(c for c in chapter.chunks if c.id == target.id)
        assert kept.attempts == 1 and kept.error is None

    @pytest.mark.asyncio
    async def test_corrected_word_not_found_is_not_retried(self, db_factory, backend, fake_qa, queued_jobs):
        fake_qa.not_found = True  # e.g. a name Whisper always spells differently
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        kept = next(c for c in chapter.chunks if c.stutter_count)
        assert kept.attempts == 1 and kept.error is None and kept.stutter_cuts_count == 0

    @pytest.mark.asyncio
    async def test_failed_break_search_leaves_cuts_for_the_next_stitch(
        self, db_factory, backend, fake_qa, queued_jobs
    ):
        fake_qa.search_error = True
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        target = next(c for c in chapter.chunks if c.stutter_count)
        assert target.attempts == 1 and target.error is None
        assert target.stutter_cuts_count is None  # unknown, not "no pauses"

        fake_qa.search_error = False
        with db_factory() as db:
            after = await audiobook.restitch(chapter.id, db)
        assert next(c for c in after.chunks if c.id == target.id).stutter_cuts_count == 1

    def test_take_rank_prefers_wer_pass_then_fewer_misses(self):
        settings = AudiobookSettings()

        def analysis(wer, misses):
            return audiobook._TakeAnalysis(transcript="", wer=wer, cuts=[], stutter_misses=misses)

        ranked = sorted(
            [analysis(0.6, 0), analysis(0.2, 1), analysis(0.02, 1), analysis(0.01, 2), analysis(0.0, 1)],
            key=lambda a: audiobook._take_rank(a, settings),
        )
        # Among WER failures the lowest WER wins, whatever its stutter misses.
        assert [(a.wer, a.stutter_misses) for a in ranked] == [(0.0, 1), (0.02, 1), (0.01, 2), (0.2, 1), (0.6, 0)]

    @pytest.mark.asyncio
    async def test_whisper_unavailable_skips_verification(self, db_factory, backend, fake_qa, queued_jobs):
        fake_qa.unavailable = True
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        assert chapter.status == "completed"
        assert all(c.wer is None and c.attempts == 1 for c in chapter.chunks)
        stutter_chunk = next(c for c in chapter.chunks if c.stutter_count)
        assert stutter_chunk.stutter_cuts_count is None  # not analysed; retried at the next stitch
        assert chapter.avg_wer is None

    @pytest.mark.asyncio
    async def test_whisper_runs_in_a_worker_thread(self, db_factory, backend, fake_qa, queued_jobs, monkeypatch):
        threads = []
        real = asyncio.to_thread

        async def spy(func, *args, **kwargs):
            threads.append(getattr(func, "__name__", ""))
            return await real(func, *args, **kwargs)

        monkeypatch.setattr(audiobook.asyncio, "to_thread", spy)
        project_id = _import_book(db_factory)
        await _generate_first_chapter(db_factory, project_id, queued_jobs)
        assert "transcribe_words" in threads
        assert "stutter_cut_points" in threads  # it transcribes clips: never on the event loop
        assert fake_qa.cut_calls >= 1


class TestStitching:
    @pytest.mark.asyncio
    async def test_stutter_cuts_stored_and_silence_inserted(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        settings = AudiobookSettings()

        stutter_chunk = next(c for c in chapter.chunks if c.stutter_count)
        assert "ev... evaluate" in stutter_chunk.text
        assert stutter_chunk.stutter_count == 1 and stutter_chunk.stutter_cuts_count == 1
        assert all(c.stutter_cuts_count == 0 for c in chapter.chunks if not c.stutter_count)
        with db_factory() as db:
            cuts = json.loads(db.query(AudiobookChunk).filter_by(id=stutter_chunk.id).one().stutter_cuts)
            wav = audiobook.get_chapter_audio_path(chapter.id, "wav", db)
        # The fake transcript places "evaluate" at its word slot; the cut sits just before it.
        words = stutter_chunk.text.split()
        slot = stutter_chunk.duration / len(words)
        expected = (words.index("evaluate") * slot - audiobook_qa.CUT_LEAD_SECONDS) * SR
        assert abs(cuts[0] - expected) <= SR * 0.01

        info = sf.info(str(wav))
        assert info.duration == pytest.approx(_stitched_duration(chapter, settings), abs=0.01)
        audio, _ = sf.read(str(wav), dtype="float32")
        start = int(round(stutter_chunk.offset_seconds * SR)) + cuts[0]
        fade = int(SR * audiobook.STUTTER_FADE_MS / 1000)
        pause = int(SR * settings.stutter_pause_ms / 1000)
        assert np.all(audio[start + 2 : start + pause - 2] == 0)
        assert np.any(audio[start - fade - 200 : start - fade] != 0)
        assert np.any(audio[start + pause + fade : start + pause + fade + 200] != 0)

    @pytest.mark.asyncio
    async def test_restitch_with_new_gaps_changes_duration_without_regeneration(
        self, db_factory, backend, fake_qa, queued_jobs
    ):
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        calls = len(backend.calls)
        before = chapter.duration
        boundaries = [c.boundary for c in chapter.chunks[:-1]]
        assert chapter.chunks[0].offset_seconds == 0.0
        assert [c.offset_seconds for c in chapter.chunks] == sorted(c.offset_seconds for c in chapter.chunks)

        new_gaps = {"sentence_gap_ms": 700, "paragraph_gap_ms": 1000, "heading_gap_ms": 2000, "stutter_pause_ms": 0}
        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings=new_gaps), db)
            after = await audiobook.restitch(chapter.id, db)

        old = AudiobookSettings()
        delta_ms = sum(
            new_gaps[f"{b}_gap_ms"] - getattr(old, f"{b}_gap_ms") for b in boundaries
        ) - old.stutter_pause_ms * sum(c.stutter_cuts_count or 0 for c in chapter.chunks)
        assert after.duration - before == pytest.approx(delta_ms / 1000, abs=0.01)
        assert len(backend.calls) == calls
        assert [c.pause_after_ms for c in after.chunks[:-1]] == [new_gaps[f"{b}_gap_ms"] for b in boundaries]
        assert after.chunks[-1].pause_after_ms == 0
        second = after.chunks[1]
        assert second.offset_seconds == pytest.approx(
            after.chunks[0].duration + after.chunks[0].pause_after_ms / 1000, abs=0.001
        )

    @pytest.mark.asyncio
    async def test_restitch_computes_missing_cuts_once(self, db_factory, backend, fake_qa, queued_jobs):
        # Generated without verification and without pauses: like a pre-v2 chapter.
        project_id = _import_book(db_factory, {"verify_with_whisper": False, "stutter_pause_ms": 0})
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        assert fake_qa.calls == []
        stutter_chunk = next(c for c in chapter.chunks if c.stutter_count)
        assert stutter_chunk.stutter_cuts_count is None

        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings={"stutter_pause_ms": 400}), db)
            after = await audiobook.restitch(chapter.id, db)
        assert fake_qa.calls == [stutter_chunk.text]  # only the chunk with a stutter
        refreshed = next(c for c in after.chunks if c.id == stutter_chunk.id)
        assert refreshed.stutter_cuts_count == 1
        assert after.duration - chapter.duration == pytest.approx(0.4, abs=0.01)

        with db_factory() as db:
            await audiobook.restitch(chapter.id, db)
        assert len(fake_qa.calls) == 1  # persisted, not recomputed

    def test_assemble_inserts_stutter_pauses(self):
        tone = np.full(SR, 0.5, dtype=np.float32)
        offsets: list[float] = []
        out = audiobook._assemble(
            [(tone, 500, [SR // 2, 0, SR * 5]), (tone, 999)],
            stutter_pause_ms=250,
            offsets=offsets,
        )
        pause = SR // 4
        assert out.size == 2 * SR + SR // 2 + pause  # invalid cuts (0, beyond the end) are ignored
        assert np.all(out[SR // 2 : SR // 2 + pause] == 0)
        assert offsets == [0.0, pytest.approx((SR + pause + SR // 2) / SR)]


class TestRegenerateDirty:
    @pytest.mark.asyncio
    async def test_only_dirty_chunks_regenerate(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        chapter = await _generate_first_chapter(db_factory, project_id, queued_jobs)
        target = chapter.chunks[2]
        with db_factory() as db:
            detail = audiobook.set_chunk_temperatures(
                chapter.id, [AudiobookTemperatureItem(chunk_id=target.id, temperature=1.15)], db
            )
        assert detail.dirty_count == 1 and detail.chunks[2].is_dirty
        with db_factory() as db:
            assert audiobook.get_project_detail(project_id, db).chapters[0].dirty_count == 1

        calls = len(backend.calls)
        with db_factory() as db:
            queued = audiobook.regenerate_dirty(chapter.id, db)
            assert queued.status == "queued"
            assert queued.chunks[2].status == "pending" and queued.chunks[2].has_audio  # old take kept
            with pytest.raises(audiobook.AudiobookConflictError):
                audiobook.regenerate_dirty(chapter.id, db)
        await _drain(queued_jobs)

        new_calls = backend.calls[calls:]
        assert [call["text"] for call in new_calls] == [target.text]
        assert new_calls[0]["gen_kwargs"]["temperature"] == 1.15
        assert new_calls[0]["seed"] == target.seed
        after = _first_chapter(db_factory, project_id)
        assert after.status == "completed" and after.dirty_count == 0
        assert after.chunks[2].temperature_used == 1.15

    @pytest.mark.asyncio
    async def test_settings_change_marks_generated_chunks_dirty(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        await _generate_first_chapter(db_factory, project_id, queued_jobs)
        with db_factory() as db:
            audiobook.update_project(project_id, AudiobookProjectUpdate(settings={"temperature_base": 1.0}), db)
        chapter = _first_chapter(db_factory, project_id)
        assert chapter.status == "completed"  # nothing regenerates automatically
        assert chapter.dirty_count == len(chapter.chunks)

    def test_nothing_dirty_is_a_no_op(self, db_factory, queued_jobs):
        project_id = _import_book(db_factory)
        chapter = _first_chapter(db_factory, project_id)
        with db_factory() as db:
            detail = audiobook.regenerate_dirty(chapter.id, db)
        assert detail.status == "pending"
        assert queued_jobs == []


def _strip_v2_presets(factory, project_id: str) -> None:
    """Make a project look like it was imported before v2: no presets, no temperature_used."""
    with factory() as db:
        chapter_ids = [c.id for c in audiobook.get_project_detail(project_id, db).chapters]
        db.query(AudiobookChunk).filter(AudiobookChunk.chapter_id.in_(chapter_ids)).update(
            {"temperature": None, "auto_temperature": None, "temperature_note": None, "temperature_used": None},
            synchronize_session=False,
        )
        db.commit()


class TestUpgradeFromV1:
    @pytest.mark.asyncio
    async def test_pre_v2_chapter_gets_presets_before_generation(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory)
        presets = {c.text: c.temperature for c in _first_chapter(db_factory, project_id).chunks}
        _strip_v2_presets(db_factory, project_id)
        with db_factory() as db:
            chapter_id = audiobook.get_project_detail(project_id, db).chapters[0].id
            audiobook.start(project_id, [chapter_id], db)  # queued: the detail view leaves it alone
        await _drain(queued_jobs)

        assert {call["text"]: call["gen_kwargs"]["temperature"] for call in backend.calls} == presets
        chapter = _first_chapter(db_factory, project_id)
        assert all(c.temperature == c.auto_temperature == c.temperature_used for c in chapter.chunks)
        assert chapter.dirty_count == 0

    def test_detail_view_presets_pending_chunks_only(self, db_factory):
        project_id = _import_book(db_factory)
        presets = [c.temperature for c in _first_chapter(db_factory, project_id).chunks]
        _strip_v2_presets(db_factory, project_id)
        with db_factory() as db:
            first = audiobook.get_project_detail(project_id, db).chapters[0].id
            done = db.query(AudiobookChunk).filter_by(chapter_id=first, chunk_index=0).one()
            done.status, done.audio_path = "done", "x.wav"
            db.commit()
        chapter = _first_chapter(db_factory, project_id)
        assert chapter.chunks[0].temperature is None  # finished take untouched
        assert not chapter.chunks[0].is_dirty
        assert [c.temperature for c in chapter.chunks[1:]] == presets[1:]
        with db_factory() as db:  # persisted
            assert db.query(AudiobookChunk).filter_by(id=chapter.chunks[1].id).one().auto_temperature == presets[1]

    @pytest.mark.asyncio
    async def test_v1_takes_with_project_temperature_are_not_dirty(self, db_factory, backend, fake_qa, queued_jobs):
        project_id = _import_book(db_factory, {"auto_temperature": False, "temperature": 0.7})
        await _generate_first_chapter(db_factory, project_id, queued_jobs)
        _strip_v2_presets(db_factory, project_id)
        chapter = _first_chapter(db_factory, project_id)
        assert all(c.temperature_used is None for c in chapter.chunks)
        assert chapter.dirty_count == 0
        assert not any(c.is_dirty for c in chapter.chunks)

    @pytest.mark.asyncio
    async def test_release_qa_waits_for_other_users(self, fake_qa):
        fake_qa.loaded = True
        with audiobook._using_qa():
            await audiobook._release_qa()
            assert fake_qa.unloads == 0
        await audiobook._release_qa()
        assert fake_qa.unloads == 1
        assert audiobook._qa_users == 0


class TestEndpoints:
    @pytest.fixture
    def client(self, db_factory, queued_jobs):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from backend.database import get_db
        from backend.routes.audiobook import router

        app = FastAPI()
        app.include_router(router)

        def _db():
            db = db_factory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _db
        return TestClient(app)

    def test_temperature_endpoints(self, db_factory, client, queued_jobs):
        project_id = _import_book(db_factory)
        chapter = _first_chapter(db_factory, project_id)
        chunk_id = chapter.chunks[0].id

        response = client.put(
            f"/audiobook/chapters/{chapter.id}/temperatures",
            json={"items": [{"chunk_id": chunk_id, "temperature": 1.1}]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["chunks"][0]["temperature"] == 1.1 and body["chunks"][0]["temperature_locked"] is True
        for key in ("dirty_count", "avg_wer"):
            assert key in body
        for key in (
            "boundary", "auto_temperature", "temperature_note", "temperature_used", "effective_temperature",
            "is_dirty", "wer", "transcript", "stutter_count", "stutter_cuts_count", "offset_seconds",
        ):  # fmt: skip
            assert key in body["chunks"][0]

        bad = client.put(
            f"/audiobook/chapters/{chapter.id}/temperatures",
            json={"items": [{"chunk_id": "nope", "temperature": 1.0}]},
        )
        assert bad.status_code == 404
        assert client.post(f"/audiobook/chapters/{chapter.id}/auto-temperature").status_code == 200
        assert client.post(f"/audiobook/chapters/{chapter.id}/regenerate-dirty").status_code == 200
        with db_factory() as db:
            audiobook.start(project_id, [chapter.id], db)
        assert client.post(f"/audiobook/chapters/{chapter.id}/regenerate-dirty").status_code == 409
        for _job_id, coro in queued_jobs:
            coro.close()

    def test_settings_validation(self, db_factory, client):
        project_id = _import_book(db_factory)
        response = client.patch(
            f"/audiobook/projects/{project_id}",
            json={"settings": {"temperature_min": 1.2, "temperature_max": 0.8}},
        )
        assert response.status_code == 400
        response = client.patch(f"/audiobook/projects/{project_id}", json={"settings": {"max_wer": 0.3}})
        assert response.status_code == 200 and response.json()["settings"]["max_wer"] == 0.3


class TestQAModule:
    @pytest.fixture(autouse=True)
    def fresh_state(self, monkeypatch):
        monkeypatch.setattr(audiobook_qa, "_pipeline", None)
        monkeypatch.setattr(audiobook_qa, "_load_error", None)
        monkeypatch.setattr(audiobook_qa, "_load_failed_at", 0.0)
        monkeypatch.setattr(audiobook_qa, "_warned", False)

    def test_transcribe_words_with_fake_pipeline(self, monkeypatch):
        seen = {}

        def fake_pipeline(inputs, **kwargs):
            seen.update(kwargs, samples=inputs["raw"].size, rate=inputs["sampling_rate"])
            # Shape of transformers' Whisper output with return_timestamps="word".
            return {
                "text": " We ev, evaluate it.",
                "chunks": [
                    {"text": " We", "timestamp": (0.0, 0.2)},
                    {"text": " ev,", "timestamp": (0.2, 0.5)},
                    {"text": " evaluate", "timestamp": (0.7, 1.2)},
                    {"text": " it.", "timestamp": (1.2, None)},
                ],
            }

        loads = []
        monkeypatch.setattr(audiobook_qa, "_load_pipeline", lambda: loads.append(1) or fake_pipeline)
        audio = np.zeros(24000, dtype=np.float32)
        transcript = audiobook_qa.transcribe_words(audio, 24000, "en")
        audiobook_qa.transcribe_words(audio, 24000)

        assert loads == [1]  # lazy singleton
        assert seen["samples"] == 16000 and seen["rate"] == 16000
        assert seen["return_timestamps"] == "word" and seen["chunk_length_s"] == 30
        assert transcript.text == "We ev, evaluate it."
        assert [(w.text, w.start, w.end) for w in transcript.words] == [
            ("We", 0.0, 0.2),
            ("ev,", 0.2, 0.5),
            ("evaluate", 0.7, 1.2),
            ("it.", 1.2, 1.2),
        ]
        assert audiobook_qa.is_loaded()
        audiobook_qa.unload()
        assert not audiobook_qa.is_loaded()

    def test_load_failure_is_not_fatal_and_not_retried_at_once(self, monkeypatch):
        attempts = []

        def broken():
            attempts.append(1)
            raise OSError("offline")

        monkeypatch.setattr(audiobook_qa, "_load_pipeline", broken)
        audio = np.ones(1600, dtype=np.float32)
        for _ in range(3):
            with pytest.raises(audiobook_qa.WhisperUnavailableError, match="offline"):
                audiobook_qa.transcribe_words(audio, 16000)
        assert attempts == [1]
        monkeypatch.setattr(audiobook_qa, "_load_failed_at", -audiobook_qa.LOAD_RETRY_SECONDS * 2)
        with pytest.raises(audiobook_qa.WhisperUnavailableError):
            audiobook_qa.transcribe_words(audio, 16000)
        assert attempts == [1, 1]

    @staticmethod
    def _transcript(*words: tuple[str, float]) -> audiobook_qa.Transcript:
        items = [audiobook_qa.Word(text=w, start=s, end=s + 0.3) for w, s in words]
        return audiobook_qa.Transcript(text=" ".join(w for w, _ in words), words=items)

    def test_cut_before_corrected_word(self):
        from backend.utils.script_text import find_stutters

        text = "We ev... evaluate it and con... consider it."
        transcript = self._transcript(
            ("We", 0.0), ("ev...", 0.3), ("Evaluate", 1.0), ("it", 1.5), ("and", 1.8), ("considr", 2.4), ("it", 3.0)
        )
        cuts, warnings = audiobook_qa.stutter_cut_points(transcript, find_stutters(text), 1000, text=text)
        assert cuts == [980, 2380]  # similarity >= 0.8 accepts the misspelt "considr"
        assert warnings == []

    def test_glued_and_missing_matches_are_rejected(self):
        from backend.utils.script_text import find_stutters

        text = "We ev... evaluate it. Then con... consider it."
        glued = self._transcript(("We", 0.0), ("evevaluate", 0.4), ("it", 1.0), ("Then", 1.3), ("consider", 2.0))
        cuts, warnings = audiobook_qa.stutter_cut_points(glued, find_stutters(text), 1000, text=text)
        assert cuts == [1980]
        assert len(warnings) == 1 and "glued" in warnings[0]

        missing = self._transcript(("We", 0.0), ("ev", 0.3), *[(f"w{i}", 0.5 + i * 0.1) for i in range(8)])
        cuts, warnings = audiobook_qa.stutter_cut_points(missing, find_stutters("We ev... evaluate."), 1000)
        assert cuts == [] and "not found" in warnings[0]

    def test_alignment_skips_earlier_occurrences(self):
        from backend.utils.script_text import find_stutters

        words = "We evaluate plans every week and then we try to remember what to ev... evaluate next".split()
        text = " ".join(words)
        transcript = self._transcript(*[(w, i * 0.5) for i, w in enumerate(words)])
        cuts, _ = audiobook_qa.stutter_cut_points(transcript, find_stutters(text), 100, text=text)
        assert cuts == [int((words.index("evaluate", 3) * 0.5 - 0.02) * 100)]

    @pytest.mark.parametrize(
        "text",
        [
            "Let us th... the end.",
            "I need to rememb... remember this.",
            "Then we evalua... evaluate it.",
            "Thi... this is it.",
            "We ev... evaluate it.",
        ],
    )
    def test_fragment_token_is_never_the_corrected_word(self, text):
        from backend.utils.script_text import find_stutters

        words = text.split()
        stutter = find_stutters(text)[0]
        transcript = self._transcript(*[(w, i * 0.5) for i, w in enumerate(words)])
        cuts, warnings = audiobook_qa.stutter_cut_points(transcript, [stutter], 1000, text=text)
        corrected = next(i for i, w in enumerate(words) if w.strip(".").lower() == stutter.word.lower())
        assert cuts == [int((corrected * 0.5 - audiobook_qa.CUT_LEAD_SECONDS) * 1000)]
        assert warnings == []

    def test_refine_cut_prefers_nearest_quiet_point(self):
        sr = 1000
        audio = np.full(1000, 0.5, dtype=np.float32)
        audio[400:440] = 0.0  # a gap just before the estimate
        assert 400 <= audiobook_qa.refine_cut(audio, 450, sr) <= 440
        assert audiobook_qa.refine_cut(np.full(1000, 0.5, dtype=np.float32), 450, sr) in range(445, 456)

    def test_service_import_is_cheap(self):
        import subprocess

        code = (
            "import sys; import backend.services.audiobook, backend.services.audiobook_qa; "
            "print('torch' in sys.modules, 'transformers' in sys.modules)"
        )
        root = Path(__file__).parent.parent.parent
        out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip().endswith("False False")


V1_CHUNKS_SQL = """
CREATE TABLE audiobook_chunks (
    id VARCHAR PRIMARY KEY, chapter_id VARCHAR NOT NULL, chunk_index INTEGER NOT NULL, text TEXT NOT NULL,
    kind VARCHAR NOT NULL, pause_after_ms INTEGER NOT NULL, max_new_tokens INTEGER, seed INTEGER,
    status VARCHAR NOT NULL, attempts INTEGER NOT NULL, audio_path VARCHAR, duration FLOAT, error TEXT
)
"""


class TestMigration:
    def test_adds_columns_and_backfills_boundary(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "_data_dir", tmp_path)
        engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
        rows = [
            # chapter a: body (sentence gap), body (paragraph gap), body before a heading, heading, last
            ("a1", "a", 0, "body", 250),
            ("a2", "a", 1, "body", 450),
            ("a3", "a", 2, "body", 800),
            ("a4", "a", 3, "heading", 450),
            ("a5", "a", 4, "body", 0),
            ("b1", "b", 0, "heading", 800),
        ]
        with engine.begin() as conn:
            conn.execute(text(V1_CHUNKS_SQL))
            for chunk_id, chapter_id, index, kind, pause in rows:
                conn.execute(
                    text(
                        "INSERT INTO audiobook_chunks (id, chapter_id, chunk_index, text, kind, pause_after_ms,"
                        " status, attempts) VALUES (:id, :c, :i, 'Hello there.', :k, :p, 'done', 1)"
                    ),
                    {"id": chunk_id, "c": chapter_id, "i": index, "k": kind, "p": pause},
                )

        run_migrations(engine)
        run_migrations(engine)  # idempotent

        columns = {c["name"] for c in inspect(engine).get_columns("audiobook_chunks")}
        assert {
            "boundary", "temperature", "auto_temperature", "temperature_locked", "temperature_note",
            "temperature_used", "wer", "transcript", "stutter_cuts", "offset_seconds",
        } <= columns  # fmt: skip
        with engine.connect() as conn:
            boundaries = dict(conn.execute(text("SELECT id, boundary FROM audiobook_chunks")).fetchall())
            locked = {row[0] for row in conn.execute(text("SELECT DISTINCT temperature_locked FROM audiobook_chunks"))}
        assert boundaries == {
            "a1": "sentence",
            "a2": "paragraph",
            "a3": "heading",
            "a4": "paragraph",
            "a5": "end",
            "b1": "end",
        }
        assert locked == {0}

        # The ORM reads the migrated rows; old takes count as recorded at the model default.
        factory = sessionmaker(bind=engine)
        with factory() as db:
            row = db.query(AudiobookChunk).filter_by(id="a1").one()
            assert row.temperature is None and row.temperature_used is None and row.stutter_cuts is None
            assert not audiobook._is_dirty(row.status, row.temperature, row.temperature_used, AudiobookSettings())
        engine.dispose()

    def test_backfills_temperature_used_from_project_settings(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "_data_dir", tmp_path)
        engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
        projects = {"warm": json.dumps({"temperature": 0.7}), "plain": json.dumps({"target_chars": 300})}
        chunks = [("w1", "cw", "done"), ("w2", "cw", "pending"), ("p1", "cp", "done")]
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE audiobook_projects (id VARCHAR PRIMARY KEY, settings TEXT)"))
            conn.execute(
                text(
                    "CREATE TABLE audiobook_chapters (id VARCHAR PRIMARY KEY, project_id VARCHAR, output_path VARCHAR)"
                )
            )
            conn.execute(text(V1_CHUNKS_SQL))
            for project_id, settings in projects.items():
                conn.execute(text("INSERT INTO audiobook_projects VALUES (:id, :s)"), {"id": project_id, "s": settings})
            conn.execute(text("INSERT INTO audiobook_chapters VALUES ('cw', 'warm', NULL), ('cp', 'plain', NULL)"))
            for index, (chunk_id, chapter_id, status) in enumerate(chunks):
                conn.execute(
                    text(
                        "INSERT INTO audiobook_chunks (id, chapter_id, chunk_index, text, kind, pause_after_ms,"
                        " status, attempts) VALUES (:id, :c, :i, 'Hello there.', 'body', 0, :s, 1)"
                    ),
                    {"id": chunk_id, "c": chapter_id, "i": index, "s": status},
                )

        run_migrations(engine)
        with engine.connect() as conn:
            used = dict(conn.execute(text("SELECT id, temperature_used FROM audiobook_chunks")).fetchall())
        assert used == {"w1": 0.7, "w2": None, "p1": 0.9}

        # The recorded value decides from now on: clean at 0.7, dirty once the override is removed.
        factory = sessionmaker(bind=engine)
        with factory() as db:
            row = db.query(AudiobookChunk).filter_by(id="w1").one()
            assert not audiobook._is_dirty(row.status, None, row.temperature_used, AudiobookSettings(temperature=0.7))
            assert audiobook._is_dirty(row.status, None, row.temperature_used, AudiobookSettings())
        engine.dispose()
