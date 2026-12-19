"""
Regression tests for story clips sized from the take they actually play.

Takes of one generation differ in length, but stories sized every clip from
``generation.duration``, which follows the latest take, and switching the
default version back did not update it. A clip on a longer take was cut off in
playback (the timeline stops it at the shorter length) and ran into the next
clip in the export, which mixes the whole file.

Usage:
    python -m pytest backend/tests/test_story_version_duration.py -v
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Repo root on sys.path so ``backend`` imports as a package.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import config
from backend.database import Base, Generation, GenerationVersion, Story, StoryItem, VoiceProfile
from backend.models import StoryItemSplit, StoryItemVersionUpdate
from backend.services import stories, versions

SR = 24000


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A session backed by a temp SQLite file, with the data dir redirected."""
    monkeypatch.setattr(config, "_data_dir", tmp_path)

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()

    yield session

    session.close()


def _write_wav(name: str, seconds: float) -> str:
    path = config.get_generations_dir() / name
    sf.write(str(path), np.full(int(seconds * SR), 0.1, dtype=np.float32), SR)
    return f"generations/{name}"


def _setup(db, *, pin: str | None) -> None:
    """A 3 s original and a 5 s take-2 (the default, as after a regenerate)."""
    original = _write_wav("gen.wav", 3.0)
    take = _write_wav("gen_take2.wav", 5.0)
    db.add(VoiceProfile(id="p", name="Voice", language="en"))
    db.add(Generation(id="g", profile_id="p", text="hi", audio_path=take, duration=5.0, status="completed"))
    db.add(GenerationVersion(id="v1", generation_id="g", label="original", audio_path=original, is_default=False))
    db.add(GenerationVersion(id="v2", generation_id="g", label="take-2", audio_path=take, is_default=True))
    db.add(Story(id="s", name="Story"))
    db.add(StoryItem(id="i", story_id="s", generation_id="g", start_time_ms=0, track=0, version_id=pin))
    db.commit()


async def test_pinned_item_reports_its_version_length(db):
    _setup(db, pin="v1")

    story = await stories.get_story("s", db)

    assert story.items[0].duration == pytest.approx(3.0)


async def test_unpinned_item_keeps_generation_duration(db):
    _setup(db, pin=None)

    story = await stories.get_story("s", db)

    assert story.items[0].duration == pytest.approx(5.0)


async def test_switching_item_version_returns_new_length(db):
    _setup(db, pin=None)

    item = await stories.set_story_item_version("s", "i", StoryItemVersionUpdate(version_id="v1"), db)

    assert item.duration == pytest.approx(3.0)


def test_set_default_version_updates_generation_duration(db):
    _setup(db, pin=None)

    versions.set_default_version("v1", db)

    gen = db.query(Generation).filter_by(id="g").first()
    assert gen.audio_path == "generations/gen.wav"
    assert gen.duration == pytest.approx(3.0)


def test_deleting_default_version_updates_generation_duration(db):
    _setup(db, pin=None)

    assert versions.delete_version("v2", db)

    gen = db.query(Generation).filter_by(id="g").first()
    assert gen.audio_path == "generations/gen.wav"
    assert gen.duration == pytest.approx(3.0)


def test_unreadable_version_file_keeps_old_duration(db):
    _setup(db, pin=None)
    (config.get_generations_dir() / "gen.wav").write_bytes(b"RIFF placeholder")

    versions.set_default_version("v1", db)

    gen = db.query(Generation).filter_by(id="g").first()
    assert gen.duration == pytest.approx(5.0)


async def test_split_uses_pinned_version_length(db):
    _setup(db, pin="v1")

    # 4 s is inside the 5 s take but past the end of the pinned 3 s original.
    assert await stories.split_story_item("s", "i", StoryItemSplit(split_time_ms=4000), db) is None

    first, second = await stories.split_story_item("s", "i", StoryItemSplit(split_time_ms=1000), db)
    assert first.trim_end_ms == 2000
    assert second.trim_start_ms == 1000


async def test_export_length_follows_decoded_audio(db):
    _setup(db, pin=None)
    # A stale stored duration (as left by an earlier default switch) must not
    # cut the 5 s clip short in the export.
    db.query(Generation).filter_by(id="g").first().duration = 3.0
    db.commit()

    data = await stories.export_story_audio("s", db)

    audio, sr = sf.read(io.BytesIO(data))
    assert len(audio) / sr == pytest.approx(5.0, abs=0.01)
