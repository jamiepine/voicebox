"""Voice profile export/import keeps the profile's default engine.

The manifest used to carry only name/description/language, so an exported
profile silently lost its default_engine (and default_model_size) and the
imported copy fell back to the global default engine.
"""

import io
import json
import math
import struct
import wave
import zipfile

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import config
from backend.database import Base
from backend.database import ProfileSample as DBProfileSample
from backend.database import VoiceProfile as DBVoiceProfile
from backend.services.export_import import export_profile_to_zip, import_profile_from_zip


@pytest.fixture
def db_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_profiles_dir", lambda: tmp_path / "profiles")
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _write_sample_wav(path):
    """3 seconds of audible sine, inside the reference-audio limits."""
    sample_rate = 24000
    frames = b"".join(
        struct.pack("<h", int(0.5 * 32767 * math.sin(2 * math.pi * 440 * i / sample_rate)))
        for i in range(sample_rate * 3)
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)


def _seed_profile(db, tmp_path, **overrides):
    sample_path = tmp_path / "sample.wav"
    _write_sample_wav(sample_path)
    fields = {
        "id": "profile-1",
        "name": "Exported Voice",
        "description": "test",
        "language": "en",
        "voice_type": "cloned",
        "default_engine": "qwen",
        "default_model_size": "0.6B",
        **overrides,
    }
    profile = DBVoiceProfile(**fields)
    db.add(profile)
    db.add(
        DBProfileSample(
            id="sample-1",
            profile_id=profile.id,
            audio_path=str(sample_path),
            reference_text="hello world",
        )
    )
    db.commit()
    return profile


def _manifest(zip_bytes):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        return json.loads(archive.read("manifest.json"))


async def test_export_import_round_trip_keeps_default_engine(db_session, tmp_path):
    profile = _seed_profile(db_session, tmp_path)

    zip_bytes = export_profile_to_zip(profile.id, db_session)
    manifest = _manifest(zip_bytes)
    assert manifest["profile"]["default_engine"] == "qwen"
    assert manifest["profile"]["default_model_size"] == "0.6B"

    imported = await import_profile_from_zip(zip_bytes, db_session)
    assert imported.default_engine == "qwen"
    assert imported.default_model_size == "0.6B"


async def test_import_drops_unusable_default_engine_instead_of_failing(db_session, tmp_path):
    profile = _seed_profile(db_session, tmp_path, default_engine="not-a-real-engine", default_model_size="9B")

    zip_bytes = export_profile_to_zip(profile.id, db_session)
    imported = await import_profile_from_zip(zip_bytes, db_session)

    assert imported.default_engine is None
    assert imported.default_model_size is None


async def test_import_of_old_manifest_without_default_engine_still_works(db_session, tmp_path):
    profile = _seed_profile(db_session, tmp_path)
    zip_bytes = export_profile_to_zip(profile.id, db_session)

    # Strip the new fields, as an archive exported before they existed.
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    del manifest["profile"]["default_engine"]
    del manifest["profile"]["default_model_size"]
    entries["manifest.json"] = json.dumps(manifest).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)

    imported = await import_profile_from_zip(buffer.getvalue(), db_session)
    assert imported.default_engine is None
    assert imported.default_model_size is None
