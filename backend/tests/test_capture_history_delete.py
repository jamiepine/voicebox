"""Check the capture delete path without connecting to the app or a real database."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend import config
from backend.database import Capture
from backend.services.captures import delete_capture, list_captures


def test_capture_removal_keeps_other_audio_and_original(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir", tmp_path / "voicebox")
    original = tmp_path / "original.wav"
    original.write_bytes(b"synthetic audio")
    engine = create_engine("sqlite://")
    Capture.__table__.create(engine)
    with Session(engine) as db:
        for name in ("a", "b"):
            audio = config.get_captures_dir() / f"{name}.wav"
            audio.write_bytes(original.read_bytes())
            db.add(Capture(id=name, audio_path=f"captures/{name}.wav", transcript_raw="test"))
        db.commit()
        assert delete_capture("a", db)
        assert not delete_capture("a", db)
        assert not (config.get_captures_dir() / "a.wav").exists()
        assert (config.get_captures_dir() / "b.wav").exists()
        remaining, total = list_captures(db)
        assert total == 1
        assert remaining[0].id == "b"
        assert delete_capture("b", db)
        assert list_captures(db) == ([], 0)
        assert not list(config.get_captures_dir().iterdir())
        assert original.read_bytes() == b"synthetic audio"


def test_locked_audio_keeps_capture_for_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    audio = config.get_captures_dir() / "locked.wav"
    audio.write_bytes(b"synthetic audio")
    engine = create_engine("sqlite://")
    Capture.__table__.create(engine)

    def locked(path, **kwargs):
        assert path == audio
        raise PermissionError("busy")

    with Session(engine) as db:
        db.add(Capture(id="locked", audio_path="captures/locked.wav"))
        db.commit()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", locked)
            with pytest.raises(PermissionError, match="busy"):
                delete_capture("locked", db)
        assert db.get(Capture, "locked") is not None
        assert audio.exists()
        audio.unlink()
        assert delete_capture("locked", db)
