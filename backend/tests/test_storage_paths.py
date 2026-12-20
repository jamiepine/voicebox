"""Tests for converting filesystem paths to DB-stored paths in ``backend.config``."""

from pathlib import Path

import pytest

from backend import config


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    root = (tmp_path / "data" / "app" / "data").resolve()
    root.mkdir(parents=True)
    monkeypatch.setattr(config, "_data_dir", root)
    return root


def test_to_storage_path_is_relative_to_data_dir_under_parent_named_data(data_dir):
    sample = data_dir / "profiles" / "p1" / "sample.wav"

    assert Path(config.to_storage_path(sample)) == Path("profiles/p1/sample.wav")


def test_to_storage_path_keeps_generation_path_when_repo_sits_under_data(data_dir):
    audio = data_dir / "generations" / "g1.wav"

    stored = config.to_storage_path(audio)

    assert Path(stored) == Path("generations/g1.wav")
    assert config.resolve_storage_path(stored) == audio


def test_to_storage_path_strips_legacy_data_prefix_outside_data_dir(data_dir, tmp_path):
    legacy = (tmp_path / "old_install" / "data" / "profiles" / "p2" / "sample.wav").resolve()

    assert Path(config.to_storage_path(legacy)) == Path("profiles/p2/sample.wav")


def test_to_storage_path_returns_absolute_path_when_no_data_segment(data_dir, tmp_path):
    elsewhere = (tmp_path / "elsewhere" / "file.wav").resolve()

    assert config.to_storage_path(elsewhere) == str(elsewhere)
