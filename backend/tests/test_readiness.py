"""
Capability readiness (services/readiness.py, GET /system/readiness) and the
/generate opt-out of download-on-generate.

The HuggingFace cache is a temp directory, so "downloaded" means a fake
snapshot with a weight file, the same rule the real cache check applies.

Usage:
    python -m pytest backend/tests/test_readiness.py -v
"""

from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.backends import base, get_model_config
from backend.database import Base, get_db
from backend.services import readiness
from backend.utils.progress import get_progress_manager
from backend.utils.tasks import get_task_manager


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    from huggingface_hub import constants as hf_constants

    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    return cache


def fake_download(cache: Path, model_name: str) -> Path:
    cfg = get_model_config(model_name)
    for repo in (cfg.hf_repo_id, *cfg.aux_hf_repo_ids):
        snap = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(b"0")
    return cache / ("models--" + cfg.hf_repo_id.replace("/", "--"))


@pytest.fixture
def db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'r.db'}")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def clean_tasks():
    get_task_manager().clear_all()
    yield
    get_task_manager().clear_all()


def by_id(report):
    return {c["id"]: c for c in report["capabilities"]}


def test_shape_and_not_downloaded(hf_cache, db):
    report = readiness.get_readiness(db, "kokoro")

    assert report["schema_version"] == 1
    assert [c["id"] for c in report["capabilities"]] == ["speech", "dictation", "transcription", "writing_help"]
    assert set(report["accelerator"]) == {"selected", "status", "fallback_to_cpu", "reason", "suggested_fix"}
    speech = by_id(report)["speech"]
    assert speech["state"] == "not_downloaded"
    assert speech["fix"] == "download"
    assert speech["model_name"] == "kokoro"
    assert speech["reason"].startswith("Speech isn't ready: Kokoro")
    assert "isn't downloaded" in speech["reason"]


def test_ready_when_on_disk(hf_cache, db):
    fake_download(hf_cache, "kokoro")
    speech = by_id(readiness.get_readiness(db, "kokoro"))["speech"]
    assert speech["state"] == "ready"
    assert speech["reason"] is None and speech["fix"] is None


def test_downloading_reports_progress(hf_cache, db):
    get_task_manager().start_download("kokoro")
    get_progress_manager().update_progress("kokoro", current=50, total=200, filename="x", status="downloading")

    speech = by_id(readiness.get_readiness(db, "kokoro"))["speech"]
    assert speech["state"] == "downloading"
    assert speech["progress"] == 25.0


def test_failed_download_is_error_with_retry(hf_cache, db):
    tm = get_task_manager()
    tm.start_download("kokoro")
    tm.error_download("kokoro", "Connection reset")

    speech = by_id(readiness.get_readiness(db, "kokoro"))["speech"]
    assert speech["state"] == "error"
    assert speech["fix"] == "retry"
    assert "Connection reset" in speech["reason"]


def test_loading(hf_cache, db, monkeypatch):
    fake_download(hf_cache, "kokoro")
    monkeypatch.setattr(base, "_models_loading", {"kokoro"})
    assert by_id(readiness.get_readiness(db, "kokoro"))["speech"]["state"] == "loading"


def test_model_load_progress_tracks_loading():
    with base.model_load_progress("some-model", is_cached=True):
        assert "some-model" in base.models_loading()
    assert "some-model" not in base.models_loading()


def test_needs_setup_when_engine_package_missing(hf_cache, db, monkeypatch):
    monkeypatch.setattr(
        "backend.backends.engine_unavailable_reason",
        lambda engine: "The omnivoice package isn't installed." if engine == "omnivoice" else None,
    )
    speech = by_id(readiness.get_readiness(db, "omnivoice"))["speech"]
    assert speech["state"] == "needs_setup"
    assert speech["fix"] == "choose_another"
    assert "package isn't installed" in speech["reason"]


def test_unknown_or_non_tts_speech_model(hf_cache, db):
    assert by_id(readiness.get_readiness(db, "nope"))["speech"]["state"] == "needs_setup"
    assert by_id(readiness.get_readiness(db, "whisper-base"))["speech"]["state"] == "needs_setup"


def test_dictation_follows_capture_stt_and_custom_llm_is_ready(hf_cache, db):
    from backend.services import settings as settings_service

    settings_service.update_capture_settings(
        db, {"stt_model": "base", "custom_llm_endpoint": "http://localhost:1234/v1", "custom_llm_model": "my-llm"}
    )
    caps = by_id(readiness.get_readiness(db))
    assert caps["dictation"]["model_name"] == "whisper-base"
    assert caps["transcription"]["model_name"] == "whisper-base"
    assert caps["dictation"]["state"] == "not_downloaded"
    assert caps["writing_help"]["state"] == "ready"
    assert caps["writing_help"]["remote"] is True
    assert caps["writing_help"]["display_name"] == "my-llm"


def test_generate_guard_raises_409_when_missing(hf_cache):
    with pytest.raises(HTTPException) as exc:
        readiness.require_speech_model_downloaded("kokoro", None)
    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "speech_not_downloaded"
    assert exc.value.detail["model_name"] == "kokoro"
    assert exc.value.detail["message"].startswith("Speech isn't ready")


def test_generate_guard_passes_when_downloaded(hf_cache):
    fake_download(hf_cache, "qwen-tts-0.6B")
    readiness.require_speech_model_downloaded("qwen", "0.6B")


def test_generation_request_defaults_to_old_behaviour():
    from backend import models

    req = models.GenerationRequest(profile_id="p", text="hi")
    assert req.require_downloaded is False


def client_for(db, *routers):
    app = FastAPI()
    for router in routers:
        app.include_router(router)
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def test_readiness_endpoint(hf_cache, db):
    from backend.routes.health import router

    body = client_for(db, router).get("/system/readiness", params={"speech_model": "kokoro"}).json()
    assert body["schema_version"] == 1
    assert by_id(body)["speech"]["state"] == "not_downloaded"


def test_deleting_active_model_flips_to_not_downloaded(hf_cache, db):
    from backend.routes.health import router as health_router
    from backend.routes.models import router as models_router

    repo_dir = fake_download(hf_cache, "kokoro")
    client = client_for(db, health_router, models_router)
    assert by_id(client.get("/system/readiness?speech_model=kokoro").json())["speech"]["state"] == "ready"

    assert client.delete("/models/kokoro").status_code == 200
    assert not repo_dir.exists()
    speech = by_id(client.get("/system/readiness?speech_model=kokoro").json())["speech"]
    assert speech["state"] == "not_downloaded"
    assert speech["fix"] == "download"


def test_cached_model_load_failure_is_error_until_a_load_succeeds(hf_cache, db):
    fake_download(hf_cache, "kokoro")

    with pytest.raises(RuntimeError):
        with base.model_load_progress("kokoro", is_cached=True):
            raise RuntimeError("qwen-tts is too old")

    speech = by_id(readiness.get_readiness(db, "kokoro"))["speech"]
    assert speech["state"] == "error"
    assert speech["fix"] == "retry"
    assert "failed to load" in speech["reason"]
    assert "qwen-tts is too old" in speech["reason"]

    with base.model_load_progress("kokoro", is_cached=True):
        pass
    assert by_id(readiness.get_readiness(db, "kokoro"))["speech"]["state"] == "ready"
