"""First-run setup: state flag, starter tiers, system check and starter profile."""

import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import models
from backend.database import Base, VoiceProfile as DBVoiceProfile, get_db
from backend.services import setup as setup_service


@pytest.fixture
def session_factory():
    temp_dir = tempfile.mkdtemp()
    engine = create_engine(f"sqlite:///{Path(temp_dir) / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield factory
    engine.dispose()
    shutil.rmtree(temp_dir)


@pytest.fixture
def db(session_factory):
    session = session_factory()
    yield session
    session.close()


@pytest.fixture
def profiles_dir(monkeypatch, tmp_path):
    from backend import config

    monkeypatch.setattr(config, "get_profiles_dir", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def client(session_factory, monkeypatch, tmp_path):
    from backend.routes.setup import router

    monkeypatch.setattr(setup_service, "_probe_network", lambda: (True, 42.0, None))
    monkeypatch.setattr(setup_service, "_cache_dir", lambda: tmp_path / "hub")

    async def fake_accelerator(refresh):
        return {
            "kind": None,
            "name": None,
            "status": None,
            "fallback_to_cpu": False,
            "reason": None,
            "source": "health",
        }

    monkeypatch.setattr(setup_service, "_detect_accelerator", fake_accelerator)

    app = FastAPI()
    app.include_router(router)

    def override():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override
    return TestClient(app)


# ── State ──────────────────────────────────────────────────────────────


def test_a_fresh_install_has_not_run_setup(db):
    status = setup_service.to_status(setup_service.get_state(db))
    assert status.completed is False
    assert status.outcome is None


def test_an_install_with_existing_profiles_never_sees_setup(db):
    db.add(DBVoiceProfile(id="p1", name="Mine", language="en"))
    db.commit()
    status = setup_service.to_status(setup_service.get_state(db))
    assert status.completed is True
    assert status.outcome == "existing_install"


def test_data_created_during_setup_does_not_mark_it_complete(db):
    setup_service.get_state(db)
    db.add(DBVoiceProfile(id="p1", name="Heart", language="en"))
    db.commit()
    assert setup_service.to_status(setup_service.get_state(db)).completed is False


def test_finish_and_skip_are_recorded_and_persist(client):
    assert client.get("/setup/status").json()["completed"] is False

    skipped = client.post("/setup/complete", json={"skipped": True}).json()
    assert skipped["completed"] is True
    assert skipped["outcome"] == "skipped"

    finished = client.post(
        "/setup/complete", json={"skipped": False, "starter_tier": "light", "starter_profile_id": "abc"}
    ).json()
    assert finished["outcome"] == "finished"
    assert finished["starter_tier"] == "light"
    assert client.get("/setup/status").json()["starter_profile_id"] == "abc"


def test_complete_rejects_unknown_tier(client):
    assert client.post("/setup/complete", json={"starter_tier": "huge"}).status_code == 422


# ── Tiers ──────────────────────────────────────────────────────────────


def test_light_tier_is_kokoro():
    light = setup_service.get_tier("light")
    assert light.model_names == ("kokoro",)
    assert light.engine == "kokoro"


def test_every_starter_tier_uses_commercially_licensed_weights():
    from backend.backends import get_model_config, licence_allows_commercial_use

    for tier in setup_service.STARTER_TIERS:
        for name in tier.model_names:
            cfg = get_model_config(name)
            assert cfg is not None, name
            assert licence_allows_commercial_use(cfg.licence) is True, (tier.id, name, cfg.licence)


def test_starter_voices_exist_in_their_engine():
    from backend.backends.kokoro_backend import KOKORO_VOICES
    from backend.backends.qwen_custom_voice_backend import QWEN_CUSTOM_VOICES

    known = {
        "kokoro": {v[0] for v in KOKORO_VOICES},
        "qwen_custom_voice": {v[0] for v in QWEN_CUSTOM_VOICES},
    }
    for tier in setup_service.STARTER_TIERS:
        assert tier.voice_id in known[tier.engine], tier.id


def _cached(monkeypatch, cached_repos):
    import backend.backends.base as base

    monkeypatch.setattr(base, "is_model_cached", lambda repo, **_: repo in cached_repos)


def test_tier_needing_more_disk_than_free_is_disabled(monkeypatch):
    _cached(monkeypatch, set())
    tier = setup_service._tier_payload(setup_service.get_tier("best"), free_mb=1000, online=True)
    assert tier.disabled_reason == "disk"
    assert tier.remaining_mb == tier.total_mb > 1000


def test_offline_disables_only_uncached_tiers(monkeypatch):
    _cached(monkeypatch, {"hexgrad/Kokoro-82M"})
    light = setup_service._tier_payload(setup_service.get_tier("light"), free_mb=100_000, online=False)
    balanced = setup_service._tier_payload(setup_service.get_tier("balanced"), free_mb=100_000, online=False)
    assert light.ready is True
    assert light.disabled_reason is None
    assert balanced.disabled_reason == "offline"


def _tiers(**disabled):
    return [
        models.SetupTier(
            id=t.id,
            models=[],
            voice=models.SetupTierVoice(engine=t.engine, voice_id=t.voice_id, name=t.voice_name, language="en"),
            total_mb=1,
            remaining_mb=1,
            ready=False,
            disabled_reason=disabled.get(t.id),
        )
        for t in setup_service.STARTER_TIERS
    ]


def test_cpu_picks_light():
    assert setup_service.recommend_tier(_tiers(), None, 32_000) == "light"


def test_gpu_picks_balanced():
    assert setup_service.recommend_tier(_tiers(), "cuda", 32_000) == "balanced"


def test_gpu_with_little_ram_picks_light():
    assert setup_service.recommend_tier(_tiers(), "cuda", 6_000) == "light"


def test_recommendation_skips_a_disabled_tier():
    assert setup_service.recommend_tier(_tiers(balanced="disk"), "cuda", 32_000) == "light"
    assert setup_service.recommend_tier(_tiers(light="offline", balanced="offline", best="offline"), None, 1) is None


# ── Accelerator ────────────────────────────────────────────────────────


def test_self_test_report_maps_rocm_device_to_its_kind():
    report = {
        "available": [{"kind": "rocm", "device": "cuda", "name": "Radeon RX 7900"}],
        "selected": "cuda",
        "selected_name": "Radeon RX 7900",
        "status": "passed",
        "fallback_to_cpu": False,
    }
    accel = setup_service._accelerator_from_report(report)
    assert accel["kind"] == "rocm"
    assert accel["name"] == "Radeon RX 7900"


def test_self_test_failure_reports_cpu_with_reason():
    report = {
        "available": [{"kind": "cuda", "device": "cuda", "name": "RTX 5090"}],
        "selected": "cpu",
        "status": "failed",
        "fallback_to_cpu": True,
        "reason": "kernel image missing",
    }
    accel = setup_service._accelerator_from_report(report)
    assert accel["kind"] is None
    assert accel["fallback_to_cpu"] is True
    assert accel["reason"] == "kernel image missing"


def test_missing_self_test_report_is_ignored():
    assert setup_service._accelerator_from_report(None) is None
    assert setup_service._accelerator_from_report({"unrelated": True}) is None


@pytest.mark.parametrize(
    ("gpu_type", "expected"),
    [
        ("CUDA (NVIDIA GeForce RTX 4090)", ("cuda", "NVIDIA GeForce RTX 4090")),
        ("ROCm (AMD Radeon PRO W7900)", ("rocm", "AMD Radeon PRO W7900")),
        ("MPS (Apple Silicon)", ("mps", "Apple Silicon")),
        ("Metal (Apple Silicon via MLX)", ("mlx", "Apple Silicon via MLX")),
        ("DirectML (Radeon)", ("directml", "Radeon")),
        (None, (None, None)),
    ],
)
def test_health_gpu_type_fallback(gpu_type, expected):
    assert setup_service._accelerator_from_gpu_type(gpu_type) == expected


# ── Check endpoint ─────────────────────────────────────────────────────


def test_check_reports_every_probe_and_recommends_light_on_cpu(client):
    body = client.get("/setup/check").json()
    assert [p["id"] for p in body["probes"]] == ["os", "ram", "disk", "cache", "accelerator", "network"]
    accel = next(p for p in body["probes"] if p["id"] == "accelerator")
    assert accel["status"] == "warn"
    assert body["online"] is True
    assert [t["id"] for t in body["tiers"]] == ["light", "balanced", "best"]
    if body["tiers"][0]["disabled_reason"] is None:
        assert body["recommended_tier"] == "light"


def test_offline_network_probe_is_an_error_row(client, monkeypatch):
    monkeypatch.setattr(setup_service, "_probe_network", lambda: (False, None, "timed out"))
    body = client.get("/setup/check").json()
    network = next(p for p in body["probes"] if p["id"] == "network")
    assert network["status"] == "error"
    assert body["online"] is False


def test_hf_offline_env_skips_the_network(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reachable, latency, error = setup_service._probe_network()
    assert reachable is False
    assert latency is None
    assert "HF_HUB_OFFLINE" in error


# ── Starter profile ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_starter_profile_is_created_once_and_reused(db, profiles_dir):
    tier = setup_service.get_tier("light")
    first = await setup_service.ensure_starter_profile(db, tier)
    second = await setup_service.ensure_starter_profile(db, tier)
    assert first.id == second.id
    assert first.voice_type == "preset"
    assert first.preset_engine == "kokoro"
    assert first.preset_voice_id == "af_heart"
    assert db.query(DBVoiceProfile).count() == 1


@pytest.mark.asyncio
async def test_starter_profile_avoids_a_name_already_in_use(db, profiles_dir):
    db.add(DBVoiceProfile(id="mine", name="Heart", language="en"))
    db.commit()
    profile = await setup_service.ensure_starter_profile(db, setup_service.get_tier("light"))
    assert profile.name == "Heart 2"
