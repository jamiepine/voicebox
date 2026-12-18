"""
Idle model unloading (services/idle_unload.py).

Fake backends stand in for real models, so these run on a CPU-only machine.

Usage:
    python -m pytest backend/tests/test_idle_unload.py -v
"""

import asyncio
import time

import pytest

import backend.backends as backends
from backend.services import idle_unload, task_queue


class FakeBackend:
    def __init__(self, name="FakeTTS"):
        self.model = object()
        self.unloads = 0

    def is_loaded(self):
        return self.model is not None

    def unload_model(self):
        self.unloads += 1
        self.model = None

    async def generate(self, *_args):
        await asyncio.sleep(0)
        return "audio"


@pytest.fixture
def kokoro(monkeypatch):
    """A loaded non-default engine, the case the Qwen-only reaper used to miss."""
    backend = backends._track_activity(FakeBackend())
    monkeypatch.setattr(backends, "_tts_backends", {"kokoro": backend})
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)
    monkeypatch.setattr(backends, "_stt_backend", None)
    monkeypatch.setattr(task_queue, "_queued_generation_ids", set())
    monkeypatch.setattr(task_queue, "_running_generation_tasks", {})
    monkeypatch.setattr(idle_unload, "IDLE_UNLOAD_SECONDS", 60)
    return backend


def _age_everything(monkeypatch, seconds):
    """Pretend the last queue job and the last model call were `seconds` ago."""
    past = time.monotonic() - seconds
    monkeypatch.setattr(idle_unload, "_last_activity", past)
    monkeypatch.setattr(backends, "_last_model_activity", past)


async def test_unloads_every_engine_once_idle(monkeypatch, kokoro):
    _age_everything(monkeypatch, 120)
    assert await idle_unload._tick() == ["FakeBackend"]
    assert not kokoro.is_loaded()


async def test_keeps_models_before_the_timeout(monkeypatch, kokoro):
    _age_everything(monkeypatch, 30)
    assert await idle_unload._tick() == []
    assert kokoro.is_loaded()


async def test_model_call_outside_the_queue_resets_the_countdown(monkeypatch, kokoro):
    """/speak and /v1/audio/speech skip the generation queue but still count."""
    _age_everything(monkeypatch, 120)
    await kokoro.generate("hello")
    assert await idle_unload._tick() == []
    assert kokoro.is_loaded()


async def test_never_unloads_while_a_generation_is_queued(monkeypatch, kokoro):
    _age_everything(monkeypatch, 120)
    task_queue._queued_generation_ids.add("gen-1")
    assert await idle_unload._tick() == []
    assert kokoro.is_loaded()


async def test_never_unloads_during_an_in_flight_model_call(monkeypatch, kokoro):
    _age_everything(monkeypatch, 120)
    monkeypatch.setattr(backends, "_active_calls", 1)
    assert await idle_unload._tick() == []
    assert kokoro.is_loaded()


async def test_does_not_sweep_again_while_still_idle(monkeypatch, kokoro):
    _age_everything(monkeypatch, 120)
    await idle_unload._tick()
    kokoro.model = object()  # reloaded by a request we didn't see
    monkeypatch.setattr(backends, "_last_model_activity", time.monotonic() - 120)
    assert await idle_unload._tick() == []  # countdown restarted after the sweep


def test_disabled_by_default(monkeypatch):
    started = []
    monkeypatch.setattr(idle_unload, "IDLE_UNLOAD_SECONDS", 0)
    monkeypatch.setattr(task_queue, "create_background_task", started.append)
    idle_unload.start()
    assert started == []
