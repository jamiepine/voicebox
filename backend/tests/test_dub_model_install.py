"""Dubbing model installs coordinate with cached voice model loads."""

import asyncio
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import huggingface_hub
import pytest
from huggingface_hub import constants
from huggingface_hub.errors import OfflineModeIsEnabled

from backend.services.dub import models
from backend.utils import hf_offline_patch
from backend.utils.tasks import TaskManager


@pytest.mark.parametrize("corrupt_cache", [False, True])
def test_dub_install_waits_for_cached_voice_load(monkeypatch, tmp_path, corrupt_cache):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    name = models.SEPARATOR_STANDARD
    good = tmp_path / "good.onnx"
    good.write_bytes(b"model fixture")
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"damaged fixture")
    model = replace(models.get(name), sha256=hashlib.sha256(good.read_bytes()).hexdigest())
    monkeypatch.setitem(models.DUB_MODELS, name, model)
    tasks = TaskManager()
    monkeypatch.setattr(models, "get_task_manager", lambda: tasks)

    entered = threading.Event()
    release = threading.Event()
    wait = hf_offline_patch._offline_cv.wait

    def observed_wait(*args, **kwargs):
        # The installer has reached the guard with a cached load still open.
        release.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(hf_offline_patch._offline_cv, "wait", observed_wait)
    downloads = []
    guarded = []

    def download(repo_id, filename, *, revision, force_download=False):
        assert (repo_id, filename, revision) == (model.repo_id, model.filename, model.revision)
        offline = constants.HF_HUB_OFFLINE
        guarded.append(hf_offline_patch._uncached_active > 0)
        release.set()
        if offline:
            raise OfflineModeIsEnabled("The cached voice model is still forcing offline mode")
        downloads.append(force_download)
        return str(bad if corrupt_cache and not force_download else good)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)

    def load_cached_voice():
        with hf_offline_patch.force_offline_if_cached(True, "cached voice"):
            entered.set()
            assert release.wait(5), "the installer never reached the guard or download"

    with ThreadPoolExecutor(max_workers=1) as pool:
        cached = pool.submit(load_cached_voice)
        try:
            assert entered.wait(5), "the cached voice load did not enter the offline guard"
            asyncio.run(models.install(name))
        finally:
            release.set()
        cached.result(timeout=5)

    assert downloads == ([False, True] if corrupt_cache else [False])
    assert guarded == [True] * len(downloads)
    assert not tasks.is_download_active(f"dub-{name}")
