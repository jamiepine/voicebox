"""
Regression tests for TADA 3B Multilingual (issue #348).

``get_model_load_func`` passed the model size on for Qwen but not for TADA, so
downloading ``tada-3b-ml`` loaded the default 1B model instead: nobody ever
asked for the 3B files, and the download stayed at "Connecting to
HuggingFace..." forever.

The 3B weights also come in two shards. Requiring a file called
``model.safetensors`` made ``/generate/stream`` and ``/v1/audio/speech`` answer
"not downloaded yet" for a complete 3B download.

Usage:
    python -m pytest backend/tests/test_tada_model_size.py -v
"""

import asyncio
import sys
from pathlib import Path

# Repo root on sys.path so ``backend`` imports as a package.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import backends
from backend.backends import hume_backend
from backend.services import tts


def test_load_func_passes_the_size_for_every_engine_with_sizes(monkeypatch):
    asked = []

    class FakeBackend:
        async def load_model(self, model_size="default"):
            asked.append(model_size)

    monkeypatch.setattr(backends, "get_tts_backend_for_engine", lambda engine: FakeBackend())
    monkeypatch.setattr(tts, "get_tts_model", lambda: FakeBackend())

    configs = [c for c in backends.get_tts_model_configs() if backends.engine_has_model_sizes(c.engine)]
    assert "tada-3b-ml" in [c.model_name for c in configs]
    for config in configs:
        asyncio.run(backends.get_model_load_func(config)())
    assert asked == [c.model_size for c in configs]


def test_sharded_3b_download_counts_as_cached(monkeypatch, tmp_path):
    import huggingface_hub.constants as hf_constants

    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    cached = {
        hume_backend.TADA_3B_ML_REPO: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        hume_backend.TADA_CODEC_REPO: hume_backend._TADA_CODEC_WEIGHT_FILES,
        hume_backend.TADA_TOKENIZER_REPO: hume_backend._TADA_TOKENIZER_FILES,
    }
    for repo, names in cached.items():
        for name in names:
            path = tmp_path / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc123" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    backend = hume_backend.HumeTadaBackend()
    assert backend._is_model_cached("3B") is True
    assert backend._is_model_cached("1B") is False
