"""LuxTTS refuses to work with a phonemizer that lost its data files (#1051).

macOS deletes the onefile build's unpacked espeak data from a server that has
been up for days. espeak then returns next to nothing for any text and raises
no error, so clones spoke babble and the broken prompt was cached on disk.
"""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch

from backend.backends.luxtts_backend import LuxTTSBackend
from backend.utils import cache


class _FakeTokenizer:
    def __init__(self) -> None:
        self.alive = True

    def texts_to_token_ids(self, texts: list[str]) -> list[list[int]]:
        # A dead espeak still passes punctuation through, whatever the text.
        return [list(range(len(text))) if self.alive else [10, 10] for text in texts]


class _FakeModel:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()

    def encode_prompt(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "prompt_tokens": self.tokenizer.texts_to_token_ids(["A reference sentence."]),
            "prompt_features_lens": torch.tensor([42]),
            "prompt_features": torch.zeros(1, 42, 100),
            "prompt_rms": torch.tensor(0.05),
        }

    def generate_speech(self, **kwargs: Any) -> torch.Tensor:
        return torch.zeros(1, 480)


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LuxTTSBackend:
    monkeypatch.setattr(cache, "_get_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(cache, "_memory_cache", {})
    backend = LuxTTSBackend()
    backend.model = _FakeModel()
    backend._device = "cpu"
    backend.load_model = AsyncMock(return_value=None)
    return backend


@pytest.fixture
def reference(tmp_path: Path) -> str:
    path = tmp_path / "reference.wav"
    path.write_bytes(b"audio")
    return str(path)


@pytest.mark.asyncio
async def test_dead_phonemizer_fails_and_caches_nothing(backend: LuxTTSBackend, reference: str, tmp_path: Path) -> None:
    backend.model.tokenizer.alive = False

    with pytest.raises(RuntimeError, match="pronunciation data"):
        await backend.create_voice_prompt(reference, "A reference sentence.")

    assert not list(tmp_path.glob("*.prompt"))
    assert not cache._memory_cache


@pytest.mark.asyncio
async def test_generate_fails_with_a_dead_phonemizer(backend: LuxTTSBackend, reference: str) -> None:
    prompt, _ = await backend.create_voice_prompt(reference, "A reference sentence.")
    backend.model.tokenizer.alive = False

    with pytest.raises(RuntimeError, match="pronunciation data"):
        await backend.generate("Hello there.", prompt)


@pytest.mark.asyncio
async def test_prompt_cached_by_a_dead_phonemizer_is_encoded_again(backend: LuxTTSBackend, reference: str) -> None:
    key = "luxtts_" + cache.get_cache_key(reference, "A reference sentence.")
    healthy = backend.model.encode_prompt()
    cache.cache_voice_prompt(key, {**healthy, "prompt_tokens": [[10, 10]]})
    cache.clear_voice_prompt_memory_cache()

    prompt, was_cached = await backend.create_voice_prompt(reference, "A reference sentence.")
    assert not was_cached
    assert prompt["prompt_tokens"] == healthy["prompt_tokens"]

    prompt, was_cached = await backend.create_voice_prompt(reference, "A reference sentence.")
    assert was_cached
    assert prompt["prompt_tokens"] == healthy["prompt_tokens"]
