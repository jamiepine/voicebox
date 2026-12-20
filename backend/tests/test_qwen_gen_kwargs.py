"""
PyTorch Qwen backend: gen_kwargs passthrough, batched generation and the
voice-prompt cache round-trip. No real model is loaded; the qwen_tts model is
replaced with a recording fake.
"""

from dataclasses import dataclass
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from backend.backends import LANGUAGE_CODE_TO_NAME
from backend.backends import pytorch_backend as pytorch_module
from backend.backends.pytorch_backend import (
    PyTorchTTSBackend,
    filter_qwen_gen_kwargs,
    merge_batch_gen_kwargs,
)
from backend.utils import cache as cache_module

SAMPLE_RATE = 24000


@dataclass
class _FakePromptItem:
    """Same fields as qwen_tts' VoiceClonePromptItem."""

    ref_code: torch.Tensor | None
    ref_spk_embedding: torch.Tensor
    x_vector_only_mode: bool
    icl_mode: bool
    ref_text: str | None = None


def _make_item() -> _FakePromptItem:
    return _FakePromptItem(
        ref_code=torch.arange(12, dtype=torch.long).reshape(6, 2),
        ref_spk_embedding=torch.linspace(0.0, 1.0, 8),
        x_vector_only_mode=False,
        icl_mode=True,
        ref_text="Hello there.",
    )


class _FakeQwenModel:
    """Records generate_voice_clone / create_voice_clone_prompt calls."""

    def __init__(self) -> None:
        self.generate_calls: list[dict] = []
        self.prompt_calls = 0

    def generate_voice_clone(self, **kwargs):
        self.generate_calls.append(kwargs)
        texts = kwargs["text"] if isinstance(kwargs["text"], list) else [kwargs["text"]]
        wavs = [np.full(10 + i, 0.1, dtype=np.float32) for i in range(len(texts))]
        return wavs, SAMPLE_RATE

    def create_voice_clone_prompt(self, ref_audio, ref_text, x_vector_only_mode=False):
        self.prompt_calls += 1
        return [_make_item()]


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_module, "_get_cache_dir", lambda: tmp_path)
    cache_module._memory_cache.clear()
    yield
    cache_module._memory_cache.clear()


@pytest.fixture
def backend(monkeypatch):
    instance = PyTorchTTSBackend()
    instance.device = "cpu"
    instance.model = _FakeQwenModel()
    instance.model_size = "1.7B"
    instance._current_model_size = "1.7B"
    monkeypatch.setattr(instance, "load_model_async", AsyncMock(return_value=None))
    return instance


def test_capability_flags():
    assert PyTorchTTSBackend.supports_gen_kwargs is True
    assert PyTorchTTSBackend.supports_batch is True


def test_filter_drops_none_and_unknown_keys_and_coerces_types():
    filtered = filter_qwen_gen_kwargs(
        {
            "temperature": 0.7,
            "top_p": None,
            "top_k": 40.0,
            "max_new_tokens": "320",
            "do_sample": 1,
            "repetition_penalty": None,
            "max_chunk_chars": 800,
            "instruct": "whisper",
        }
    )

    assert filtered == {"temperature": 0.7, "top_k": 40, "max_new_tokens": 320, "do_sample": True}
    assert isinstance(filtered["top_k"], int)
    assert filter_qwen_gen_kwargs(None) == {}
    assert filter_qwen_gen_kwargs({}) == {}


def test_merge_batch_gen_kwargs_uses_max_new_tokens_of_items():
    merged = merge_batch_gen_kwargs(
        [
            {"max_new_tokens": 200, "temperature": 0.8},
            {"max_new_tokens": 500, "temperature": 0.5},
            None,
        ]
    )
    # The None item has no cap, so the batch keeps the model default.
    assert merged == {"temperature": 0.8}

    merged = merge_batch_gen_kwargs([{"max_new_tokens": 200}, {"max_new_tokens": 500, "top_p": None}])
    assert merged == {"max_new_tokens": 500}

    assert merge_batch_gen_kwargs({"top_k": 30, "bogus": 1}) == {"top_k": 30}
    assert merge_batch_gen_kwargs(None) == {}


@pytest.mark.asyncio
async def test_generate_forwards_filtered_gen_kwargs(backend):
    prompt = [_make_item()]

    audio, sample_rate = await backend.generate(
        "Hello world.",
        prompt,
        language="en",
        seed=3,
        gen_kwargs={"temperature": 0.7, "top_p": None, "max_new_tokens": 300, "unknown": "x"},
    )

    assert sample_rate == SAMPLE_RATE
    assert audio.shape == (10,)
    (call,) = backend.model.generate_calls
    assert call["text"] == "Hello world."
    assert call["voice_clone_prompt"] is prompt
    assert call["language"] == LANGUAGE_CODE_TO_NAME["en"]
    assert call["temperature"] == 0.7
    assert call["max_new_tokens"] == 300
    assert "top_p" not in call
    assert "unknown" not in call


@pytest.mark.asyncio
async def test_generate_without_gen_kwargs_keeps_original_call_shape(backend):
    await backend.generate("Hello world.", [_make_item()], language="en")

    (call,) = backend.model.generate_calls
    assert set(call) == {"text", "voice_clone_prompt", "language", "instruct"}
    assert call["instruct"] is None


@pytest.mark.asyncio
async def test_generate_batch_calls_model_once_with_lists(backend, monkeypatch):
    seeds: list[int] = []
    monkeypatch.setattr(pytorch_module, "manual_seed", lambda seed, device: seeds.append(seed))
    item = _make_item()
    texts = ["One.", "Two two.", "Three three three."]

    results = await backend.generate_batch(
        texts,
        [item],
        language="en",
        seed=42,
        gen_kwargs=[{"max_new_tokens": 100, "temperature": 0.6}, {"max_new_tokens": 400}, {"max_new_tokens": 250}],
    )

    assert seeds == [42]
    (call,) = backend.model.generate_calls
    assert call["text"] == texts
    assert call["language"] == [LANGUAGE_CODE_TO_NAME["en"]] * 3
    assert len(call["voice_clone_prompt"]) == 3
    assert all(entry is item for entry in call["voice_clone_prompt"])
    assert call["max_new_tokens"] == 400
    assert call["temperature"] == 0.6
    assert len(results) == 3
    assert [len(audio) for audio, _ in results] == [10, 11, 12]
    assert all(sample_rate == SAMPLE_RATE for _, sample_rate in results)


@pytest.mark.asyncio
async def test_generate_batch_rejects_mismatched_prompt_length(backend):
    with pytest.raises(ValueError, match="expected 1 or 3"):
        await backend.generate_batch(["a.", "b.", "c."], [_make_item(), _make_item()])


@pytest.mark.asyncio
async def test_generate_batch_empty_is_noop(backend):
    assert await backend.generate_batch([], [_make_item()]) == []
    assert backend.model.generate_calls == []


@pytest.mark.asyncio
async def test_voice_prompt_cache_round_trip(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(pytorch_module, "_voice_clone_prompt_item_cls", lambda: _FakePromptItem)
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"not really a wav, only hashed")

    # 1. Miss: built by the model, cached in memory and on disk.
    items, cached = await backend.create_voice_prompt(str(ref), "Hello there.")
    assert cached is False
    assert backend.model.prompt_calls == 1
    prompt_files = list(tmp_path.glob("*.prompt"))
    assert len(prompt_files) == 1
    assert prompt_files[0].name.startswith("qwen_1.7B_cpu_")

    # The disk payload is plain data that loads with weights_only=True.
    payload = torch.load(prompt_files[0], weights_only=True)
    assert isinstance(payload, dict)
    assert payload["items"][0]["ref_text"] == "Hello there."

    # 2. Memory hit: the live list is accepted.
    items_mem, cached = await backend.create_voice_prompt(str(ref), "Hello there.")
    assert cached is True
    assert backend.model.prompt_calls == 1
    assert items_mem[0] is items[0]

    # 3. Disk hit after the memory cache is dropped (e.g. model unload).
    cache_module.clear_voice_prompt_memory_cache()
    items_disk, cached = await backend.create_voice_prompt(str(ref), "Hello there.")
    assert cached is True
    assert backend.model.prompt_calls == 1
    (rebuilt,) = items_disk
    assert isinstance(rebuilt, _FakePromptItem)
    assert torch.equal(rebuilt.ref_code, items[0].ref_code)
    assert torch.equal(rebuilt.ref_spk_embedding, items[0].ref_spk_embedding)
    assert rebuilt.icl_mode is True
    assert rebuilt.x_vector_only_mode is False
    assert rebuilt.ref_text == "Hello there."

    # The rebuilt items replace the raw dict in memory.
    key = prompt_files[0].stem
    assert cache_module._memory_cache[key] is items_disk


def test_voice_prompt_cache_key_is_scoped_to_model_size_and_device(backend, tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"audio bytes")

    key_gpu_large = backend._voice_prompt_cache_key(str(ref), "text")
    backend._current_model_size = "0.6B"
    key_gpu_small = backend._voice_prompt_cache_key(str(ref), "text")
    backend.device = "privateuseone:0"
    key_dml_small = backend._voice_prompt_cache_key(str(ref), "text")

    assert len({key_gpu_large, key_gpu_small, key_dml_small}) == 3
    assert key_dml_small.startswith("qwen_0.6B_privateuseone-0_")
    assert ":" not in key_dml_small


@pytest.mark.asyncio
async def test_stale_disk_entry_is_a_cache_miss(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(pytorch_module, "_voice_clone_prompt_item_cls", lambda: _FakePromptItem)
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"audio bytes")
    key = backend._voice_prompt_cache_key(str(ref), "Hello there.")
    torch.save({"format_version": 0, "items": []}, tmp_path / f"{key}.prompt")

    _items, cached = await backend.create_voice_prompt(str(ref), "Hello there.")

    assert cached is False
    assert backend.model.prompt_calls == 1


def test_cache_voice_prompt_memory_only_and_disk_payload(tmp_path):
    cache_module.cache_voice_prompt("memonly", ["live object"], write_disk=False)
    assert cache_module._memory_cache["memonly"] == ["live object"]
    assert not (tmp_path / "memonly.prompt").exists()

    cache_module.cache_voice_prompt("split", ["live object"], disk_payload={"t": torch.ones(2)})
    assert cache_module._memory_cache["split"] == ["live object"]
    assert torch.equal(torch.load(tmp_path / "split.prompt", weights_only=True)["t"], torch.ones(2))

    # Legacy two-argument call still writes the prompt itself.
    cache_module.cache_voice_prompt("legacy", {"t": torch.zeros(1)})
    cache_module._memory_cache.clear()
    assert torch.equal(cache_module.get_cached_voice_prompt("legacy")["t"], torch.zeros(1))
