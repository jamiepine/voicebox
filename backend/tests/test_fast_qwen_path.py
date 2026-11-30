"""Tests for the CUDA-graph (faster-qwen3-tts) routing in PyTorchTTSBackend.

No real model or GPU: a fake fast engine records calls, and the stock model is a
fake that marks its output so the test can tell which path produced the audio.
"""

from dataclasses import dataclass
from typing import Any, Optional

import asyncio

import numpy as np
import pytest
import torch

from backend.backends import pytorch_backend as pb


@dataclass
class FakePromptItem:
    ref_code: Optional[torch.Tensor]
    ref_spk_embedding: torch.Tensor
    x_vector_only_mode: bool
    icl_mode: bool
    ref_text: Optional[str]


def _prompt(ref_frames: int = 300, ref_text: str = "Reference words here.") -> list:
    return [
        FakePromptItem(
            ref_code=torch.zeros(ref_frames, 16, dtype=torch.long),
            ref_spk_embedding=torch.zeros(2048),
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text=ref_text,
        )
    ]


class FakeFast:
    def __init__(self, max_seq_len: int = 2048, fail: bool = False):
        self.max_seq_len = max_seq_len
        self.fail = fail
        self.calls: list[dict[str, Any]] = []
        self.model = None

    def generate_voice_clone(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("graph capture exploded")
        return [np.full(2400, 0.5, dtype=np.float32)], 24000


class FakeStockModel:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    def generate_voice_clone(self, **kwargs):
        self.calls.append(kwargs)
        texts = kwargs["text"]
        n = len(texts) if isinstance(texts, list) else 1
        return [np.full(2400, -0.5, dtype=np.float32) for _ in range(n)], 24000


def _backend(fast: Optional[FakeFast]) -> pb.PyTorchTTSBackend:
    backend = pb.PyTorchTTSBackend.__new__(pb.PyTorchTTSBackend)
    backend.model = FakeStockModel()
    backend.model_size = "1.7B"
    backend._current_model_size = "1.7B"
    backend.device = "cpu"
    backend._fast = fast
    import threading

    backend._fast_lock = threading.Lock()

    async def _noop_load(_size=None):
        return None

    backend.load_model_async = _noop_load  # type: ignore[assignment]
    return backend


def _run(coro):
    return asyncio.run(coro)


def test_fast_path_used_and_kwargs_filtered():
    fast = FakeFast()
    backend = _backend(fast)
    audio, sr = _run(
        backend.generate(
            "Hello there, this is a test sentence.",
            _prompt(),
            language="en",
            seed=7,
            gen_kwargs={"max_new_tokens": 300, "temperature": 0.8, "subtalker_temperature": 0.7, "top_p": None},
        )
    )
    assert sr == 24000 and float(audio[0]) == 0.5
    assert len(fast.calls) == 1 and not backend.model.calls
    call = fast.calls[0]
    assert call["max_new_tokens"] == 300 and call["temperature"] == 0.8
    assert "subtalker_temperature" not in call and "top_p" not in call
    assert call["ref_text"] == "Reference words here."
    assert call["language"] == pb.LANGUAGE_CODE_TO_NAME["en"]


def test_default_cap_applied_when_caller_gives_none():
    fast = FakeFast()
    backend = _backend(fast)
    _run(backend.generate("Short text.", _prompt(), language="en"))
    assert fast.calls[0]["max_new_tokens"] == pb._FAST_QWEN_DEFAULT_MAX_NEW_TOKENS


def test_overflowing_request_falls_back_to_stock():
    fast = FakeFast(max_seq_len=1024)
    backend = _backend(fast)
    audio, _ = _run(backend.generate("Some text.", _prompt(ref_frames=700), gen_kwargs={"max_new_tokens": 600}))
    assert float(audio[0]) == -0.5
    assert not fast.calls and len(backend.model.calls) == 1


def test_fast_error_falls_back_to_stock():
    fast = FakeFast(fail=True)
    backend = _backend(fast)
    audio, _ = _run(backend.generate("Some text.", _prompt(), gen_kwargs={"max_new_tokens": 200}))
    assert float(audio[0]) == -0.5
    assert len(fast.calls) == 1 and len(backend.model.calls) == 1


def test_icl_prompt_without_ref_text_uses_stock():
    fast = FakeFast()
    backend = _backend(fast)
    audio, _ = _run(backend.generate("Some text.", _prompt(ref_text="")))
    assert float(audio[0]) == -0.5 and not fast.calls


def test_batch_on_fast_path_runs_items_sequentially_with_item_seeds(monkeypatch):
    seeds: list[int] = []
    monkeypatch.setattr(pb, "manual_seed", lambda s, _d: seeds.append(s))
    fast = FakeFast()
    backend = _backend(fast)
    out = _run(
        backend.generate_batch(
            ["First chunk.", "Second chunk.", "Third chunk."],
            _prompt(),
            seed=100,
            gen_kwargs=[{"max_new_tokens": 200}, {"max_new_tokens": 250}, {"max_new_tokens": 300}],
        )
    )
    assert len(out) == 3 and all(float(a[0]) == 0.5 for a, _ in out)
    assert [c["text"] for c in fast.calls] == ["First chunk.", "Second chunk.", "Third chunk."]
    assert [c["max_new_tokens"] for c in fast.calls] == [200, 250, 300]
    assert seeds == [100, 101, 102]
    assert not backend.model.calls


def test_stock_batch_unchanged_without_fast_engine():
    backend = _backend(None)
    out = _run(backend.generate_batch(["a b c.", "d e f."], _prompt(), gen_kwargs={"max_new_tokens": 100}))
    assert len(out) == 2 and len(backend.model.calls) == 1
    assert backend.model.calls[0]["text"] == ["a b c.", "d e f."]


def test_cache_key_distinguishes_fast_variant(tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF fake wav bytes")
    with_fast = _backend(FakeFast())
    without = _backend(None)
    k1 = with_fast._voice_prompt_cache_key(str(ref), "hello")
    k2 = without._voice_prompt_cache_key(str(ref), "hello")
    assert k1 != k2 and "_sil05_" in k1


@pytest.mark.parametrize("raw,expected", [("", 2048), ("4096", 4096), ("100", 512), ("abc", 2048)])
def test_max_seq_env(monkeypatch, raw, expected):
    monkeypatch.setenv(pb.FAST_QWEN_MAX_SEQ_ENV_VAR, raw)
    assert pb._fast_qwen_max_seq() == expected


def test_fast_disabled_by_env(monkeypatch):
    monkeypatch.setenv(pb.FAST_QWEN_ENV_VAR, "0")
    backend = _backend(None)
    assert backend._try_load_fast_qwen("Qwen/x", "C:/cache") is None
