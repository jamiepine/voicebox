"""LuxTTS moves a cached voice prompt onto the model's device (#1403).

A prompt cached while LuxTTS ran on CPU came back from disk with CPU tensors
after the model loaded on CUDA, and ZipVoice failed with "Expected all tensors
to be on the same device". The ``meta`` device stands in for the GPU so this
runs on a CPU-only torch.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch

from backend.backends.luxtts_backend import LuxTTSBackend


class _RecordingModel:
    # One token per character: a phonemizer that still has its data.
    tokenizer = SimpleNamespace(texts_to_token_ids=lambda texts: [list(range(len(t))) for t in texts])

    def __init__(self) -> None:
        self.encode_dict: dict[str, Any] | None = None

    def generate_speech(self, **kwargs: Any) -> torch.Tensor:
        self.encode_dict = kwargs["encode_dict"]
        return torch.zeros(1, 480)


def _cpu_prompt() -> dict[str, Any]:
    return {
        "prompt_tokens": [[1, 2, 3]],
        "prompt_features_lens": torch.tensor([42]),
        "prompt_features": torch.zeros(1, 42, 100),
        "prompt_rms": torch.tensor(0.05),
    }


@pytest.mark.asyncio
async def test_cached_cpu_prompt_follows_the_model_device() -> None:
    model = _RecordingModel()
    backend = LuxTTSBackend()
    backend.model = model
    backend._device = "meta"
    backend.load_model = AsyncMock(return_value=None)
    prompt = _cpu_prompt()

    audio, sample_rate = await backend.generate("Hello there.", prompt)

    sent = model.encode_dict
    assert sent is not None
    assert list(sent) == list(prompt), "LuxTTS unpacks the prompt positionally"
    assert sent["prompt_features_lens"].device.type == "meta"
    assert sent["prompt_features"].device.type == "meta"
    assert sent["prompt_rms"].device.type == "meta"
    assert sent["prompt_tokens"] == [[1, 2, 3]]
    assert prompt["prompt_features_lens"].device.type == "cpu", "the cached prompt is not mutated"
    assert sample_rate == 48000
    assert audio.shape == (480,)
