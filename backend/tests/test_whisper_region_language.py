"""Whisper gets a base language code even when the caller sends a regional tag.

Dubbing offers ``pt-BR`` (and ``zh-CN``/``zh-TW``) as the spoken language, and
the REST/MCP/OpenAI-compatible routes accept whatever the client sends. Whisper
only knows base languages, so ``pt-BR`` failed with "Unsupported language:
pt-br". Both STT backends now cut the tag to its base before decoding; these
tests pin that at the generate call with mocks, so no model is downloaded.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from backend.backends.mlx_backend import MLXSTTBackend
from backend.backends.pytorch_backend import WHISPER_SAMPLE_RATE, PyTorchSTTBackend
from backend.utils.transcript import whisper_language


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("pt-BR", "pt"),
        ("pt_BR", "pt"),
        ("zh-TW", "zh"),
        ("es-419", "es"),
        ("EN", "en"),
        ("pt", "pt"),
        (" de ", "de"),
        ("", None),
        (None, None),
    ],
)
def test_whisper_language(code: str | None, expected: str | None) -> None:
    assert whisper_language(code) == expected


class _Features(dict):
    def to(self, _device: str) -> "_Features":
        return self


async def test_pytorch_whisper_gets_base_language() -> None:
    backend = PyTorchSTTBackend("turbo")
    backend.device = "cpu"
    backend.model = MagicMock()
    backend.model.generate.return_value = torch.zeros((1, 4), dtype=torch.long)
    backend.processor = MagicMock(return_value=_Features(input_features=torch.zeros((1, 128, 3000))))
    backend.processor.batch_decode.return_value = [" olá "]
    audio = np.zeros(WHISPER_SAMPLE_RATE * 5, dtype=np.float32)

    with patch("backend.backends.pytorch_backend.load_audio", return_value=(audio, WHISPER_SAMPLE_RATE)):
        text = await backend.transcribe("clip.ogg", language="pt-BR", model_size="turbo")

    assert text == "olá"
    assert backend.model.generate.call_args.kwargs["language"] == "pt"


@pytest.mark.parametrize("timed", [False, True])
async def test_mlx_whisper_gets_base_language(timed: bool) -> None:
    backend = MLXSTTBackend("turbo")
    backend.model = MagicMock()
    backend.model.generate.return_value = {"text": " olá ", "segments": []}

    with patch("backend.backends.mlx_backend._audio_duration", return_value=5.0):
        if timed:
            await backend.transcribe_timed("clip.ogg", language="pt-BR", model_size="turbo")
        else:
            await backend.transcribe("clip.ogg", language="pt-BR", model_size="turbo")

    assert backend.model.generate.call_args.kwargs["language"] == "pt"


@pytest.mark.parametrize("tag, name", [("zh-TW", "chinese"), ("pt-BR", "portuguese"), ("es_419", "spanish")])
def test_regional_tag_resolves_a_word_grouping_language(tag: str, name: str) -> None:
    from backend.backends.pytorch_backend import _whisper_language_name

    assert _whisper_language_name(whisper_language(tag)) == name
