"""Long-form Whisper must not condition each window on the previous one's text.

With conditioning on, the short, silence-padded final window of audio longer
than 30 s gets primed with the previous text and the decoder loops ("I know.
I know. I know...") or, after the temperature fallback climbs to 1.0, ends in
garbage. Both STT backends turn it off; these tests pin the option at the
decode/generate call with mocks, so no model is downloaded.
"""

from contextlib import AbstractContextManager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from backend.backends.mlx_backend import MLXSTTBackend
from backend.backends.pytorch_backend import (
    WHISPER_SAMPLE_RATE,
    WHISPER_WINDOW_SAMPLES,
    PyTorchSTTBackend,
)


@pytest.mark.parametrize("language", [None, "en"])
async def test_mlx_whisper_disables_condition_on_previous_text(language: str | None) -> None:
    backend = MLXSTTBackend("turbo")
    backend.model = MagicMock()
    backend.model.generate.return_value = {"text": " hello "}

    text = await backend.transcribe("clip.ogg", language=language, model_size="turbo")

    assert text == "hello"
    kwargs = backend.model.generate.call_args.kwargs
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs.get("language") == language


class _Features(dict):
    def to(self, _device: str) -> "_Features":
        return self


def _pytorch_backend(num_samples: int) -> tuple[PyTorchSTTBackend, AbstractContextManager[MagicMock]]:
    backend = PyTorchSTTBackend("turbo")
    backend.device = "cpu"
    backend.model = MagicMock()
    backend.model.generate.return_value = torch.zeros((1, 4), dtype=torch.long)
    backend.processor = MagicMock(
        return_value=_Features(
            input_features=torch.zeros((1, 128, 3000)),
            attention_mask=torch.ones((1, 3000), dtype=torch.long),
        )
    )
    backend.processor.batch_decode.return_value = [" hello "]
    audio = np.zeros(num_samples, dtype=np.float32)
    return backend, patch("backend.backends.pytorch_backend.load_audio", return_value=(audio, WHISPER_SAMPLE_RATE))


@pytest.mark.parametrize("language", [None, "en"])
async def test_pytorch_whisper_long_form_disables_condition_on_prev_tokens(language: str | None) -> None:
    backend, load_audio = _pytorch_backend(WHISPER_WINDOW_SAMPLES + WHISPER_SAMPLE_RATE * 45)

    with load_audio:
        text = await backend.transcribe("clip.ogg", language=language, model_size="turbo")

    assert text == "hello"
    kwargs = backend.model.generate.call_args.kwargs
    assert kwargs["condition_on_prev_tokens"] is False
    assert kwargs["return_timestamps"] is True


async def test_pytorch_whisper_short_form_leaves_condition_on_prev_tokens_unset() -> None:
    # Short-form generate() ignores the option and logs a warning when it is set.
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 10)

    with load_audio:
        await backend.transcribe("clip.ogg", language="en", model_size="turbo")

    assert "condition_on_prev_tokens" not in backend.model.generate.call_args.kwargs
