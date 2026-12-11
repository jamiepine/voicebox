"""
Regression tests for issue #1453: a Qwen voice clone on MLX must never fall
back to generating without the reference audio.

The MLX backend used to catch any exception from the cloning call, and a
missing reference file, then quietly generate with the model's own voice.
The user got a stranger's voice and no error. These tests drive
`MLXTTSBackend.generate` with a fake model, so the real `mlx` package is
not needed.
"""

import pytest

pytest.importorskip("torch")

from backend.backends import mlx_backend


class _FakeResult:
    audio = [0.1, 0.2]
    sample_rate = 24000


class _CloningModel:
    def __init__(self, fail_clone=False):
        self.calls = []
        self.fail_clone = fail_clone

    def generate(self, text, ref_audio=None, ref_text=None, lang_code=None):
        self.calls.append({"ref_audio": ref_audio, "ref_text": ref_text})
        if ref_audio is not None and self.fail_clone:
            raise RuntimeError("clone exploded")
        yield _FakeResult()


def _backend(model):
    backend = mlx_backend.MLXTTSBackend(model_size="0.6B")
    backend.model = model
    backend._current_model_size = "0.6B"
    return backend


@pytest.fixture
def ref_wav(tmp_path):
    path = tmp_path / "ref.wav"
    path.write_bytes(b"RIFF")
    return str(path)


@pytest.mark.asyncio
async def test_clone_passes_reference_audio_and_text(ref_wav):
    model = _CloningModel()
    backend = _backend(model)

    audio, sr = await backend.generate("hello", {"ref_audio": ref_wav, "ref_text": "hi there"}, "en")

    assert len(audio) == 2 and sr == 24000
    assert model.calls == [{"ref_audio": ref_wav, "ref_text": "hi there"}]


@pytest.mark.asyncio
async def test_clone_failure_raises_instead_of_generating_without_voice(ref_wav):
    model = _CloningModel(fail_clone=True)
    backend = _backend(model)

    with pytest.raises(RuntimeError, match="clone exploded"):
        await backend.generate("hello", {"ref_audio": ref_wav, "ref_text": "hi there"}, "en")

    assert all(call["ref_audio"] == ref_wav for call in model.calls)


@pytest.mark.asyncio
async def test_missing_reference_audio_raises_instead_of_generating_without_voice(tmp_path):
    model = _CloningModel()
    backend = _backend(model)
    missing = str(tmp_path / "gone.wav")

    with pytest.raises(FileNotFoundError, match="Reference audio for this voice is missing"):
        await backend.generate("hello", {"ref_audio": missing, "ref_text": "hi there"}, "en")

    assert model.calls == []


@pytest.mark.asyncio
async def test_model_without_reference_audio_support_raises(ref_wav):
    class _NoCloneModel:
        def __init__(self):
            self.called = False

        def generate(self, text, lang_code=None):
            self.called = True
            yield _FakeResult()

    model = _NoCloneModel()
    backend = _backend(model)

    with pytest.raises(RuntimeError, match="can't clone voices"):
        await backend.generate("hello", {"ref_audio": ref_wav, "ref_text": "hi there"}, "en")

    assert model.called is False


@pytest.mark.asyncio
async def test_failed_clone_after_unload_does_not_keep_the_model_alive(ref_wav, monkeypatch):
    import gc
    import weakref

    monkeypatch.setattr(mlx_backend, "empty_mlx_cache", lambda: None)
    backend = mlx_backend.MLXTTSBackend(model_size="0.6B")

    class _UnloadThenFailModel:
        def generate(self, text, ref_audio=None, ref_text=None, lang_code=None):
            backend.unload_model()
            raise RuntimeError("clone exploded")
            yield  # pragma: no cover - makes this a generator

    model = _UnloadThenFailModel()
    model_ref = weakref.ref(model)
    backend.model = model
    backend._current_model_size = "0.6B"
    del model

    with pytest.raises(RuntimeError, match="clone exploded") as excinfo:
        await backend.generate("hello", {"ref_audio": ref_wav, "ref_text": "hi there"}, "en")

    gc.collect()
    assert excinfo.value is not None
    assert model_ref() is None
