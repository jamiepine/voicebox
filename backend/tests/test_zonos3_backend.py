"""ZONOS3-Mini: an experimental engine hidden behind VOICEBOX_EXPERIMENTAL_ENGINES.

With the flag unset the engine must not show up anywhere (engine list, model
configs, /engines, OpenAI model list) and must refuse to build or generate.
With it set, the engine registers like any cloning engine. The backend itself
is checked against a stand-in model, so no weights are downloaded.
"""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import backends
from backend.backends import (
    TTS_ENGINES,
    enabled_tts_engines,
    get_all_model_configs,
    get_model_config,
    get_tts_backend_for_engine,
    is_tts_engine_enabled,
    zonos3_backend,
)
from backend.models import GenerationRequest
from backend.services import engine_capabilities as caps
from backend.services.profiles import CLONING_ENGINES

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.delenv("VOICEBOX_EXPERIMENTAL_ENGINES", raising=False)
    backends._tts_backends.pop("zonos3", None)
    yield
    backends._tts_backends.pop("zonos3", None)


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv("VOICEBOX_EXPERIMENTAL_ENGINES", "zonos3")
    backends._tts_backends.pop("zonos3", None)
    yield
    backends._tts_backends.pop("zonos3", None)


# ── The flag ────────────────────────────────────────────────────────


def test_hidden_by_default(flag_off):
    assert not is_tts_engine_enabled("zonos3")
    assert enabled_tts_engines() == TTS_ENGINES
    assert get_model_config("zonos3-mini") is None
    assert all(cfg.engine != "zonos3" for cfg in get_all_model_configs())
    assert "zonos3" not in [e["engine"] for e in caps.build_engine_capabilities()]


def test_disabled_engine_refuses_to_build_or_generate(flag_off):
    with pytest.raises(ValueError, match="Unknown TTS engine"):
        get_tts_backend_for_engine("zonos3")
    with pytest.raises(ValueError, match="VOICEBOX_EXPERIMENTAL_ENGINES=zonos3"):
        caps.check_generation_controls(
            engine="zonos3", model_size=None, language="en", instruct=None, personality=False, profile=None
        )


def test_openai_model_list_hides_it(flag_off):
    from backend.routes.openai_compat import _model_entries

    assert "zonos3" not in [m["id"] for m in _model_entries()]
    assert "zonos3-mini" not in [m["id"] for m in _model_entries()]


@pytest.mark.parametrize("value", ["zonos3", " ZONOS3 ", "kokoro,zonos3"])
def test_flag_parsing(monkeypatch, value):
    monkeypatch.setenv("VOICEBOX_EXPERIMENTAL_ENGINES", value)
    assert is_tts_engine_enabled("zonos3")


def test_flag_only_unlocks_experimental_engines(monkeypatch):
    monkeypatch.setenv("VOICEBOX_EXPERIMENTAL_ENGINES", "not-an-engine")
    assert enabled_tts_engines() == TTS_ENGINES


def test_enabled_engine_registers(flag_on):
    engines = enabled_tts_engines()
    assert list(engines)[: len(TTS_ENGINES)] == list(TTS_ENGINES)
    assert list(engines)[-1] == "zonos3"

    cfg = get_model_config("zonos3-mini")
    assert cfg is not None
    assert cfg.engine == "zonos3"
    assert cfg.hf_repo_id == zonos3_backend.ZONOS3_HF_REPO
    assert cfg.licence == "Apache-2.0"
    assert not cfg.supports_instruct
    assert "sw" not in cfg.languages
    assert {"en", "es", "ja", "de", "fr", "zh", "he", "ar"} <= set(cfg.languages)

    entry = {e["engine"]: e for e in caps.build_engine_capabilities()}["zonos3"]
    assert entry["voice_types"] == ["cloned"]
    assert entry["instruct"] is False

    assert isinstance(get_tts_backend_for_engine("zonos3"), zonos3_backend.Zonos3Backend)
    caps.check_generation_controls(
        engine="zonos3", model_size=None, language="ja", instruct=None, personality=False, profile=None
    )
    with pytest.raises(ValueError, match="can't speak language 'sw'"):
        caps.check_generation_controls(
            engine="zonos3", model_size=None, language="sw", instruct=None, personality=False, profile=None
        )
    with pytest.raises(ValueError, match="instruct"):
        caps.check_generation_controls(
            engine="zonos3", model_size=None, language="en", instruct="happier", personality=False, profile=None
        )


def test_request_models_accept_the_engine():
    assert GenerationRequest(profile_id="p", text="hi", engine="zonos3").engine == "zonos3"
    assert "zonos3" in CLONING_ENGINES


# ── Vendored code and languages ─────────────────────────────────────


def test_vendored_code_matches_pinned_weights():
    script = (REPO / "scripts" / "sync-zonos3-mini.py").read_text(encoding="utf-8")
    revision = re.search(r'^DEFAULT_REVISION = "([0-9a-f]{40})"$', script, re.M).group(1)
    assert revision == zonos3_backend.ZONOS3_HF_REVISION

    vendor = REPO / "backend" / "vendor" / "zonos3_mini"
    for name in ("NOTICE", "licenses/ZONOS3-MIT.txt", "configuration_zonos3.py", "modeling_zonos3.py"):
        assert (vendor / name).is_file(), name


def test_every_language_maps_to_a_model_code(flag_on):
    from backend.vendor.zonos3_mini import Zonos3MiniConfig

    assert Zonos3MiniConfig.model_type == "zonos3_mini"

    model_codes = {
        "ar", "bg", "bn", "cmn", "cs", "da", "de", "el", "en_gb", "en_us", "es", "fi", "fr_fr", "gu", "he",
        "hi", "hu", "id", "it", "ja", "ka", "kn", "ko", "ml", "mr", "ms", "nl", "no", "or", "pa", "pl",
        "pt_br", "ro", "ru", "sk", "sv", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi",
    }  # fmt: skip
    for code in get_model_config("zonos3-mini").languages:
        assert zonos3_backend.zonos3_language(code) in model_codes, code
    assert zonos3_backend.zonos3_language("en") == "en_us"
    assert zonos3_backend.zonos3_language("zh") == "cmn"


# ── Backend against a stand-in model ────────────────────────────────


class _FakeModel:
    def __init__(self):
        self.embed_calls = 0
        self.generate_kwargs = None

    def embed_speaker(self, waveform, sample_rate):
        self.embed_calls += 1
        assert waveform.ndim == 2
        assert waveform.dtype == np.float32
        return torch.ones(192)

    def generate(self, text, **kwargs):
        self.generate_kwargs = dict(kwargs, text=text)
        return SimpleNamespace(waveform=torch.zeros(4410), sampling_rate=44100)


@pytest.fixture
def backend_with_fake_model(tmp_path, monkeypatch):
    import soundfile as sf

    from backend.utils import cache

    monkeypatch.setattr(cache, "_get_cache_dir", lambda: tmp_path)
    cache.clear_voice_prompt_memory_cache()
    clip = tmp_path / "ref.wav"
    sf.write(clip, np.zeros(22050, dtype=np.float32), 22050)

    backend = zonos3_backend.Zonos3Backend()
    backend.model = _FakeModel()
    backend._device = "cpu"
    yield backend, str(clip)
    cache.clear_voice_prompt_memory_cache()


def test_voice_prompt_is_a_cached_speaker_embedding(backend_with_fake_model):
    backend, clip = backend_with_fake_model

    prompt, cached = asyncio.run(backend.create_voice_prompt(clip, "reference text"))
    assert cached is False
    assert prompt["speaker_embedding"].shape == (192,)

    again, cached = asyncio.run(backend.create_voice_prompt(clip, "reference text"))
    assert cached is True
    assert backend.model.embed_calls == 1
    assert torch.equal(again["speaker_embedding"], prompt["speaker_embedding"])


def test_generate_passes_embedding_language_and_seed(backend_with_fake_model):
    backend, clip = backend_with_fake_model
    prompt, _ = asyncio.run(backend.create_voice_prompt(clip, "reference text"))

    audio, sample_rate = asyncio.run(backend.generate("Bonjour.", prompt, language="fr", seed=7))

    kwargs = backend.model.generate_kwargs
    assert kwargs["text"] == "Bonjour."
    assert kwargs["language"] == "fr_fr"
    assert kwargs["seed"] == 7
    assert kwargs["speaker_embedding"].shape == (192,)
    assert sample_rate == 44100
    assert audio.dtype == np.float32
    assert audio.shape == (4410,)


def test_generate_needs_a_cloned_voice(backend_with_fake_model):
    backend, _ = backend_with_fake_model
    with pytest.raises(ValueError, match="speaker embedding"):
        asyncio.run(backend.generate("Hi.", {"voice_type": "preset"}, language="en"))
