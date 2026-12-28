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
    assert cfg.needs_trim
    assert "sw" not in cfg.languages
    assert {"en", "es", "ja", "de", "fr", "zh", "he", "ar", "mr"} <= set(cfg.languages)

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


# ── Device and dtype ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("device", "bf16_supported", "expected"),
    [
        ("cpu", False, torch.bfloat16),
        ("cuda", True, torch.bfloat16),
        ("cuda", False, torch.float32),
    ],
)
def test_model_dtype(monkeypatch, device, bf16_supported, expected):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16_supported)
    assert zonos3_backend.model_dtype(device) is expected


def test_device_selection_never_opts_into_other_accelerators(monkeypatch):
    calls = []

    def fake_get_torch_device(**kwargs):
        calls.append(kwargs)
        return "cpu"

    monkeypatch.setattr(zonos3_backend, "get_torch_device", fake_get_torch_device)
    assert zonos3_backend.Zonos3Backend()._get_device() == "cpu"
    assert calls == [{}]  # allow_mps / allow_xpu / allow_directml all left at False


@pytest.mark.parametrize(
    ("device", "bf16_supported", "expected_dtype"),
    [("cuda", True, torch.bfloat16), ("cuda", False, torch.float32), ("cpu", True, torch.bfloat16)],
)
def test_load_pins_revision_and_places_model(monkeypatch, device, bf16_supported, expected_dtype):
    import contextlib

    import huggingface_hub

    from backend.vendor import zonos3_mini

    downloads, loads, moved = [], [], []

    class _Loaded:
        def to(self, target):
            moved.append(target)
            return self

        def eval(self):
            return self

    def fake_from_pretrained(path, **kwargs):
        loads.append((path, kwargs))
        return _Loaded()

    def fake_snapshot_download(**kwargs):
        downloads.append(kwargs)
        return "/snapshots/zonos3"

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16_supported)
    monkeypatch.setattr(zonos3_backend, "get_torch_device", lambda **kwargs: device)
    monkeypatch.setattr(zonos3_backend, "model_load_progress", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(zonos3_backend, "is_model_cached", lambda *a, **k: True)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(zonos3_mini.Zonos3MiniForTextToSpeech, "from_pretrained", fake_from_pretrained)

    backend = zonos3_backend.Zonos3Backend()
    asyncio.run(backend.load_model())

    assert downloads == [
        {
            "repo_id": zonos3_backend.ZONOS3_HF_REPO,
            "revision": zonos3_backend.ZONOS3_HF_REVISION,
            "token": None,
            "allow_patterns": zonos3_backend.ZONOS3_WEIGHT_FILES,
        }
    ]
    assert loads == [("/snapshots/zonos3", {"dtype": expected_dtype})]
    assert moved == [device]
    assert backend._device == device


def test_generate_returns_cpu_float32_from_a_gpu_tensor(backend_with_fake_model):
    backend, clip = backend_with_fake_model
    prompt, _ = asyncio.run(backend.create_voice_prompt(clip, "reference text"))

    class _GpuLikeWaveform:
        """Stands in for a CUDA tensor: numpy() only works after cpu()."""

        def __init__(self):
            self.on_cpu = False

        def detach(self):
            return self

        def cpu(self):
            self.on_cpu = True
            return self

        def numpy(self):
            assert self.on_cpu, "waveform was not moved to the CPU before numpy()"
            return np.zeros(441, dtype=np.float64)

    backend.model.generate = lambda text, **kwargs: SimpleNamespace(waveform=_GpuLikeWaveform(), sampling_rate=44100)
    audio, _ = asyncio.run(backend.generate("Hi.", prompt, language="en"))
    assert audio.dtype == np.float32


def test_codec_autocast_follows_bf16_support(monkeypatch):
    from backend.vendor.zonos3_mini import modeling_zonos3

    seen = []
    fake_codec = SimpleNamespace(_forward=lambda codes, bf16: seen.append(bf16))
    cuda_codes = SimpleNamespace(device=SimpleNamespace(type="cuda"))

    for supported in (True, False):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, supported=supported, **k: supported)
        modeling_zonos3.Zonos3MiniCodec.forward(fake_codec, cuda_codes)
    modeling_zonos3.Zonos3MiniCodec.forward(fake_codec, SimpleNamespace(device=SimpleNamespace(type="cpu")))
    assert seen == [True, False, False]


def test_codec_tf32_flags_are_restored_across_overlapping_decodes():
    import threading

    from backend.vendor.zonos3_mini import modeling_zonos3

    original = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        barrier = threading.Barrier(2, timeout=5)
        inside = []

        class _Codec:
            latent = staticmethod(lambda codes: codes)
            stages = ()
            head = staticmethod(lambda x: x)

            @staticmethod
            def resample(x):
                inside.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
                return x

            def __init__(self):
                self.c = {"hop": 1}

            def _forward(self, codes, bf16):
                return modeling_zonos3.Zonos3MiniCodec._forward(self, codes, bf16)

        codes = torch.zeros(1, 4, dtype=torch.long)

        def decode():
            barrier.wait()
            modeling_zonos3.Zonos3MiniCodec.forward(_Codec(), codes)

        threads = [threading.Thread(target=decode) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert inside == [(False, False), (False, False)]
        assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (True, True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = original


# ── Pinned-revision download tracking ───────────────────────────────


def test_fresh_pinned_download_is_verified_and_counts_as_cached(tmp_path, monkeypatch):
    from huggingface_hub import constants as hf_constants

    from backend.backends import ZONOS3_HF_REVISION
    from backend.backends.base import is_model_cached
    from backend.utils import download_state

    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    repo = zonos3_backend.ZONOS3_HF_REPO
    assert download_state.pinned_revision(repo) == ZONOS3_HF_REVISION
    assert download_state.pinned_revision("someone/else") == "main"

    # snapshot_download(revision=<sha>) leaves a snapshot for the commit and no refs/main.
    snapshot = download_state.repo_cache_dir(repo) / "snapshots" / ZONOS3_HF_REVISION
    snapshot.mkdir(parents=True)

    # Files on disk without a verification record (e.g. an interrupted download
    # whose marker an older build wrote under another name) are not installed.
    for name in zonos3_backend.ZONOS3_WEIGHT_FILES:
        (snapshot / name).write_text("x")
    assert not is_model_cached(repo)
    assert not is_model_cached(repo, required_files=zonos3_backend.ZONOS3_WEIGHT_FILES)

    download_state.mark_download_started(repo)
    assert download_state.is_download_in_progress(repo)
    assert not is_model_cached(repo, required_files=zonos3_backend.ZONOS3_WEIGHT_FILES)

    for name in zonos3_backend.ZONOS3_WEIGHT_FILES:
        (snapshot / name).write_text("x")
    assert download_state.mark_download_verified(repo)
    assert not download_state.is_download_in_progress(repo)
    assert download_state.verified_snapshot_complete(repo) is True
    assert is_model_cached(repo, required_files=zonos3_backend.ZONOS3_WEIGHT_FILES)
    assert is_model_cached(repo)

    (snapshot / "model.safetensors").unlink()
    assert download_state.verified_snapshot_complete(repo) is False
    assert not is_model_cached(repo)


# ── Saved defaults after opting out ─────────────────────────────────


def test_saved_default_falls_back_when_the_flag_is_off(flag_off):
    from backend.services import profiles

    profile = SimpleNamespace(id="p", voice_type="cloned", default_engine="zonos3", preset_engine=None)
    assert profiles.default_engine_for_profile(profile) == "qwen"


def test_saved_default_is_used_when_the_flag_is_on(flag_on):
    from backend.services import profiles

    profile = SimpleNamespace(id="p", voice_type="cloned", default_engine="zonos3", preset_engine=None)
    assert profiles.default_engine_for_profile(profile) == "zonos3"


@pytest.fixture
def profile_db(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend import config
    from backend.database import Base

    monkeypatch.setattr(config, "_data_dir", tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path / 'profiles.db'}")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def test_a_disabled_experimental_default_is_refused_only_when_set(profile_db, monkeypatch):
    from backend.models import VoiceProfileCreate
    from backend.services import profiles

    monkeypatch.setenv("VOICEBOX_EXPERIMENTAL_ENGINES", "zonos3")
    saved = asyncio.run(
        profiles.create_profile(VoiceProfileCreate(name="v", language="en", default_engine="zonos3"), profile_db)
    )
    assert saved.default_engine == "zonos3"

    monkeypatch.delenv("VOICEBOX_EXPERIMENTAL_ENGINES")
    with pytest.raises(ValueError, match="experimental"):
        asyncio.run(
            profiles.create_profile(VoiceProfileCreate(name="w", language="en", default_engine="zonos3"), profile_db)
        )

    renamed = asyncio.run(
        profiles.update_profile(saved.id, VoiceProfileCreate(name="renamed", language="en"), profile_db)
    )
    assert renamed.name == "renamed"
    assert renamed.default_engine == "zonos3"

    other = asyncio.run(profiles.create_profile(VoiceProfileCreate(name="x", language="en"), profile_db))
    with pytest.raises(ValueError, match="experimental"):
        asyncio.run(
            profiles.update_profile(
                other.id, VoiceProfileCreate(name="x", language="en", default_engine="zonos3"), profile_db
            )
        )
