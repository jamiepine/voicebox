"""Parakeet TDT 0.6B v3 beside Whisper: engine selection, timestamp mapping, language refusal.

No weights load here. The router is exercised with fake engines, the token
mapping with hand-made tokens, and the routes with a fake STT backend. A real
transcription runs only with VOICEBOX_SLOW_STT_TESTS=1 (it downloads ~670 MB).
"""

import asyncio
import io
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from starlette.testclient import TestClient

from backend import backends
from backend.backends import (
    PARAKEET_LANGUAGES,
    PARAKEET_MLX_REPO,
    PARAKEET_MODEL_NAME,
    PARAKEET_MODEL_SIZE,
    PARAKEET_ONNX_REPO,
    PINNED_HF_REVISIONS,
    STT_MODEL_SIZES,
    UnsupportedSTTLanguageError,
    get_model_config,
    get_stt_model_configs,
    parakeet_backend as pb,
    stt_language_error,
    stt_model_loaded,
    stt_model_name,
)
from backend.backends.stt_router import PARAKEET, STTModelBusyError, STTRouter
from backend.utils.transcript import TimedTranscript, to_srt

REPO_ROOT = Path(__file__).resolve().parents[2]


def tok(text, start, end, probability=None):
    return pb.TimedToken(text, start, end, probability)


# ─── Model registry ─────────────────────────────────────────────────────────


def test_parakeet_is_an_stt_model_and_whisper_stays_first():
    sizes = [cfg.model_size for cfg in get_stt_model_configs()]
    assert sizes == ["base", "small", "medium", "large", "turbo", PARAKEET_MODEL_SIZE]
    assert tuple(sizes) == STT_MODEL_SIZES
    cfg = get_model_config(PARAKEET_MODEL_NAME)
    assert cfg.engine == "parakeet"
    assert cfg.licence == "CC-BY-4.0"
    assert backends.licence_allows_commercial_use(cfg.licence) is True
    assert sorted(cfg.languages) == sorted(PARAKEET_LANGUAGES)
    assert len(PARAKEET_LANGUAGES) == 25


@pytest.mark.parametrize(("backend_type", "repo"), [("mlx", PARAKEET_MLX_REPO), ("pytorch", PARAKEET_ONNX_REPO)])
def test_parakeet_repo_follows_the_runtime(monkeypatch, backend_type, repo):
    monkeypatch.setattr(backends, "get_backend_type", lambda: backend_type)
    cfg = next(c for c in get_stt_model_configs() if c.engine == "parakeet")
    assert cfg.hf_repo_id == repo
    assert repo in PINNED_HF_REVISIONS


def test_capture_settings_default_is_still_whisper_turbo():
    from backend.models import CaptureSettingsResponse, CaptureSettingsUpdate, TranscriptionRequest

    assert CaptureSettingsResponse().stt_model == "turbo"
    assert CaptureSettingsUpdate(stt_model=PARAKEET_MODEL_SIZE).stt_model == PARAKEET_MODEL_SIZE
    assert TranscriptionRequest(model=PARAKEET_MODEL_SIZE).model == PARAKEET_MODEL_SIZE


def test_model_names():
    assert stt_model_name("turbo") == "whisper-turbo"
    assert stt_model_name(PARAKEET_MODEL_SIZE) == PARAKEET_MODEL_NAME


def test_frontend_language_list_matches_backend():
    source = (REPO_ROOT / "app/src/lib/constants/stt.ts").read_text(encoding="utf-8")
    block = re.search(r"PARAKEET_LANGUAGES[^=]*=\s*new Set\(\[(.*?)\]\)", source, re.S).group(1)
    assert set(re.findall(r"'([a-z]{2})'", block)) == set(PARAKEET_LANGUAGES)


# ─── Language handling ──────────────────────────────────────────────────────


@pytest.mark.parametrize("language", [None, "", "auto", "en", "de", "pt-BR", "uk", "sl"])
def test_parakeet_accepts_its_languages_and_auto_detect(language):
    assert stt_language_error(PARAKEET_MODEL_SIZE, language) is None


@pytest.mark.parametrize("language", ["ja", "zh", "ko", "ar", "hi", "tr", "no"])
def test_parakeet_refuses_other_languages_with_a_pointer_to_whisper(language):
    message = stt_language_error(PARAKEET_MODEL_SIZE, language)
    assert "25 European languages" in message
    assert "Whisper" in message


def test_whisper_takes_every_language():
    assert stt_language_error("turbo", "ja") is None


def test_refusal_names_the_language():
    assert "Japanese" in stt_language_error(PARAKEET_MODEL_SIZE, "ja")


# ─── Token → transcript mapping ─────────────────────────────────────────────


def test_tokens_group_into_whisper_style_words():
    tokens = [
        tok(" I", 0.16, 0.32, 0.99),
        tok(" w", 0.32, 0.4, 0.9),
        tok("ent", 0.4, 0.56, 0.8),
        tok(" home", 0.56, 0.9),
        tok(".", 0.9, 1.0),
    ]
    words = pb.tokens_to_words(tokens)
    assert [(w["word"], w["start"], w["end"]) for w in words] == [
        (" I", 0.16, 0.32),
        (" went", 0.32, 0.56),
        (" home.", 0.56, 1.0),
    ]
    assert words[0]["probability"] == 0.99
    assert words[1]["probability"] == pytest.approx(0.85)
    assert "probability" not in words[2]


def test_first_token_without_space_and_bare_boundary_tokens_open_words():
    words = pb.tokens_to_words([tok("Hal", 0.0, 0.2), tok("lo", 0.2, 0.3), tok(" ", 0.3, 0.3), tok("4", 0.4, 0.5), tok("2", 0.5, 0.6)])
    assert [w["word"] for w in words] == [" Hallo", " 42"]


def test_segments_split_at_sentences_pauses_and_length():
    def w(text, start, end):
        return {"word": f" {text}", "start": start, "end": end}

    sentence = [w("Hi", 0.0, 0.3), w("there.", 0.3, 0.6), w("Next", 0.7, 1.0), w("one", 1.0, 1.2)]
    assert [s["text"] for s in pb.words_to_segments(sentence)] == ["Hi there.", "Next one"]

    pause = [w("before", 0.0, 0.5), w("after", 0.5 + pb.PAUSE_SECONDS, 2.0)]
    assert [s["text"] for s in pb.words_to_segments(pause)] == ["before", "after"]

    run_on = [w(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(60)]
    segments = pb.words_to_segments(run_on)
    assert len(segments) > 1
    assert all(s["end"] - s["start"] <= pb.MAX_SEGMENT_SECONDS for s in segments)
    assert " ".join(s["text"] for s in segments) == " ".join(f"w{i}" for i in range(60))

    clause = [w(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(14)]
    clause[12]["word"] += ","
    assert next(s["words"][-1]["word"] for s in pb.words_to_segments(clause)) == " w12,"


def test_transcript_has_whisper_shape_and_words_only_when_asked():
    tokens = [tok(" Hello", 0.1, 0.5, 0.9), tok(" there", 0.5, 0.8), tok(".", 0.8, 0.9), tok(" General", 1.2, 1.6), tok(" Kenobi", 1.6, 2.2), tok(".", 2.2, 2.4)]
    plain = pb.transcript_from_tokens(tokens, 2.0, "pt-BR")
    assert isinstance(plain, TimedTranscript)
    assert plain.text == "Hello there. General Kenobi."
    assert plain.language == "pt"
    assert plain.duration == 2.0
    assert [(s.id, s.start, s.end, s.text, s.words) for s in plain.segments] == [
        (0, 0.1, 0.9, "Hello there.", None),
        (1, 1.2, 2.0, "General Kenobi.", None),  # clamped to the clip
    ]
    timed = pb.transcript_from_tokens(tokens, 2.0, None, word_timestamps=True)
    assert timed.language is None
    assert pb.transcript_from_tokens(tokens, 2.0, "auto").language is None
    assert [(w.word, w.start, w.end) for w in timed.segments[0].words] == [(" Hello", 0.1, 0.5), (" there.", 0.5, 0.9)]
    assert timed.segments[0].words[0].probability == 0.9
    assert to_srt(timed.segments) == (
        "1\n00:00:00,100 --> 00:00:00,900\nHello there.\n\n2\n00:00:01,200 --> 00:00:02,000\nGeneral Kenobi.\n"
    )


def test_empty_audio_gives_an_empty_transcript():
    transcript = pb.transcript_from_tokens([], 0.0)
    assert transcript.text == ""
    assert transcript.segments == []


def test_onnx_result_mapping():
    result = SimpleNamespace(
        text="Hi there",
        tokens=[" Hi", " the", "re"],
        timestamps=[0.16, 0.48, 0.64],
        end_timestamps=[0.4, 0.64, 0.8],
        logprobs=[0.0, np.log(0.5), np.log(0.25)],
    )
    tokens = pb.onnx_tokens(result)
    assert [(t.text, t.start, t.end) for t in tokens] == [(" Hi", 0.16, 0.4), (" the", 0.48, 0.64), ("re", 0.64, 0.8)]
    assert [round(t.probability, 3) for t in tokens] == [1.0, 0.5, 0.25]

    older = SimpleNamespace(text="Hi there", tokens=[" Hi", " there"], timestamps=[0.16, 0.48])
    assert [(t.start, t.end, t.probability) for t in pb.onnx_tokens(older)] == [(0.16, 0.48, None), (0.48, 0.48, None)]


def test_long_audio_is_decoded_in_windows_on_one_timeline():
    sr = pb.SAMPLE_RATE
    seconds = 150
    audio = np.full(sr * seconds, 0.1, dtype=np.float32)
    for second in (55, 115):  # quiet spots near each window boundary
        audio[second * sr : second * sr + sr // 2] = 0.0
    seen = []

    def decode(chunk):
        seen.append(len(chunk) / sr)
        return [tok(" word", 1.0, 1.5)]

    tokens = pb.decode_in_windows(audio, decode)
    assert len(seen) == 3
    assert sum(seen) == pytest.approx(seconds)
    assert all(length <= pb.WINDOW_SECONDS + pb.BOUNDARY_SEARCH_SECONDS for length in seen)
    starts = [t.start for t in tokens]
    assert starts[0] == 1.0
    assert starts == sorted(starts)
    assert starts[1] == pytest.approx(seen[0] + 1.0)


# ─── Router: engine selection ───────────────────────────────────────────────


class FakeEngine:
    def __init__(self, name, model_size):
        self.name = name
        self.model_size = model_size
        self.loaded = False
        self.calls = []
        self.unloads = 0
        self.gate = None

    def is_loaded(self):
        return self.loaded

    def _is_model_cached(self, size):
        return (self.name, size)

    async def load_model(self, size=None):
        self.loaded = True
        if self.name == "whisper":
            self.model_size = size
        self.calls.append(("load", size))

    def unload_model(self):
        self.loaded = False
        self.unloads += 1

    async def transcribe(self, path, language=None, model_size=None):
        self.loaded = True
        self.calls.append(("text", language, model_size))
        if self.gate:
            await self.gate.wait()
        return self.name

    async def transcribe_timed(self, path, language=None, model_size=None, word_timestamps=False):
        self.loaded = True
        self.calls.append(("timed", language, model_size, word_timestamps))
        return TimedTranscript(text=self.name)


@pytest.fixture
def router():
    whisper = FakeEngine("whisper", "turbo")
    parakeet = FakeEngine("parakeet", PARAKEET_MODEL_SIZE)
    made = []

    def factory():
        made.append(parakeet)
        return parakeet

    stt = STTRouter(whisper, factory)
    stt.made = made
    return stt, whisper, parakeet


def test_router_dispatches_on_the_model_id(router):
    stt, whisper, parakeet = router
    assert asyncio.run(stt.transcribe("a.wav", "en", "turbo")) == "whisper"
    assert stt.made == []  # Parakeet is built only when asked for
    assert asyncio.run(stt.transcribe("a.wav", "de", PARAKEET_MODEL_SIZE)) == "parakeet"
    timed = asyncio.run(stt.transcribe_timed("a.wav", None, PARAKEET_MODEL_SIZE, word_timestamps=True))
    assert timed.text == "parakeet"
    assert parakeet.calls == [("text", "de", PARAKEET_MODEL_SIZE), ("timed", None, PARAKEET_MODEL_SIZE, True)]
    assert whisper.calls == [("text", "en", "turbo")]
    assert stt._is_model_cached(PARAKEET_MODEL_SIZE) == ("parakeet", PARAKEET_MODEL_SIZE)
    assert stt._is_model_cached("small") == ("whisper", "small")


def test_no_model_means_whisper(router):
    stt, _whisper, _parakeet = router
    asyncio.run(stt.load_model(PARAKEET_MODEL_SIZE))
    assert stt.model_size == "turbo"
    assert asyncio.run(stt.transcribe("a.wav")) == "whisper"


def test_unsupported_language_never_reaches_parakeet(router):
    stt, _whisper, parakeet = router
    with pytest.raises(UnsupportedSTTLanguageError, match="Whisper"):
        asyncio.run(stt.transcribe_timed("a.wav", "ja", PARAKEET_MODEL_SIZE))
    assert parakeet.calls == []
    assert isinstance(UnsupportedSTTLanguageError("x"), ValueError)  # captures map ValueError to 400


def test_switching_engines_unloads_the_idle_one(router):
    stt, whisper, parakeet = router
    asyncio.run(stt.load_model("turbo"))
    assert stt_model_loaded(stt, "turbo")
    assert not stt_model_loaded(stt, "base")
    asyncio.run(stt.transcribe("a.wav", None, PARAKEET_MODEL_SIZE))
    assert whisper.unloads == 1
    assert not whisper.loaded
    assert stt.is_model_loaded(PARAKEET_MODEL_SIZE)
    asyncio.run(stt.transcribe("a.wav", None, "turbo"))
    assert parakeet.unloads == 1
    assert stt.is_loaded()
    stt.unload_model()
    assert not stt.is_loaded()


def test_a_busy_engine_is_not_unloaded_under_a_running_call(router):
    stt, whisper, parakeet = router

    async def scenario():
        whisper.gate = asyncio.Event()
        running = asyncio.ensure_future(stt.transcribe("a.wav", None, "turbo"))
        await asyncio.sleep(0)
        await stt.transcribe("b.wav", None, PARAKEET_MODEL_SIZE)
        assert whisper.loaded
        assert whisper.unloads == 0
        whisper.gate.set()
        assert await running == "whisper"
        # Whisper was superseded while it ran, so it goes once its call ends.
        assert whisper.unloads == 1
        assert not whisper.loaded
        assert parakeet.loaded

    asyncio.run(scenario())


def test_the_engine_still_in_use_stays_when_the_superseding_call_ends_first(router):
    stt, whisper, parakeet = router

    async def scenario():
        parakeet.gate = asyncio.Event()
        running = asyncio.ensure_future(stt.transcribe("a.wav", None, PARAKEET_MODEL_SIZE))
        await asyncio.sleep(0)
        await stt.transcribe("b.wav", None, "turbo")
        assert parakeet.loaded
        assert whisper.loaded
        parakeet.gate.set()
        await running
        assert not parakeet.loaded
        assert whisper.loaded

    asyncio.run(scenario())


def test_named_unload_refuses_an_engine_in_use(router):
    stt, _whisper, parakeet = router

    async def scenario():
        parakeet.gate = asyncio.Event()
        running = asyncio.ensure_future(stt.transcribe("a.wav", None, PARAKEET_MODEL_SIZE))
        await asyncio.sleep(0)
        with pytest.raises(STTModelBusyError):
            stt.unload_model_size(PARAKEET_MODEL_SIZE)
        assert parakeet.loaded
        assert stt.unload_model_size("small") is False  # another Whisper size isn't in use
        parakeet.gate.set()
        await running
        assert stt.unload_model_size(PARAKEET_MODEL_SIZE) is True

    asyncio.run(scenario())


def test_unload_by_size(router):
    stt, _whisper, parakeet = router
    asyncio.run(stt.load_model(PARAKEET_MODEL_SIZE))
    assert stt.unload_model_size("turbo") is False
    assert stt.unload_model_size(PARAKEET_MODEL_SIZE) is True
    assert not parakeet.loaded


def test_models_page_load_and_unload_go_through_the_router(monkeypatch, router):
    from backend.services import transcribe as transcribe_svc

    stt, _whisper, _parakeet = router
    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: stt)
    cfg = get_model_config(PARAKEET_MODEL_NAME)
    assert backends.check_model_loaded(cfg) is False
    asyncio.run(backends.get_model_load_func(cfg)())
    assert backends.check_model_loaded(cfg) is True
    assert backends.unload_model_by_config(cfg) is True
    assert backends.check_model_loaded(cfg) is False


def test_load_stt_model_tracks_the_parakeet_download(monkeypatch, router):
    stt, _whisper, parakeet = router
    tracked = []

    async def fake_track(config, load, *, force=False):
        tracked.append(config.model_name)
        await load()

    monkeypatch.setattr(backends, "track_model_download", fake_track)
    asyncio.run(backends.load_stt_model(stt, PARAKEET_MODEL_SIZE))
    asyncio.run(backends.load_stt_model(stt, "small"))
    assert tracked == [PARAKEET_MODEL_NAME, "whisper-small"]
    assert parakeet.calls == [("load", PARAKEET_MODEL_SIZE)]


def test_platform_router_builds_the_right_parakeet_runtime(monkeypatch):
    monkeypatch.setattr(backends, "get_backend_type", lambda: "pytorch")
    stt = backends._make_stt_backend()
    assert isinstance(stt, STTRouter)
    assert type(stt.parakeet).__name__ == "ParakeetONNXBackend"
    assert stt.model_size == stt.whisper.model_size


def test_models_routes_answer_409_while_parakeet_is_in_use(monkeypatch, router):
    from backend.routes import models as models_routes
    from backend.services import transcribe as transcribe_svc

    stt, _whisper, parakeet = router
    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: stt)
    asyncio.run(stt.load_model(PARAKEET_MODEL_SIZE))
    stt._busy[PARAKEET] += 1
    app = FastAPI()
    app.include_router(models_routes.router)
    client = TestClient(app)
    assert client.post(f"/models/{PARAKEET_MODEL_NAME}/unload").status_code == 409
    assert client.post("/models/unload", json={"model_name": PARAKEET_MODEL_NAME}).status_code == 409
    assert client.delete(f"/models/{PARAKEET_MODEL_NAME}").status_code == 409
    assert parakeet.loaded


def test_captures_refuse_an_uncovered_language_before_loading(monkeypatch, router):
    from unittest.mock import MagicMock

    from backend.services import captures as captures_svc

    stt, _whisper, parakeet = router
    monkeypatch.setattr(captures_svc, "get_whisper_model", lambda: stt)
    loads = []

    async def fake_load(_backend, size):
        loads.append(size)

    monkeypatch.setattr(captures_svc, "load_stt_model", fake_load)
    with pytest.raises(UnsupportedSTTLanguageError):
        asyncio.run(
            captures_svc.create_capture(
                audio_bytes=b"", filename="a.wav", source="file", language="ja", stt_model=PARAKEET_MODEL_SIZE, db=None
            )
        )
    with pytest.raises(UnsupportedSTTLanguageError):
        asyncio.run(captures_svc.retranscribe_capture("c1", PARAKEET_MODEL_SIZE, "ja", MagicMock()))
    assert loads == []
    assert parakeet.calls == []


def test_retranscribe_accepts_every_parakeet_language():
    from backend.models import CaptureRetranscribeRequest

    for code in sorted(PARAKEET_LANGUAGES):
        assert CaptureRetranscribeRequest(model=PARAKEET_MODEL_SIZE, language=code).language == code


# ─── Routes ─────────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch, router):
    from backend.routes import openai_compat, transcription
    from backend.services import transcribe as transcribe_svc

    stt, _whisper, _parakeet = router
    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: stt)

    async def fake_load(_backend, _size):
        return None

    monkeypatch.setattr(backends, "load_stt_model", fake_load)
    app = FastAPI()
    app.include_router(transcription.router)
    app.include_router(openai_compat.router)
    openai_compat.install_error_handlers(app)
    return TestClient(app)


def _wav(seconds=1.0):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def test_transcribe_route_runs_parakeet(client, router):
    _stt, _whisper, parakeet = router
    res = client.post("/transcribe", data={"model": PARAKEET_MODEL_SIZE, "timestamps": "words"}, files={"file": ("a.wav", _wav())})
    assert res.status_code == 200, res.text
    assert parakeet.calls == [("timed", None, PARAKEET_MODEL_SIZE, True)]


def test_transcribe_route_refuses_parakeet_for_japanese(client, router):
    _stt, _whisper, parakeet = router
    res = client.post("/transcribe", data={"model": PARAKEET_MODEL_SIZE, "language": "ja"}, files={"file": ("a.wav", _wav())})
    assert res.status_code == 400
    assert "Whisper" in res.json()["detail"]
    assert parakeet.calls == []


def test_openai_route_accepts_parakeet_ids_and_refuses_other_languages(client, router):
    _stt, _whisper, parakeet = router
    models = {m["id"] for m in client.get("/v1/models").json()["data"]}
    assert {PARAKEET_MODEL_SIZE, PARAKEET_MODEL_NAME} <= models

    res = client.post(
        "/v1/audio/transcriptions",
        data={"model": PARAKEET_MODEL_NAME, "language": "ja"},
        files={"file": ("a.wav", _wav())},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "unsupported_language"

    res = client.post(
        "/v1/audio/transcriptions",
        data={"model": PARAKEET_MODEL_NAME, "language": "de", "response_format": "text"},
        files={"file": ("a.wav", _wav())},
    )
    assert res.status_code == 200, res.text
    assert parakeet.calls == [("text", "de", PARAKEET_MODEL_SIZE)]


def test_capture_settings_refuse_parakeet_with_an_uncovered_language(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.database import get_db
    from backend.database.models import Base
    from backend.routes import settings as settings_routes

    engine = create_engine(f"sqlite:///{tmp_path / 's.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)

    def _db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[get_db] = _db
    client = TestClient(app)

    assert client.put("/settings/captures", json={"language": "ja"}).status_code == 200
    res = client.put("/settings/captures", json={"stt_model": PARAKEET_MODEL_SIZE})
    assert res.status_code == 400
    assert "Japanese" in res.json()["detail"]
    assert client.put("/settings/captures", json={"stt_model": PARAKEET_MODEL_SIZE, "language": "fr"}).status_code == 200
    assert client.put("/settings/captures", json={"language": "zh"}).status_code == 400
    body = client.put("/settings/captures", json={"language": "auto"}).json()
    assert (body["stt_model"], body["language"]) == (PARAKEET_MODEL_SIZE, "auto")


# ─── Dubbing ────────────────────────────────────────────────────────────────

HAS_FFMPEG = __import__("shutil").which("ffmpeg") is not None and __import__("shutil").which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture
def dub_client(tmp_path, monkeypatch):
    from backend.tests.dub_helpers import FakeSTT, make_client

    with make_client(tmp_path, monkeypatch) as c:
        monkeypatch.setattr(FakeSTT, "cached_sizes", ("base", PARAKEET_MODEL_SIZE))
        yield c


@needs_ffmpeg
def test_dub_transcribes_with_parakeet_when_chosen(dub_client, tmp_path):
    from backend.tests.dub_helpers import FakeSTT, make_video, wait_job

    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    res = dub_client.post(
        "/dub/projects",
        json={"path": str(src), "source_language": "en", "target_languages": ["es"], "consent": True,
              "options": {"whisper_model": PARAKEET_MODEL_SIZE}},
    )
    job = wait_job(dub_client, res.json()["job"]["id"])
    assert job["status"] == "done", job
    assert FakeSTT.calls[0][1:] == ("en", PARAKEET_MODEL_SIZE, False)
    caps = dub_client.get("/dub/capabilities").json()["speech_recognition"]
    assert caps["downloaded"] == ["base", PARAKEET_MODEL_SIZE]
    assert caps["default"] == "base"  # auto still picks Whisper


@needs_ffmpeg
def test_dub_refuses_parakeet_for_an_uncovered_source_language(dub_client, tmp_path):
    from backend.tests.dub_helpers import FakeSTT, make_video, wait_job

    src = make_video(tmp_path / "clip.mp4", seconds=1.0)
    res = dub_client.post(
        "/dub/projects",
        json={"path": str(src), "source_language": "ja", "target_languages": ["en"], "consent": True,
              "options": {"whisper_model": PARAKEET_MODEL_SIZE}},
    )
    job = wait_job(dub_client, res.json()["job"]["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "stt_language"
    assert FakeSTT.calls == []


# ─── Real model (opt-in) ────────────────────────────────────────────────────


@pytest.mark.skipif(
    os.environ.get("VOICEBOX_SLOW_STT_TESTS") != "1",
    reason="downloads Parakeet (~670 MB); set VOICEBOX_SLOW_STT_TESTS=1",
)
def test_real_parakeet_onnx_transcribes_the_fixture():
    backend = pb.ParakeetONNXBackend()
    fixture = Path(__file__).parent / "fixtures" / "long_form_final_window.ogg"
    transcript = asyncio.run(backend.transcribe_timed(str(fixture), "en", word_timestamps=True))
    assert transcript.text.startswith("I went down to the harbor early this morning")
    assert transcript.duration == pytest.approx(64.125, abs=0.01)
    assert len(transcript.segments) > 5
    assert all(seg.words for seg in transcript.segments)
    assert all(0 <= seg.start <= seg.end <= transcript.duration for seg in transcript.segments)
