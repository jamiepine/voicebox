"""Timed transcripts across the STT backends, /transcribe, /v1/audio/transcriptions,
capture storage and the MCP tool.

Whisper is replaced by mocks and stubs, so no model is downloaded.
"""

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi import FastAPI
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from starlette.testclient import TestClient

import backend.backends as backends
import backend.services.transcribe as transcribe_svc
from backend.backends.mlx_backend import MLXSTTBackend
from backend.backends.pytorch_backend import WHISPER_SAMPLE_RATE, WHISPER_WINDOW_SAMPLES, PyTorchSTTBackend
from backend.database import Base, Capture, get_db
from backend.database.migrations import run_migrations
from backend.routes import captures as captures_routes, openai_compat, transcription
from backend.services import captures as captures_service
from backend.utils.transcript import TimedTranscript, normalize_segments

SEGMENTS = [
    {
        "start": 0.0,
        "end": 1.2,
        "text": " Hello there.",
        "words": [
            {"word": " Hello", "start": 0.0, "end": 0.5, "probability": 0.98},
            {"word": " there.", "start": 0.5, "end": 1.1, "probability": 0.95},
        ],
    },
    {"start": 1.2, "end": 2.0, "text": " General Kenobi.", "words": []},
]


# ─── PyTorch backend ────────────────────────────────────────────────────────


class _Features(dict):
    def to(self, _device):
        return self


class _Tokenizer:
    eos_token_id = 50257

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(f" w{t}" for t in tokens)

    def convert_ids_to_tokens(self, ids):
        names = {50258: "<|startoftranscript|>", 50261: "<|de|>", 50359: "<|transcribe|>"}
        return [names.get(i, f"t{i}") for i in ids]


def _pytorch_backend(num_samples, segments):
    backend = PyTorchSTTBackend("turbo")
    backend.device = "cpu"
    backend.model = MagicMock()
    backend.model.generation_config.alignment_heads = [[2, 3]]
    backend.model.generate.return_value = {"sequences": torch.zeros((1, 4), dtype=torch.long), "segments": [segments]}
    backend.processor = MagicMock(
        return_value=_Features(
            input_features=torch.zeros((1, 128, 3000)),
            attention_mask=torch.ones((1, 3000), dtype=torch.long),
        )
    )
    backend.processor.tokenizer = _Tokenizer()
    backend.processor.batch_decode.return_value = [" w1 w2 w3 "]
    audio = np.zeros(num_samples, dtype=np.float32)
    return backend, patch("backend.backends.pytorch_backend.load_audio", return_value=(audio, WHISPER_SAMPLE_RATE))


def _hf_segment(start, end, tokens, token_times=None):
    segment = {
        "start": torch.tensor(start),
        "end": torch.tensor(end),
        "tokens": torch.tensor(tokens),
        "result": torch.tensor([50258, 50261, 50359, *tokens]),
    }
    if token_times is not None:
        segment["token_timestamps"] = torch.tensor(token_times)
    return segment


@pytest.mark.parametrize("seconds", [10, 75])
async def test_pytorch_timed_returns_segments_and_detected_language(seconds):
    segments = [_hf_segment(0.0, 2.5, [1, 2, 50364]), _hf_segment(2.5, 4.0, [3])]
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * seconds, segments)

    with load_audio:
        result = await backend.transcribe_timed("clip.wav", model_size="turbo")

    assert result.text == "w1 w2 w3"
    assert result.language == "de"
    assert result.duration == pytest.approx(seconds)
    assert [(s.id, s.start, s.end, s.text) for s in result.segments] == [(0, 0.0, 2.5, "w1 w2"), (1, 2.5, 4.0, "w3")]
    assert all(s.words is None for s in result.segments)
    kwargs = backend.model.generate.call_args.kwargs
    assert kwargs["return_timestamps"] is True
    assert kwargs["return_segments"] is True
    assert "return_token_timestamps" not in kwargs
    if seconds * WHISPER_SAMPLE_RATE > WHISPER_WINDOW_SAMPLES:
        assert kwargs["condition_on_prev_tokens"] is False
    else:
        assert "condition_on_prev_tokens" not in kwargs


async def test_pytorch_timed_word_times_run_from_previous_token_end_to_last_token_end():
    # Tokens: [ts, " Hello", ",", " there", ts]; times are each token's end (where the next token begins).
    segments = [_hf_segment(0.0, 1.5, [50364, 10, 11, 12, 50439], [0.0, 0.2, 0.6, 0.7, 1.3])]
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 5, segments)
    words = ([" Hello,", " there"], [[10, 11], [12]], [[0, 1], [2]])

    with (
        load_audio,
        patch(
            "transformers.models.whisper.tokenization_whisper._combine_tokens_into_words", return_value=words
        ) as combine,
    ):
        result = await backend.transcribe_timed("clip.wav", language="en", model_size="turbo", word_timestamps=True)

    assert combine.call_args.args[1] == [10, 11, 12]
    assert combine.call_args.args[2] == "english"
    assert [(w.word, w.start, w.end) for w in result.segments[0].words] == [(" Hello,", 0.0, 0.6), (" there", 0.6, 0.7)]
    assert backend.model.generate.call_args.kwargs["return_token_timestamps"] is True
    assert result.language == "en"


async def test_pytorch_timed_word_times_match_real_whisper_turbo_token_times():
    # Recorded from whisper-large-v3-turbo on a TTS take whose speech starts at 0.08 s and pauses from 2.31 s to
    # 2.73 s (ffmpeg silencedetect): "<|0.00|> Most charts lie by om ission . <|2.60|>". Each word must end
    # before the next starts speaking, and "." must close before the pause, not after it.
    tokens = [50365, 4534, 17767, 4544, 538, 3406, 3106, 13, 50495]
    times = [0.0, 0.42, 0.76, 1.1, 1.4, 1.74, 2.04, 2.38, 2.74]
    segments = [_hf_segment(0.0, 2.6, tokens, times)]
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 5, segments)
    words = (
        [" Most", " charts", " lie", " by", " omission."],
        [[4534], [17767], [4544], [538], [3406, 3106, 13]],
        [[0], [1], [2], [3], [4, 5, 6]],
    )

    with (
        load_audio,
        patch("transformers.models.whisper.tokenization_whisper._combine_tokens_into_words", return_value=words),
    ):
        result = await backend.transcribe_timed("clip.wav", language="en", model_size="turbo", word_timestamps=True)

    assert [(w.word, w.start, w.end) for w in result.segments[0].words] == [
        (" Most", 0.0, 0.42),
        (" charts", 0.42, 0.76),
        (" lie", 0.76, 1.1),
        (" by", 1.1, 1.4),
        (" omission.", 1.4, 2.38),
    ]


async def test_pytorch_timed_first_word_without_leading_timestamp_starts_at_segment_start():
    segments = [_hf_segment(3.0, 4.0, [10, 11], [3.4, 3.9])]
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 5, segments)
    words = ([" Hi", " there"], [[10], [11]], [[0], [1]])

    with (
        load_audio,
        patch("transformers.models.whisper.tokenization_whisper._combine_tokens_into_words", return_value=words),
    ):
        result = await backend.transcribe_timed("clip.wav", language="en", model_size="turbo", word_timestamps=True)

    assert [(w.word, w.start, w.end) for w in result.segments[0].words] == [(" Hi", 3.0, 3.4), (" there", 3.4, 3.9)]


async def test_pytorch_timed_skips_words_without_alignment_heads():
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 5, [_hf_segment(0.0, 1.0, [1])])
    backend.model.generation_config.alignment_heads = None

    with load_audio:
        result = await backend.transcribe_timed("clip.wav", language="en", word_timestamps=True)

    assert "return_token_timestamps" not in backend.model.generate.call_args.kwargs
    assert result.segments[0].words is None


async def test_pytorch_plain_transcribe_is_unchanged():
    backend, load_audio = _pytorch_backend(WHISPER_SAMPLE_RATE * 5, [])
    backend.model.generate.return_value = torch.zeros((1, 4), dtype=torch.long)

    with load_audio:
        text = await backend.transcribe("clip.wav", language="en")

    assert text == "w1 w2 w3"
    kwargs = backend.model.generate.call_args.kwargs
    assert "return_segments" not in kwargs
    assert "return_timestamps" not in kwargs


# ─── MLX backend ────────────────────────────────────────────────────────────


class _MLXModel:
    """mlx_audio 0.4.1's Whisper: the heads live on ``_alignment_heads`` only."""

    def __init__(self, fail_words=False):
        self._alignment_heads = [[2, 0]]
        self.fail_words = fail_words
        self.calls = []

    def generate(self, audio, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("word_timestamps"):
            if self.fail_words:
                raise AttributeError("'Model' object has no attribute 'alignment_heads'")
            return {"text": " Hello there. General Kenobi.", "segments": SEGMENTS, "language": "en"}
        segments = [{k: v for k, v in seg.items() if k != "words"} for seg in SEGMENTS]
        return {"text": " Hello there. General Kenobi.", "segments": segments, "language": "en"}


def _mlx_backend(model):
    backend = MLXSTTBackend("turbo")
    backend.model = model
    return backend


async def test_mlx_timed_segments_keep_condition_on_previous_text_off():
    model = _MLXModel()
    result = await _mlx_backend(model).transcribe_timed("clip.wav", model_size="turbo")

    assert model.calls[0]["condition_on_previous_text"] is False
    assert "word_timestamps" not in model.calls[0]
    assert result.text == "Hello there. General Kenobi."
    assert result.language == "en"
    assert [(s.start, s.end, s.text) for s in result.segments] == [
        (0.0, 1.2, "Hello there."),
        (1.2, 2.0, "General Kenobi."),
    ]
    assert all(s.words is None for s in result.segments)


async def test_mlx_timed_words_alias_alignment_heads():
    model = _MLXModel()
    result = await _mlx_backend(model).transcribe_timed("clip.wav", model_size="turbo", word_timestamps=True)

    assert model.alignment_heads == [[2, 0]]
    assert model.calls[0]["word_timestamps"] is True
    assert model.calls[0]["condition_on_previous_text"] is False
    assert [(w.word, w.start, w.end) for w in result.segments[0].words] == [(" Hello", 0.0, 0.5), (" there.", 0.5, 1.1)]


async def test_mlx_timed_words_fall_back_to_segments_when_alignment_fails():
    model = _MLXModel(fail_words=True)
    result = await _mlx_backend(model).transcribe_timed("clip.wav", model_size="turbo", word_timestamps=True)

    assert [call.get("word_timestamps") for call in model.calls] == [True, None]
    assert len(result.segments) == 2
    assert all(s.words is None for s in result.segments)


# ─── /transcribe and /v1/audio/transcriptions ──────────────────────────────


class _FakeWhisper:
    def __init__(self):
        self.model_size = "turbo"
        self.calls = []

    def is_loaded(self):
        return True

    def _is_model_cached(self, _size):
        return True

    async def transcribe(self, path, language, model_size):
        self.calls.append(("text", language, model_size, None))
        return "Hello there. General Kenobi."

    async def transcribe_timed(self, path, language=None, model_size=None, word_timestamps=False):
        self.calls.append(("timed", language, model_size, word_timestamps))
        segments = SEGMENTS if word_timestamps else [{k: v for k, v in s.items() if k != "words"} for s in SEGMENTS]
        return TimedTranscript(
            text="Hello there. General Kenobi.",
            segments=normalize_segments(segments, 2.0),
            language=language or "en",
            duration=2.0,
        )


@pytest.fixture
def whisper(monkeypatch):
    fake = _FakeWhisper()

    async def fake_load(_backend, _size):
        return None

    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: fake)
    monkeypatch.setattr(backends, "load_stt_model", fake_load)
    return fake


@pytest.fixture
def client(whisper):
    app = FastAPI()
    app.include_router(transcription.router)
    app.include_router(openai_compat.router)
    openai_compat.install_error_handlers(app)
    return TestClient(app)


def _wav(seconds=2.0):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def _post(client, **fields):
    return client.post("/transcribe", data=fields, files={"file": ("clip.wav", _wav())})


def test_transcribe_default_is_text_only(client, whisper):
    response = _post(client)
    assert response.status_code == 200
    assert response.json() == {"text": "Hello there. General Kenobi.", "duration": 2.0}
    assert whisper.calls[0][0] == "text"


def test_transcribe_segments(client, whisper):
    body = _post(client, timestamps="segments").json()
    assert body["language"] == "en"
    assert body["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.2, "text": "Hello there."},
        {"id": 1, "start": 1.2, "end": 2.0, "text": "General Kenobi."},
    ]
    assert whisper.calls[0] == ("timed", None, "turbo", False)


def test_transcribe_words(client, whisper):
    body = _post(client, timestamps="words", language="en").json()
    assert body["segments"][0]["words"] == [
        {"word": " Hello", "start": 0.0, "end": 0.5, "probability": 0.98},
        {"word": " there.", "start": 0.5, "end": 1.1, "probability": 0.95},
    ]
    assert body["segments"][1]["words"] == []
    assert whisper.calls[0] == ("timed", "en", "turbo", True)


@pytest.mark.parametrize(
    ("fmt", "media", "expected"),
    [
        (
            "srt",
            "application/x-subrip",
            "1\n00:00:00,000 --> 00:00:01,200\nHello there.\n\n2\n00:00:01,200 --> 00:00:02,000\nGeneral Kenobi.\n",
        ),
        (
            "vtt",
            "text/vtt",
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nHello there.\n\n00:00:01.200 --> 00:00:02.000\nGeneral Kenobi.\n",
        ),
    ],
)
def test_transcribe_subtitle_formats_use_segment_times(client, whisper, fmt, media, expected):
    response = _post(client, format=fmt)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(media)
    assert response.text == expected
    assert whisper.calls[0][0] == "timed"


def test_transcribe_txt(client, whisper):
    response = _post(client, format="txt")
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Hello there. General Kenobi.\n"
    assert whisper.calls[0][0] == "text"


@pytest.mark.parametrize(("field", "value"), [("timestamps", "chars"), ("format", "ass")])
def test_transcribe_rejects_unknown_options(client, field, value):
    response = _post(client, **{field: value})
    assert response.status_code == 400
    assert value in response.json()["detail"]


def _v1(client, *granularities, **fields):
    data = {"model": "whisper-1", **fields}
    if granularities:
        data["timestamp_granularities[]"] = list(granularities)
    return client.post("/v1/audio/transcriptions", data=data, files={"file": ("clip.wav", _wav())})


def test_v1_verbose_json_has_real_segments(client, whisper):
    body = _v1(client, response_format="verbose_json").json()
    assert body["task"] == "transcribe"
    assert body["language"] == "english"
    assert body["duration"] == pytest.approx(2.0)
    assert body["text"] == "Hello there. General Kenobi."
    assert "words" not in body
    assert [(s["id"], s["start"], s["end"], s["text"]) for s in body["segments"]] == [
        (0, 0.0, 1.2, "Hello there."),
        (1, 1.2, 2.0, "General Kenobi."),
    ]
    assert set(body["segments"][0]) == {
        "id",
        "seek",
        "start",
        "end",
        "text",
        "tokens",
        "temperature",
        "avg_logprob",
        "compression_ratio",
        "no_speech_prob",
    }
    assert whisper.calls[0] == ("timed", None, "turbo", False)


def test_v1_word_granularity_only_returns_words(client, whisper):
    body = _v1(client, "word", response_format="verbose_json").json()
    assert body["words"] == [{"word": "Hello", "start": 0.0, "end": 0.5}, {"word": "there.", "start": 0.5, "end": 1.1}]
    assert "segments" not in body
    assert whisper.calls[0][3] is True


def test_v1_word_and_segment_granularities(client):
    body = _v1(
        client,
        "word",
        "segment",
        response_format="verbose_json",
    ).json()
    assert len(body["words"]) == 2
    assert len(body["segments"]) == 2


def test_v1_granularities_are_ignored_outside_verbose_json(client, whisper):
    body = _v1(client, "word", response_format="json").json()
    assert body == {"text": "Hello there. General Kenobi."}
    assert whisper.calls[0][0] == "text"


def test_v1_rejects_unknown_granularity(client):
    response = _v1(client, "char", response_format="verbose_json")
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "timestamp_granularities"


def test_v1_srt_and_vtt_have_one_cue_per_segment(client):
    srt = _v1(client, response_format="srt")
    assert srt.headers["content-type"].startswith("application/x-subrip")
    assert srt.text.count(" --> ") == 2
    assert "2\n00:00:01,200 --> 00:00:02,000\nGeneral Kenobi." in srt.text
    vtt = _v1(client, response_format="vtt")
    assert vtt.headers["content-type"].startswith("text/vtt")
    assert vtt.text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nHello there.")


# ─── captures ───────────────────────────────────────────────────────────────


@pytest.fixture
def capture_db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield sessions
    engine.dispose()


def test_migration_adds_transcript_segments_to_old_captures_table(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE captures (id VARCHAR PRIMARY KEY, audio_path VARCHAR NOT NULL, source VARCHAR, "
            "language VARCHAR, duration_ms INTEGER, transcript_raw TEXT NOT NULL, transcript_refined TEXT, "
            "stt_model VARCHAR, llm_model VARCHAR, refinement_flags TEXT, created_at DATETIME)"
        )
    run_migrations(engine)
    run_migrations(engine)
    columns = {c["name"] for c in inspect(engine).get_columns("captures")}
    assert "transcript_segments" in columns
    engine.dispose()


async def test_create_and_retranscribe_capture_store_segments(capture_db, whisper, monkeypatch, tmp_path):
    async def fake_load(_backend, _size):
        return None

    monkeypatch.setattr(captures_service, "load_stt_model", fake_load)
    monkeypatch.setattr(captures_service, "get_whisper_model", lambda: whisper)
    monkeypatch.setattr(captures_service.config, "get_captures_dir", lambda: tmp_path)
    monkeypatch.setattr(captures_service.config, "to_storage_path", lambda p: str(p))
    monkeypatch.setattr(captures_service.config, "resolve_storage_path", lambda p: Path(p))

    with capture_db() as db:
        created = await captures_service.create_capture(
            audio_bytes=_wav(), filename="clip.wav", source="file", language=None, stt_model="turbo", db=db
        )
        assert created.transcript_raw == "Hello there. General Kenobi."
        assert created.has_timestamps is True
        row = db.query(Capture).filter(Capture.id == created.id).one()
        stored = json.loads(row.transcript_segments)
        assert [(s["start"], s["end"], s["text"]) for s in stored] == [
            (0.0, 1.2, "Hello there."),
            (1.2, 2.0, "General Kenobi."),
        ]
        assert "words" not in stored[0]

        row.transcript_segments = None
        db.commit()
        refreshed = await captures_service.retranscribe_capture(created.id, "turbo", "en", db)
        assert refreshed.has_timestamps is True
        assert [c[0] for c in whisper.calls] == ["timed", "timed"]


@pytest.fixture
def capture_client(capture_db):
    app = FastAPI()
    app.include_router(captures_routes.router)

    def override():
        with capture_db() as db:
            yield db

    app.dependency_overrides[get_db] = override
    with capture_db() as db:
        db.add(
            Capture(
                id="timed-capture",
                audio_path="x.wav",
                source="file",
                duration_ms=2000,
                transcript_raw="Hello there. General Kenobi.",
                transcript_segments=json.dumps(
                    [
                        {"id": 0, "start": 0.0, "end": 1.2, "text": "Hello there."},
                        {"id": 1, "start": 1.2, "end": 2.0, "text": "General Kenobi."},
                    ]
                ),
            )
        )
        db.add(
            Capture(id="old-capture", audio_path="y.wav", source="file", duration_ms=4500, transcript_raw="Old one.")
        )
        db.commit()
    return TestClient(app)


def test_capture_transcript_formats(capture_client):
    body = capture_client.get("/captures/timed-capture/transcript").json()
    assert [s["text"] for s in body["segments"]] == ["Hello there.", "General Kenobi."]
    srt = capture_client.get("/captures/timed-capture/transcript", params={"format": "srt"})
    assert srt.headers["content-type"].startswith("application/x-subrip")
    assert 'filename="capture_timed-ca.srt"' in srt.headers["content-disposition"]
    assert srt.text.count(" --> ") == 2
    vtt = capture_client.get("/captures/timed-capture/transcript", params={"format": "vtt"})
    assert vtt.text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nHello there.")
    txt = capture_client.get("/captures/timed-capture/transcript", params={"format": "txt"})
    assert txt.text == "Hello there. General Kenobi.\n"
    assert capture_client.get("/captures/timed-capture").json()["has_timestamps"] is True


def test_capture_without_segments_exports_one_cue_for_the_clip(capture_client):
    srt = capture_client.get("/captures/old-capture/transcript", params={"format": "srt"})
    assert srt.text == "1\n00:00:00,000 --> 00:00:04,500\nOld one.\n"
    assert capture_client.get("/captures/old-capture").json()["has_timestamps"] is False


def test_capture_transcript_errors(capture_client):
    assert capture_client.get("/captures/missing/transcript").status_code == 404
    assert capture_client.get("/captures/timed-capture/transcript", params={"format": "ass"}).status_code == 400


# ─── MCP voicebox_transcribe ────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["text", "json", "srt", "vtt"])
async def test_mcp_transcribe_formats(whisper, fmt, tmp_path):
    from backend.mcp_server.tools import _transcribe_file

    clip = tmp_path / "clip.wav"
    clip.write_bytes(_wav())
    result = await _transcribe_file(clip, None, None, fmt)

    assert result["model"] == "turbo"
    assert result["duration"] == pytest.approx(2.0)
    if fmt == "text":
        assert result["text"] == "Hello there. General Kenobi."
        assert "segments" not in result
        assert "subtitles" not in result
    elif fmt == "json":
        assert result["language"] == "en"
        assert [s["text"] for s in result["segments"]] == ["Hello there.", "General Kenobi."]
    else:
        assert result["subtitles"].count(" --> ") == 2
        assert result["subtitles"].startswith("WEBVTT" if fmt == "vtt" else "1\n")


async def test_v1_openai_sdk_reads_words_and_segments(client):
    openai = pytest.importorskip("openai", reason="the openai SDK is a test-only dependency")
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1",
        api_key="not-used",
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app)),
    )
    result = await sdk.audio.transcriptions.create(
        model="whisper-1",
        file=("clip.wav", _wav()),
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
    )
    assert [w.word for w in result.words] == ["Hello", "there."]
    assert result.words[1].end == pytest.approx(1.1)
    assert [s.text for s in result.segments] == ["Hello there.", "General Kenobi."]
    srt = await sdk.audio.transcriptions.create(model="whisper-1", file=("clip.wav", _wav()), response_format="srt")
    assert srt.count(" --> ") == 2
