"""Speech with word timestamps, multi-voice dialogue and loudness targets.

No TTS or STT model runs: synthesis is replaced by tones and the recognizer by
canned word times.
"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import backend.app  # noqa: F401
from backend.database import get_db
from backend.models import GenerationRequest
from backend.services import timed_speech
from backend.utils.audio import measure_loudness, normalize_loudness
from backend.utils.transcript import TimedTranscript, TranscriptSegment, TranscriptWord
from backend.utils.word_timing import (
    align_to_recognized,
    estimate_word_times,
    offset_words,
    script_words,
    speech_span,
)

SR = 24000


def _tone(seconds: float, *, lead: float = 0.0, tail: float = 0.0, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    voiced = (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.concatenate([np.zeros(int(lead * SR), np.float32), voiced, np.zeros(int(tail * SR), np.float32)])


def _heard(*items: tuple[str, float, float]) -> list[TranscriptWord]:
    return [TranscriptWord(word=w, start=s, end=e) for w, s, e in items]


def _assert_ordered(words, limit: float) -> None:
    previous = 0.0
    for word in words:
        assert 0.0 <= word.start <= word.end <= limit
        assert word.start >= previous
        previous = word.start


class TestScriptWords:
    def test_keeps_punctuation_and_drops_tags(self):
        assert script_words("Hello, world! [laugh] It's 2024 - [clears throat] up 5%.") == [
            "Hello,",
            "world!",
            "It's",
            "2024",
            "up",
            "5%.",
        ]

    def test_empty_text(self):
        assert script_words("  [sigh]  ") == []


class TestSpeechSpan:
    def test_leaves_out_edge_silence(self):
        start, end = speech_span(_tone(1.0, lead=0.5, tail=0.3), SR)
        assert start == pytest.approx(0.5, abs=0.03)
        assert end == pytest.approx(1.5, abs=0.03)

    def test_silent_take_is_the_whole_take(self):
        assert speech_span(np.zeros(SR, np.float32), SR) == (0.0, 1.0)


class TestEstimate:
    def test_words_fill_the_span_in_order(self):
        words = estimate_word_times("One two three four.", start=0.5, end=2.5)
        assert [w.word for w in words] == ["One", "two", "three", "four."]
        assert words[0].start == 0.5
        assert words[-1].end == 2.5
        _assert_ordered(words, 2.5)

    def test_longer_words_get_more_time(self):
        short, long_word = estimate_word_times("a extraordinarily", start=0.0, end=1.0)
        assert (long_word.end - long_word.start) > 5 * (short.end - short.start)

    def test_pause_after_sentence_end(self):
        first, second = estimate_word_times("Stop. Go", start=0.0, end=1.0)
        assert second.start - first.end > 0.2


class TestAlign:
    def test_matching_words_take_the_recognized_times(self):
        heard = _heard((" hello", 0.1, 0.4), (" world", 0.5, 0.9))
        words = align_to_recognized("Hello, world!", heard, start=0.0, end=1.0)
        assert [(w.word, w.start, w.end) for w in words] == [("Hello,", 0.1, 0.4), ("world!", 0.5, 0.9)]

    def test_differently_heard_run_shares_its_time(self):
        heard = _heard(("Up", 0.0, 0.2), ("five", 0.3, 0.6), ("percent", 0.6, 1.0), ("today", 1.1, 1.5))
        words = align_to_recognized("Up 5% today", heard, start=0.0, end=1.6)
        assert [w.word for w in words] == ["Up", "5%", "today"]
        assert words[1].start == 0.3
        assert words[1].end == 1.0
        assert words[2].start == 1.1

    def test_missed_words_fill_the_gap(self):
        heard = _heard(("the", 0.0, 0.2), ("end", 1.0, 1.3))
        words = align_to_recognized("the very big end", heard, start=0.0, end=1.4)
        assert words[1].start >= 0.2
        assert words[2].end <= 1.0
        _assert_ordered(words, 1.4)

    def test_nothing_heard_falls_back_to_estimate(self):
        assert align_to_recognized("one two", [], start=0.0, end=1.0) == estimate_word_times(
            "one two", start=0.0, end=1.0
        )

    def test_offset(self):
        words = offset_words(estimate_word_times("one two", start=0.0, end=1.0), 2.0)
        assert words[0].start == 2.0
        assert words[-1].end == 3.0


class TestLoudness:
    @pytest.mark.parametrize("target", [-14.0, -16.0, -23.0])
    def test_reaches_target_with_peaks_under_ceiling(self, target):
        rng = np.random.default_rng(0)
        # Speech-like: noise bursts with a high crest factor.
        envelope = np.repeat(rng.uniform(0.0, 1.0, 40) ** 3, SR // 10)
        audio = (0.05 * rng.standard_normal(len(envelope)) * envelope).astype(np.float32)
        leveled, measured = normalize_loudness(audio, SR, target)
        assert measured == pytest.approx(target, abs=0.5)
        assert measure_loudness(leveled, SR) == pytest.approx(measured, abs=1e-6)
        assert np.abs(leveled).max() <= 10 ** (-1 / 20) + 1e-6

    @pytest.mark.parametrize("target", [-14.0, -16.0])
    def test_true_peak_stays_under_ceiling(self, target):
        from scipy.signal import resample_poly

        # A quiet 200 Hz bed with 2 ms clicks of a quarter-sample-rate tone at 45 degrees: every click sample
        # sits 3 dB under the waveform's real peak, the worst case for a limiter that only looks at samples
        # (it let this through at +1.4 dBTP).
        n = np.arange(SR * 3)
        clicks = np.zeros(len(n))
        for k in range(0, len(n) - 48, SR // 10):
            clicks[k : k + 48] = np.sin(2 * np.pi * np.arange(48) / 4 + np.pi / 4)
        audio = (0.02 * np.sin(2 * np.pi * 200 * n / SR) + 0.1 * clicks).astype(np.float32)
        leveled, measured = normalize_loudness(audio, SR, target)
        true_peak = np.abs(resample_poly(leveled.astype(np.float64), 8, 1)).max()
        assert 20 * np.log10(true_peak) <= -1.0 + 0.05
        assert measured == pytest.approx(target, abs=1.0)

    def test_short_or_silent_audio_is_unchanged(self):
        short = _tone(0.2)
        leveled, measured = normalize_loudness(short, SR, -14.0)
        assert measured is None
        np.testing.assert_array_equal(leveled, short)
        _, measured = normalize_loudness(np.zeros(SR, np.float32), SR, -14.0)
        assert measured is None


class _FakeRecognizer:
    model_size = "turbo"

    def __init__(self, words, cached=True):
        self._words = words
        self._cached = cached
        self.calls = []

    def _is_model_cached(self, model_size):
        if isinstance(self._cached, (set, frozenset)):
            return model_size in self._cached
        return self._cached

    def is_model_loaded(self, model_size):
        return False

    async def load_model(self, model_size):
        pass

    async def transcribe_timed(self, path, language, model_size, word_timestamps=False):
        self.calls.append((Path(path).suffix, language, model_size, word_timestamps))
        return TimedTranscript(text="", segments=[TranscriptSegment(id=0, start=0, end=1, text="x", words=self._words)])


@pytest.fixture
def recognizer(monkeypatch):
    def install(words, cached=True):
        fake = _FakeRecognizer(words, cached)
        monkeypatch.setattr(timed_speech.transcribe, "get_whisper_model", lambda: fake)
        monkeypatch.setattr("backend.backends.stt_model_loaded", lambda stt, size: False)

        async def fake_load(backend, model_size):
            pass

        monkeypatch.setattr("backend.backends.load_stt_model", fake_load)
        return fake

    return install


class TestTimeWords:
    async def test_recognizes_when_model_is_downloaded(self, recognizer):
        fake = recognizer(_heard(("hello", 0.2, 0.5), ("there", 0.6, 0.9)))
        words, method, model = await timed_speech.time_words(_tone(1.0), SR, "Hello there.", language="en")
        assert method == "recognized"
        assert model == "turbo"
        assert fake.calls == [(".wav", "en", "turbo", True)]
        assert words[1].start == 0.6

    async def test_auto_estimates_without_model_and_never_downloads(self, recognizer):
        fake = recognizer([], cached=False)
        words, method, model = await timed_speech.time_words(_tone(1.0), SR, "Hello there.", language="en")
        assert (method, model) == ("estimated", None)
        assert fake.calls == []
        assert len(words) == 2

    async def test_default_model_is_the_best_downloaded_one_when_the_resident_size_is_missing(self, recognizer):
        # The default Whisper size (base) is not on disk, turbo is: auto must use turbo on the first request too,
        # not only after some other request loaded it.
        fake = recognizer(_heard(("hello", 0.2, 0.5), ("there", 0.6, 0.9)), cached={"turbo", "small"})
        fake.model_size = "base"
        _, method, model = await timed_speech.time_words(_tone(1.0), SR, "Hello there.", language="en")
        assert (method, model) == ("recognized", "turbo")
        assert fake.calls == [(".wav", "en", "turbo", True)]

    async def test_resident_size_wins_when_it_is_on_disk(self, recognizer):
        fake = recognizer(_heard(("hi", 0.0, 0.1)), cached={"turbo", "small"})
        fake.model_size = "small"
        _, _, model = await timed_speech.time_words(_tone(1.0), SR, "Hi", language="en")
        assert model == "small"

    async def test_recognized_mode_refuses_without_model(self, recognizer):
        recognizer([], cached=False)
        with pytest.raises(timed_speech.AlignmentUnavailableError):
            await timed_speech.time_words(_tone(1.0), SR, "Hi", language="en", mode="recognized")

    async def test_estimated_mode_skips_recognizer(self, recognizer):
        fake = recognizer(_heard(("hi", 0.0, 0.1)))
        _, method, _ = await timed_speech.time_words(_tone(1.0), SR, "Hi", language="en", mode="estimated")
        assert method == "estimated"
        assert fake.calls == []

    async def test_failed_recognition_falls_back_in_auto(self, recognizer):
        fake = recognizer([])

        async def boom(*args, **kwargs):
            raise RuntimeError("decoder crashed")

        fake.transcribe_timed = boom
        _, method, _ = await timed_speech.time_words(_tone(1.0), SR, "Hi", language="en")
        assert method == "estimated"


@pytest.fixture
def client(monkeypatch, recognizer):
    from backend.routes import generations

    recognizer([], cached=False)
    requests: list[GenerationRequest] = []
    rates = {"slow": 16000}

    async def fake_synthesize(data, db, *, apply_volume=True):
        requests.append(data)
        rate = rates.get(data.profile_id, SR)
        t = np.arange(int(0.8 * rate)) / rate
        return (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate

    monkeypatch.setattr(generations, "_synthesize", fake_synthesize)
    app = FastAPI()
    app.include_router(generations.router)
    app.dependency_overrides[get_db] = lambda: None
    test_client = TestClient(app)
    test_client.requests = requests
    return test_client


def _decode(body) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(io.BytesIO(base64.b64decode(body["audio_base64"])))
    return audio, rate


class TestGenerationQueue:
    """The new routes take turns with /generate on the serial queue (no two generations at once)."""

    async def test_waits_behind_queued_generations(self):
        import asyncio

        from backend.services import task_queue

        task_queue.init_queue(force=True)
        order = []

        async def queued():
            await asyncio.sleep(0.05)
            order.append("queued")

        async def direct():
            order.append("direct")
            return 42

        task_queue.enqueue_generation("gen-1", queued())
        assert await task_queue.run_in_queue(direct) == 42
        assert order == ["queued", "direct"]

    async def test_errors_reach_the_caller_and_the_queue_keeps_going(self):
        from backend.services import task_queue

        task_queue.init_queue(force=True)

        async def boom():
            raise ValueError("no voice")

        async def fine():
            return "ok"

        with pytest.raises(ValueError, match="no voice"):
            await task_queue.run_in_queue(boom)
        assert await task_queue.run_in_queue(fine) == "ok"

    async def test_runs_directly_without_a_worker_in_this_loop(self, monkeypatch):
        from backend.services import task_queue

        monkeypatch.setattr(task_queue, "_generation_worker_task", None)

        async def work():
            return "direct"

        assert await task_queue.run_in_queue(work) == "direct"

    @pytest.mark.parametrize(
        ("path", "body"),
        [
            ("/generate/with-timestamps", {"profile_id": "anna", "text": "Hello there."}),
            ("/generate/dialogue", {"lines": [{"profile_id": "anna", "text": "Hello there."}]}),
        ],
    )
    def test_routes_run_on_the_queue(self, client, monkeypatch, path, body):
        from backend.services import task_queue

        calls = []

        async def recording_run_in_queue(work):
            calls.append(path)
            return await work()

        monkeypatch.setattr(task_queue, "run_in_queue", recording_run_in_queue)
        response = client.post(path, json=body)
        assert response.status_code == 200, response.text
        assert calls == [path]


class TestWithTimestampsRoute:
    def test_returns_audio_and_words(self, client):
        response = client.post(
            "/generate/with-timestamps",
            json={"profile_id": "p1", "text": "Charts go up.", "loudness_lufs": -14},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        audio, rate = _decode(body)
        assert rate == SR
        assert body["duration"] == pytest.approx(len(audio) / rate, abs=1e-3)
        assert [w["word"] for w in body["words"]] == ["Charts", "go", "up."]
        assert body["alignment"] == "estimated"
        assert body["loudness_lufs"] == pytest.approx(-14.0, abs=0.5)
        _assert_ordered([type("W", (), w) for w in body["words"]], body["duration"])

    def test_recognized_without_model_is_409(self, client):
        response = client.post(
            "/generate/with-timestamps",
            json={"profile_id": "p1", "text": "Hi", "alignment": "recognized"},
        )
        assert response.status_code == 409
        assert "not downloaded" in response.json()["detail"]

    def test_rejects_unknown_alignment(self, client):
        response = client.post("/generate/with-timestamps", json={"profile_id": "p1", "text": "Hi", "alignment": "x"})
        assert response.status_code == 422


class TestDialogueRoute:
    def test_lines_in_order_with_gaps(self, client):
        response = client.post(
            "/generate/dialogue",
            json={
                "lines": [
                    {"profile_id": "anna", "text": "Did you see the chart?"},
                    {"profile_id": "slow", "text": "It doubled.", "language": "de"},
                ],
                "gap_ms": 500,
                "timestamps": True,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        audio, rate = _decode(body)
        assert rate == SR
        first, second = body["lines"]
        assert (first["start"], first["end"]) == (0.0, 0.8)
        assert second["start"] == pytest.approx(1.3, abs=1e-3)
        assert second["end"] == pytest.approx(2.1, abs=1e-3)
        assert body["duration"] == pytest.approx(len(audio) / rate, abs=1e-3)
        assert second["words"][0]["start"] >= second["start"]
        assert second["words"][-1]["word"] == "doubled."
        assert body["alignment"] == "estimated"
        assert [r.language for r in client.requests] == ["en", "de"]

    def test_no_words_unless_asked(self, client):
        response = client.post("/generate/dialogue", json={"lines": [{"profile_id": "a", "text": "Hi"}]})
        assert response.status_code == 200
        assert "words" not in response.json()["lines"][0]

    def test_total_text_limit(self, client):
        lines = [{"profile_id": "a", "text": "x" * 5000} for _ in range(5)]
        assert client.post("/generate/dialogue", json={"lines": lines}).status_code == 422
