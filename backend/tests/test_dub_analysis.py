"""Dub analysis: subtitles parsing, line shaping, transcription windows, separation."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.services.dub import lines as shaping  # noqa: E402
from backend.services.dub import subtitles  # noqa: E402
from backend.services.dub.transcribe import window_bounds  # noqa: E402
from backend.tests.dub_helpers import FakeSTT, make_client, make_video, wait_job  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")

SRT = """\ufeff1
00:00:01,000 --> 00:00:02,500
<i>Hello</i> there.

2
00:00:03,000 --> 00:00:04,000
Second line,
wrapped.

junk block without timing

3
00:01:05.5 --> 00:01:06,250
{\\an8}Third.
"""

VTT = """WEBVTT
Kind: captions

NOTE a comment

STYLE
::cue { color: red }

intro
00:01.000 --> 00:02.000 align:start
<v Anna>Hi &amp; welcome</v>

00:00:03.000 --> 00:00:04.000
<00:00:03.500><c>Karaoke</c> words
"""


def test_parse_srt():
    cues = subtitles.parse(SRT)
    assert [(c.start, c.end, c.text) for c in cues] == [
        (1.0, 2.5, "Hello there."),
        (3.0, 4.0, "Second line, wrapped."),
        (65.5, 66.25, "Third."),
    ]


def test_parse_vtt():
    cues = subtitles.parse(VTT)
    assert [(c.start, c.text, c.speaker) for c in cues] == [(1.0, "Hi & welcome", "Anna"), (3.0, "Karaoke words", None)]
    assert subtitles.looks_like_subtitles(VTT) and not subtitles.looks_like_subtitles("just text\nmore")


def _seg(start, end, words, **extra):
    text = "".join(w for w, _, _ in words)
    return {"start": start, "end": end, "text": text,
            "words": [{"word": w, "start": s, "end": e} for w, s, e in words], **extra}


def test_shape_splits_long_lines_at_sentences():
    words = []
    t = 0.0
    for sentence in range(4):
        for i in range(8):
            token = f" w{sentence}{i}" + ("." if i == 7 else "")
            words.append((token, t, t + 0.4))
            t += 0.5
    lines = shaping.shape([_seg(0, t, words)], default_speaker="S1")
    assert len(lines) >= 2
    assert all(line.duration <= shaping.MAX_LINE_SECONDS for line in lines)
    assert all(line.text.endswith(".") for line in lines)
    assert lines[0].speaker == "S1"


def test_shape_merges_short_fragments_with_small_gaps():
    segs = [
        _seg(0.0, 0.6, [(" Yes", 0.0, 0.5)]),
        _seg(0.7, 2.5, [(" I", 0.7, 0.9), (" agree", 1.0, 2.4)]),
        _seg(4.0, 4.5, [(" Fine.", 4.0, 4.5)]),
    ]
    lines = shaping.shape(segs)
    assert [line.text for line in lines] == ["Yes I agree", "Fine."]
    assert lines[0].start == 0.0 and lines[0].end == 2.4


def test_shape_splits_at_speaker_change_and_ignores_lone_words():
    segs = [_seg(0.0, 4.0, [(" Where", 0.0, 0.4), (" are", 0.5, 0.8), (" you", 0.9, 1.2),
                            (" going?", 1.3, 1.8), (" Home.", 2.5, 3.0), (" Now", 3.1, 3.4), (" ok", 3.5, 3.9)])]
    turns = [(0.0, 1.0, "A"), (1.0, 1.25, "B"), (1.25, 2.2, "A"), (2.2, 4.0, "B")]
    lines = shaping.shape(segs, turns)
    assert [(line.speaker, line.text) for line in lines] == [("A", "Where are you going?"), ("B", "Home. Now ok")]


def test_shape_flags_hallucinations():
    segs = [
        {"start": 0, "end": 2, "text": "Thanks for watching!"},
        {"start": 3, "end": 5, "text": "Real speech here.", "no_speech_prob": 0.1, "avg_logprob": -0.2},
        {"start": 6, "end": 8, "text": "music", "no_speech_prob": 0.9, "avg_logprob": -1.5},
    ]
    flags = [line.flags for line in shaping.shape(segs)]
    assert flags == [["low_confidence"], [], ["low_confidence"]]


def test_window_bounds_cut_in_silence():
    sr = 100
    audio = np.ones(sr * 1300, dtype=np.float32)
    audio[sr * 605: sr * 606] = 0.0
    bounds = window_bounds(audio, sr)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(audio)
    assert 605 * sr <= bounds[0][1] <= 606 * sr
    assert all(b[1] == n[0] for b, n in zip(bounds, bounds[1:]))
    assert window_bounds(np.ones(sr * 30, dtype=np.float32), sr) == [(0, sr * 30)]


def test_mdx_stft_roundtrip_is_lossless():
    pytest.importorskip("onnxruntime")
    from backend.services.dub import separate

    sep = separate.MDXSeparator.__new__(separate.MDXSeparator)
    import torch

    sep.window = torch.hann_window(separate.N_FFT, periodic=True)
    sep.n_bins = separate.N_FFT // 2 + 1
    # Tones well below the 3072-bin cut (about 17.6 kHz), so nothing is discarded.
    t = np.arange(separate.CHUNK) / separate.MODEL_RATE
    left = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t)
    right = 0.2 * np.sin(2 * np.pi * 1200 * t)
    chunk = np.stack([left, right]).astype(np.float32)
    spec = sep._stft(chunk[np.newaxis])
    assert spec.shape == (1, 4, separate.DIM_F, separate.DIM_T)
    back = sep._istft(spec)[0]
    trim = separate.TRIM
    assert np.allclose(back[:, trim:-trim], chunk[:, trim:-trim], atol=1e-3)


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


@needs_ffmpeg
def test_analyze_without_separator_falls_back_to_voice_over(client, tmp_path):
    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    res = client.post("/dub/projects", json={"path": str(src), "target_languages": ["es"], "consent": True})
    job = wait_job(client, res.json()["job"]["id"])
    assert job["status"] == "done", job
    assert job["steps"] == ["prepare", "separate", "transcribe", "lines"]
    project = client.get(f"/dub/projects/{res.json()['project']['id']}").json()
    assert project["options"]["background"] == "voice_over"
    codes = {w["code"] for w in project["warnings"]}
    assert {"separation_unavailable", "single_speaker"} <= codes
    assert project["detected_language"] == "en"
    lines = client.get(f"/dub/projects/{project['id']}/lines").json()["lines"]
    assert [(line["start"], line["end"], line["source_text"]) for line in lines] == [(0.1, 1.2, "Hello world.")]
    assert lines[0]["speaker_id"] == project["speakers"][0]["id"]
    assert FakeSTT.calls[0][3] is False and FakeSTT.calls[0][2] == "base"
    assert FakeSTT.unloaded


@needs_ffmpeg
def test_missing_whisper_fails_with_install_action(client, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeSTT, "cached_sizes", ())
    src = make_video(tmp_path / "clip.mp4", seconds=1.0)
    res = client.post("/dub/projects", json={"path": str(src), "target_languages": ["es"], "consent": True})
    job = wait_job(client, res.json()["job"]["id"])
    assert job["status"] == "failed" and job["error_code"] == "model_missing"
    assert job["result"]["action"] == {"kind": "install_model", "model": "whisper-turbo"}
    assert job["done_steps"] == ["prepare", "separate"]


@needs_ffmpeg
def test_target_subtitles_skip_transcription_and_translation(client, tmp_path):
    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    body = {"path": str(src), "target_languages": ["es"], "consent": True,
            "subtitles": {"text": SRT, "role": "target", "language": "es"}}
    res = client.post("/dub/projects", json=body)
    job = wait_job(client, res.json()["job"]["id"])
    assert job["steps"] == ["prepare", "separate", "subtitles"] and job["status"] == "done", job
    lines = client.get(f"/dub/projects/{res.json()['project']['id']}/lines", params={"lang": "es"}).json()["lines"]
    assert [line["translation"]["text"] for line in lines] == ["Hello there.", "Second line, wrapped.", "Third."]
    assert all(line["translation"]["origin"] == "srt" and line["source_text"] == "" for line in lines)
    assert FakeSTT.calls == []


def test_subtitle_only_project_and_source_import(client, tmp_path):
    srt = tmp_path / "talk.srt"
    srt.write_text(SRT, encoding="utf-8")
    body = {"path": str(srt), "target_languages": ["de"], "consent": True, "source_language": "en",
            "options": {"voice": "library", "voice_profile_id": "p1"}}
    res = client.post("/dub/projects", json=body)
    assert res.status_code == 200, res.text
    job = wait_job(client, res.json()["job"]["id"])
    assert job["steps"] == ["subtitles"] and job["status"] == "done", job
    pid = res.json()["project"]["id"]
    lines = client.get(f"/dub/projects/{pid}/lines").json()["lines"]
    assert [line["source_text"] for line in lines][0] == "Hello there."

    client.patch(f"/dub/projects/{pid}/lines", json={"language": "de", "edits": [{"id": lines[0]["id"], "translation": "Hallo."}]})
    preview = client.post(f"/dub/projects/{pid}/subtitles", json={"text": VTT, "role": "source", "preview": True,
                                                                  "force": True}).json()
    assert preview == {"role": "source", "lines": 2, "replaces": len(lines), "translations": 1, "preview": True}
    assert [line["id"] for line in client.get(f"/dub/projects/{pid}/lines").json()["lines"]] == [
        line["id"] for line in lines]
    blocked = client.post(f"/dub/projects/{pid}/subtitles", json={"text": VTT, "role": "source"})
    assert blocked.status_code == 409
    ok = client.post(f"/dub/projects/{pid}/subtitles", json={"text": VTT, "role": "source", "force": True})
    assert ok.json() == {"role": "source", "lines": 2, "preview": False}

    low = client.get(f"/dub/projects/{pid}/lines").json()["lines"]
    res = client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": low[0]["id"], "delete": True}]})
    assert res.json()["deleted"] == [low[0]["id"]]
    remaining = client.get(f"/dub/projects/{pid}/lines").json()["lines"]
    assert [(line["position"], line["source_text"]) for line in remaining] == [(0, "Karaoke words")]


def test_capabilities_report_models(client):
    caps = client.get("/dub/capabilities").json()
    assert caps["separation"]["licence"] == "Credit required" and caps["separation"]["installed"] is False
    assert caps["speech_recognition"] == {"ready": True, "downloaded": ["base"], "default": "base"}
    assert caps["speaker_detection"]["available"] is False


def test_shape_splits_long_segment_without_word_times():
    text = " ".join(f"Sentence number {i} has a few words in it." for i in range(6))
    lines = shaping.shape([{"start": 10.0, "end": 40.0, "text": text}])
    assert len(lines) >= 3
    assert lines[0].start == 10.0 and lines[-1].end == 40.0
    assert all(a.end <= b.start for a, b in zip(lines, lines[1:]))
    assert all(line.duration <= shaping.MAX_LINE_SECONDS for line in lines)
    assert all(line.text.endswith(".") for line in lines)
    assert all(row["words"] is None for row in shaping.to_rows(lines))


def test_tighten_bounds_trims_silence_and_joins_unfinished_sentences():
    sr = 1000
    audio = np.zeros(sr * 6, dtype=np.float32)
    audio[int(1.0 * sr):int(2.0 * sr)] = 0.3
    audio[int(2.3 * sr):int(3.0 * sr)] = 0.3
    segs = [{"start": 0.5, "end": 2.1, "text": "So in other"}, {"start": 2.2, "end": 5.5, "text": "words, yes."}]
    lines = shaping.shape(segs, audio=audio, sr=sr)
    assert [line.text for line in lines] == ["So in other words, yes."]
    assert abs(lines[0].start - 0.92) < 0.03 and abs(lines[0].end - 3.08) < 0.03


def test_split_lines_keep_flags_and_zero_length_segments_keep_text():
    text = " ".join(f"Sentence number {i} has a few words in it." for i in range(6))
    lines = shaping.shape([{"start": 0.0, "end": 30.0, "text": text, "no_speech_prob": 0.9, "avg_logprob": -1.5}])
    assert len(lines) >= 3
    assert all(line.flags == ["low_confidence"] for line in lines)
    merged = shaping.shape([
        _seg(0.0, 1.0, [(" Well", 0.0, 0.4), (" I", 0.5, 0.9)]),
        {"start": 1.1, "end": 1.1, "text": "yes"},
    ])
    assert [line.text for line in merged] == ["Well I yes"]


def test_target_cues_stay_on_their_own_line(client, tmp_path):
    from backend.database import DubProject
    from backend.database import session as db_session
    from backend.services.dub import projects, subtitles
    from backend.services.dub.transcribe import lines_from_cues

    db = db_session.SessionLocal()
    project = DubProject(name="x", source_kind="audio", target_languages=["es"], options={}, artifacts={},
                         warnings=[])
    db.add(project)
    db.commit()
    cues = [subtitles.Cue(1, 2.0, 2.0, "Cero"), subtitles.Cue(2, 2.0, 2.5, "Corto")]
    lines_from_cues(db, project, cues, "target", "es")
    db.commit()
    rows = projects.translations_of(db, project.id, "es")
    got = [(line.start, line.end, rows[line.id].text) for line in projects.lines_of(db, project.id)]
    db.close()
    assert got == [(2.0, 2.5, "Corto"), (2.0, 3.0, "Cero")]


def test_damaged_cached_separator_is_not_installed(tmp_path, monkeypatch):
    import huggingface_hub

    from backend.services.dub import models as dub_models

    bad = tmp_path / "model.onnx"
    bad.write_bytes(b"not the model")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(bad))
    assert dub_models.local_path(dub_models.SEPARATOR_STANDARD) is None


def test_subtitle_project_refuses_inline_subtitles_and_oversized_text(client, tmp_path):
    srt = tmp_path / "talk.srt"
    srt.write_text(SRT, encoding="utf-8")
    body = {"path": str(srt), "target_languages": ["es"], "consent": True, "source_language": "en",
            "options": {"voice": "library", "voice_profile_id": "p1"},
            "subtitles": {"text": SRT, "role": "target", "language": "es"}}
    res = client.post("/dub/projects", json=body)
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "bad_subtitles"
    assert client.get("/dub/projects").json()["projects"] == []

    huge = "字" * (2 * 1024**2)  # 2 M characters, 6 MB of UTF-8
    body = {"path": str(srt), "target_languages": ["es"], "consent": True, "source_language": "en",
            "options": {"voice": "library", "voice_profile_id": "p1"}}
    pid = client.post("/dub/projects", json=body).json()["project"]["id"]
    res = client.post(f"/dub/projects/{pid}/subtitles", json={"text": huge, "role": "source"})
    assert res.status_code == 422


def test_unloading_one_backend_waits_only_for_its_own_calls():
    import asyncio
    import time

    from backend import backends

    class Model:
        def __init__(self, seconds):
            self.seconds, self.loaded, self.finished = seconds, True, False

        async def transcribe(self, *args, **kwargs):
            await asyncio.sleep(self.seconds)
            self.finished = True

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            assert self.finished, "unloaded mid-call"
            self.loaded = False

    whisper, other = Model(0.3), Model(5.0)
    whisper.transcribe = backends._counted(whisper.transcribe)
    other.transcribe = backends._counted(other.transcribe)

    async def main():
        busy_whisper = asyncio.ensure_future(whisper.transcribe())
        busy_other = asyncio.ensure_future(other.transcribe())
        await asyncio.sleep(0.05)
        started = time.monotonic()
        unloaded = await asyncio.to_thread(backends.unload_when_idle, whisper, 0.01)
        waited = time.monotonic() - started
        await busy_whisper
        busy_other.cancel()
        return unloaded, waited

    unloaded, waited = asyncio.run(main())
    assert unloaded
    assert waited < 2.0
    assert not whisper.loaded
    assert other.loaded


def test_unloading_lets_an_admitted_call_make_nested_model_calls():
    import asyncio

    from backend import backends

    class Whisper:
        loaded = True

        async def load_model_async(self, size=None):
            await asyncio.sleep(0.05)

        async def transcribe(self):
            await asyncio.sleep(0.1)  # cleanup starts here
            await self.load_model_async()  # a nested, separately counted call
            return "text"

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            self.loaded = False

    stt = Whisper()
    stt.load_model_async = backends._counted(stt.load_model_async)
    stt.transcribe = backends._counted(stt.transcribe)

    async def main():
        call = asyncio.ensure_future(stt.transcribe())
        await asyncio.sleep(0.02)
        cleanup = asyncio.ensure_future(asyncio.to_thread(backends.unload_when_idle, stt, 0.01))
        return await asyncio.wait_for(call, 5), await asyncio.wait_for(cleanup, 5)

    assert asyncio.run(main()) == ("text", True)
    assert not stt.loaded


@needs_ffmpeg
def test_resuming_old_analysis_keeps_imported_subtitles(client, tmp_path, monkeypatch):
    installed = FakeSTT.cached_sizes
    monkeypatch.setattr(FakeSTT, "cached_sizes", ())
    src = make_video(tmp_path / "clip.mp4", seconds=1.0)
    res = client.post("/dub/projects", json={"path": str(src), "target_languages": ["es"], "consent": True})
    pid = res.json()["project"]["id"]
    job = wait_job(client, res.json()["job"]["id"])
    assert job["status"] == "failed"
    imported = client.post(f"/dub/projects/{pid}/subtitles", json={"text": VTT, "role": "source"})
    assert imported.status_code == 200, imported.text
    before = [line["source_text"] for line in client.get(f"/dub/projects/{pid}/lines").json()["lines"]]

    monkeypatch.setattr(FakeSTT, "cached_sizes", installed)
    resumed = wait_job(client, client.post(f"/dub/jobs/{job['id']}/resume").json()["id"])
    assert resumed["status"] == "done", resumed
    after = [line["source_text"] for line in client.get(f"/dub/projects/{pid}/lines").json()["lines"]]
    assert after == before
    assert "Hello world." not in after


@needs_ffmpeg
def test_resuming_a_subtitle_plan_keeps_newer_imported_subtitles(client, tmp_path, monkeypatch):
    from backend.services.dub import transcribe
    from backend.services.dub.jobs import StageError

    real_read = transcribe._read_cues

    def fail_once(path):
        raise StageError("Interrupted.", code="bad_subtitles")

    monkeypatch.setattr(transcribe, "_read_cues", fail_once)
    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    body = {"path": str(src), "target_languages": ["es"], "consent": True,
            "subtitles": {"text": SRT, "role": "source"}}
    res = client.post("/dub/projects", json=body)
    pid = res.json()["project"]["id"]
    job = wait_job(client, res.json()["job"]["id"])
    assert job["status"] == "failed", job
    monkeypatch.setattr(transcribe, "_read_cues", real_read)
    imported = client.post(f"/dub/projects/{pid}/subtitles", json={"text": VTT, "role": "source"})
    assert imported.status_code == 200, imported.text
    before = [line["source_text"] for line in client.get(f"/dub/projects/{pid}/lines").json()["lines"]]

    resumed = wait_job(client, client.post(f"/dub/jobs/{job['id']}/resume").json()["id"])
    assert resumed["status"] == "done", resumed
    after = [line["source_text"] for line in client.get(f"/dub/projects/{pid}/lines").json()["lines"]]
    assert after == before
    assert "Hello there." not in after


def test_cleanup_gives_up_while_others_keep_the_backend_busy():
    import asyncio
    import threading

    from backend import backends

    started, cleaned = threading.Event(), threading.Event()

    class Whisper:
        loaded = True

        async def transcribe(self):
            started.set()
            await asyncio.to_thread(cleaned.wait, 10)

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            self.loaded = False

    stt = Whisper()
    stt.transcribe = backends._counted(stt.transcribe)

    def cleanup():
        assert started.wait(10)
        try:
            return backends.unload_when_idle(stt, 0.01, 0.2)
        finally:
            cleaned.set()

    async def main():
        call = asyncio.ensure_future(stt.transcribe())
        unloaded = await asyncio.to_thread(cleanup)
        await call
        return unloaded

    assert asyncio.run(main()) is False
    assert stt.loaded
