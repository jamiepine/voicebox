"""Dub voice, generation through the queue, fit, mix and export."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.services.dub import fit, mix
from backend.tests.dub_helpers import make_client, make_video, wait_job
from backend.tests.test_dub_translate import FakeLLM

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
SR = 24000


def speechy(seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Noise bursts shaped like syllables, with a little silence at each end."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    envelope = (np.sin(2 * np.pi * 4 * t) > 0).astype(np.float32)
    audio = 0.2 * rng.standard_normal(n).astype(np.float32) * envelope
    pad = np.zeros(int(0.2 * sr), dtype=np.float32)
    return np.concatenate([pad, audio, pad])


GENERATED: list[str] = []


@pytest.fixture
def fake_tts(monkeypatch):
    """run_generation stand-in: speech lasting len(text)/15 seconds."""
    from backend import config
    from backend.database import Generation, get_db
    from backend.services import generation as generation_service
    from backend.services.dub import voice

    GENERATED.clear()

    async def fake_run_generation(*, generation_id, profile_id, text, language, engine, model_size, seed,
                                  instruct=None, mode="generate", **_):
        GENERATED.append(text)
        db = next(get_db())
        try:
            folder = config.get_data_dir() / "generations"
            folder.mkdir(exist_ok=True)
            path = folder / f"{generation_id}.wav"
            audio = speechy(max(len(text) / 15.0, 0.3), seed=len(GENERATED))
            sf.write(path, audio, SR)
            gen = db.get(Generation, generation_id)
            gen.audio_path = config.to_storage_path(path)
            gen.duration = len(audio) / SR
            gen.status = "failed" if "FAIL" in text else "completed"
            if "FAIL" in text:
                gen.error = "engine exploded"
            db.commit()
        finally:
            db.close()

    monkeypatch.setattr(generation_service, "run_generation", fake_run_generation)
    monkeypatch.setattr(voice, "engine_ready", lambda engine, size: engine == "chatterbox")
    return GENERATED


@pytest.fixture
def llm(monkeypatch):
    import backend.backends as backends

    fake = FakeLLM()
    monkeypatch.setattr(backends, "get_llm_backend", lambda: fake)
    return fake


@pytest.fixture
def client(tmp_path, monkeypatch, fake_tts, llm):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


def _library_project(tmp_path, rows, translations, background="voice_only", media=True, voice="library"):
    """A project with an extracted 48 kHz track, lines and Spanish translations."""
    from backend import config
    from backend.database import DubProject, DubSpeaker, VoiceProfile, session as db_session
    from backend.services.dub import projects, store

    db = db_session.SessionLocal()
    profile = VoiceProfile(name=f"Narrator {len(rows)}{background}{voice}", voice_type="cloned")
    db.add(profile)
    db.flush()
    duration = max(r["end"] for r in rows) + 2.0
    project = DubProject(
        name="Clip", source_kind="audio", source_language="en", target_languages=["es"],
        options={"voice": voice, "voice_profile_id": profile.id, "background": background},
        artifacts={}, warnings=[], glossary=[], media_info={"duration": duration} if media else None,
    )
    db.add(project)
    db.flush()
    db.add(DubSpeaker(project_id=project.id, label="S1", name="Speaker 1"))
    db.flush()
    folder = store.project_dir(project.id)
    hq = np.zeros((int(duration * 48000), 2), dtype=np.float32)
    for i, r in enumerate(rows):
        a, b = int(r["start"] * 48000), int(r["end"] * 48000)
        clip = speechy((b - a) / 48000 - 0.4, 48000, seed=i)[: b - a]
        hq[a:a + len(clip)] = clip[:, None]
    sf.write(folder / "hq.wav", hq, 48000, subtype="FLOAT")
    store.record_artifact(project, "hq", folder / "hq.wav", "fp-hq")
    lines = projects.replace_lines(db, project, rows)
    for line, text in zip(lines, translations, strict=True):
        row = projects.translation_for(db, line, "es")
        row.text, row.status, row.origin = text, "ready", "manual"
    db.commit()
    ids = [line.id for line in lines]
    pid = project.id
    db.close()
    assert config.get_data_dir() == tmp_path
    return pid, ids


def _dub_generations():
    from backend.database import Generation, session as db_session

    db = db_session.SessionLocal()
    try:
        return db.query(Generation).filter(Generation.source == "dub").count()
    finally:
        db.close()


# -- pure functions ---------------------------------------------------------------


def test_fit_classes_and_phrase_pace():
    assert [fit.classify(r) for r in (0.8, 1.1, 1.3, 1.5)] == ["fits", "fits", "tight", "overflow"]
    assert fit.needed_factor(0.7) == 1.0
    assert fit.needed_factor(2.0) == fit.TIGHT_MAX
    items = [
        fit.FitItem("a", "S1", 0.0, 2.0, 1.5, 2.0),
        fit.FitItem("b", "S1", 2.2, 4.0, 2.2, 2.0),
        fit.FitItem("c", "S1", 6.0, 8.0, 1.0, 2.0),
        fit.FitItem("d", "S2", 8.1, 9.0, 0.5, 1.0),
    ]
    factors = fit.phrase_factors(items)
    assert factors == {"a": 1.1, "b": 1.1, "c": 1.0, "d": 1.0}
    assert fit.phrase_factors(items, phrase_pace=False)["a"] == 1.0


def test_trim_and_stretch_keep_speech():
    audio = np.concatenate([np.zeros(SR), speechy(2.0), np.zeros(SR)])
    trimmed = fit.trim_silence(audio, SR)
    assert 1.8 < len(trimmed) / SR < 2.5
    out = fit.fitted_take(audio, SR, 1.25)
    assert abs(len(out) / 48000 - len(trimmed) / SR / 1.25) < 0.08


def test_long_inner_pauses_are_shortened():
    def tone(seconds):
        return (0.2 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * SR)) / SR)).astype(np.float32)

    def gap(seconds):
        return np.zeros(int(seconds * SR), dtype=np.float32)

    audio = np.concatenate([tone(1.0), gap(0.9), tone(1.0)])
    out = fit.shorten_pauses(audio, SR)
    assert abs((len(audio) - len(out)) / SR - (0.9 - fit.MAX_PAUSE_SECONDS)) < 0.02
    short = np.concatenate([tone(1.0), gap(0.2), tone(1.0)])
    assert len(fit.shorten_pauses(short, SR)) == len(short)
    assert abs(len(fit.tidy(np.concatenate([gap(0.5), audio, gap(0.5)]), SR)) - len(out)) < 0.1 * SR


def test_true_peak_limiter_holds_ceiling():
    rng = np.random.default_rng(1)
    loud = (rng.standard_normal((48000 * 2, 2)) * 0.8).astype(np.float32)
    limiter = mix.TruePeakLimiter(48000)
    out = np.concatenate([limiter.process(loud[:30000]), limiter.process(loud[30000:]), limiter.flush()])
    assert len(out) == len(loud)
    from scipy.signal import resample_poly

    true_peak = np.abs(resample_poly(out, 4, 1, axis=0)).max()
    assert 20 * np.log10(true_peak) <= -0.9


def test_duck_envelope():
    active = np.zeros(48000, dtype=bool)
    active[10000:20000] = True
    env = mix.envelope(active, 48000, 0.05, 0.3)
    assert env[5000] < 0.01
    assert env[19000] > 0.9
    assert 0.1 < env[30000] < 0.9


# -- through the API ----------------------------------------------------------------


def test_generate_fit_mix_and_one_line_regenerates(client, tmp_path, fake_tts):
    rows = [
        {"start": 0.5, "end": 2.5, "text": "Hello there, friend."},
        {"start": 3.0, "end": 4.0, "text": "Short."},
        {"start": 6.0, "end": 9.0, "text": "A longer sentence for the third line."},
    ]
    es = ["Hola, amigo mío.", "Una frase muchísimo más larga de lo que cabe aquí sin duda", "Una frase más larga."]
    pid, ids = _library_project(tmp_path, rows, es)

    plan = client.get(f"/dub/projects/{pid}/plan", params={"lang": "es"}).json()
    assert plan["generate"] == 3
    assert plan["reuse"] == 0
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    assert job["steps"] == ["clone", "generate", "fit", "autofit", "mix"]
    assert _dub_generations() == 3

    lines = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [line["translation"]["take_state"] for line in lines] == ["ready"] * 3
    assert lines[0]["translation"]["fit_status"] == "fits"
    assert lines[1]["translation"]["fit_status"] == "overflow"
    assert "overflow" in lines[1]["issues"]
    assert lines[1]["translation"]["fit_factor"] == fit.TIGHT_MAX

    mixed = client.get(f"/dub/projects/{pid}/media/mix", params={"lang": "es"})
    assert mixed.status_code == 200
    info = sf.info(tmp_path / "dubs" / pid / "mix_es.wav")
    assert info.samplerate == 48000
    assert info.channels == 2

    # History never shows dub takes.
    import asyncio

    from backend.database import session as db_session
    from backend.models import HistoryQuery
    from backend.services import history

    db = db_session.SessionLocal()
    listed = asyncio.run(history.list_generations(HistoryQuery(), db))
    db.close()
    assert listed.total == 0

    edited = client.patch(f"/dub/projects/{pid}/lines", json={"language": "es", "edits": [{"id": ids[2], "translation": "Otra frase."}]}).json()
    assert edited["stale"] == 1
    assert edited["lines"][0]["translation"]["take_state"] == "stale"
    assert client.get(f"/dub/projects/{pid}/plan", params={"lang": "es"}).json()["line_ids"] == [ids[2]]
    before = len(fake_tts)
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done"
    assert len(fake_tts) - before == 1
    assert fake_tts[-1] == "Otra frase."
    assert _dub_generations() == 3  # the superseded take was replaced, not kept


def test_autofit_shortens_and_regenerates_overflow(client, tmp_path, fake_tts, llm):
    rows = [{"start": 0.5, "end": 1.5, "text": "Quick."}, {"start": 3.0, "end": 6.0, "text": "This one fits fine."}]
    pid, _ids = _library_project(tmp_path, rows, ["Esto es demasiado largo para un segundo", "Cabe bien."])

    def shorten(payload):
        return json.dumps({"translations": [{"id": line["id"], "text": "Rápido."} for line in payload["lines"]]})

    llm.script = [shorten]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    assert fake_tts == ["Esto es demasiado largo para un segundo", "Cabe bien.", "Rápido."]
    line = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]
    assert line["translation"]["text"] == "Rápido."
    assert line["translation"]["fit_status"] in ("fits", "tight")


def test_autofit_tries_again_when_the_first_shorten_changes_nothing(client, tmp_path, fake_tts, llm):
    rows = [{"start": 0.5, "end": 1.5, "text": "Quick."}]
    pid, _ids = _library_project(tmp_path, rows, ["Esto es demasiado largo para un segundo"])

    def same(payload):
        return json.dumps({"translations": [{"id": line["id"], "text": line["text"]} for line in payload["lines"]]})

    def shorter(payload):
        return json.dumps({"translations": [{"id": line["id"], "text": "Rápido."} for line in payload["lines"]]})

    llm.script = [same, shorter]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    assert fake_tts == ["Esto es demasiado largo para un segundo", "Rápido."]
    sent = llm.prompts[0]["payload"]["lines"][0]
    assert sent["chars"] == len("Esto es demasiado largo para un segundo")
    assert sent["max_chars"] < sent["chars"]


def test_failed_take_and_locked_lines(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "One."}, {"start": 3.0, "end": 5.0, "text": "Two."}]
    pid, ids = _library_project(tmp_path, rows, ["FAIL uno", "Dos."])
    client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "locked": True}]})
    client.patch(f"/dub/projects/{pid}", json={"options": {"fit_auto": False}})
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "nothing_to_mix"
    lines = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert lines[0]["translation"]["take_state"] == "failed"
    assert "synthesis_failed" in lines[0]["issues"]
    assert lines[1]["translation"]["take_state"] == "none"
    assert fake_tts == ["FAIL uno"]


def test_interrupted_generate_resumes_and_keeps_finished_lines(client, tmp_path, fake_tts):
    from backend.database import DubJob, session as db_session
    from backend.services.dub import jobs

    rows = [{"start": i * 3.0, "end": i * 3.0 + 2.0, "text": f"Line {i}."} for i in range(4)]
    pid, ids = _library_project(tmp_path, rows, [f"Línea {i}." for i in range(4)])
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es", "line_ids": ids[:2]}).json()["id"])
    assert job["status"] == "done"
    # A crash mid-generate: the job row says running, half the lines have takes.
    db = db_session.SessionLocal()
    row = db.get(DubJob, job["id"])
    row.status, row.done_steps, row.params = "running", ["clone"], {"scope": "stale"}
    db.commit()
    jobs.recover_interrupted(db)
    db.close()
    assert client.get(f"/dub/projects/{pid}").json()["status"] == "interrupted"
    before = len(fake_tts)
    assert client.post(f"/dub/jobs/{job['id']}/resume").status_code == 200
    assert wait_job(client, job["id"])["status"] == "done"
    assert fake_tts[before:] == ["Línea 2.", "Línea 3."]


def test_clone_from_source_is_hidden_and_can_be_saved(client, tmp_path, fake_tts):
    rows = [{"start": i * 4.0 + 0.5, "end": i * 4.0 + 3.5, "text": f"Sentence number {i} here."} for i in range(6)]
    pid, _ids = _library_project(tmp_path, rows, [f"Frase {i}." for i in range(6)], voice="clone")
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    project = client.get(f"/dub/projects/{pid}").json()
    speaker = project["speakers"][0]
    assert speaker["clone_profile_id"]
    assert speaker["reference"]["seconds"] >= 6
    import asyncio

    from backend.database import VoiceProfile, session as db_session
    from backend.services import profiles

    db = db_session.SessionLocal()
    names = [p.name for p in asyncio.run(profiles.list_profiles(db))]
    clone = db.get(VoiceProfile, speaker["clone_profile_id"])
    assert clone.dub_project_id == pid
    assert clone.name not in names
    db.close()
    saved = client.post(f"/dub/projects/{pid}/speakers/{speaker['id']}/save-voice", json={"name": "Interviewee"}).json()
    db = db_session.SessionLocal()
    assert "Interviewee" in [p.name for p in asyncio.run(profiles.list_profiles(db))]
    db.close()
    assert saved["speaker"]["voice_mode"] == "library"
    # Saving re-points the speaker at the same profile, so takes stay current.
    plan = client.get(f"/dub/projects/{pid}/plan", params={"lang": "es"}).json()
    assert plan["generate"] == 0


def test_too_little_speech_without_library_voice_asks_for_one(client, tmp_path):
    from backend.database import DubProject, session as db_session

    rows = [{"start": 0.5, "end": 1.9, "text": "Hi there."}]
    pid, _ = _library_project(tmp_path, rows, ["Hola."], voice="clone")
    db = db_session.SessionLocal()
    project = db.get(DubProject, pid)
    project.options = {**project.options, "voice_profile_id": None}
    db.commit()
    db.close()
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "voice_missing"
    assert job["result"]["action"] == {"kind": "pick_voice"}


def test_text_exports_and_overwrite_rules(client, tmp_path):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}, {"start": 3.0, "end": 4.0, "text": "Bye."}]
    pid, _ = _library_project(tmp_path, rows, ["Hola.", "Adiós."])
    out = tmp_path / "subs.srt"
    res = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "srt", "output_path": str(out),
                                                           "speaker_prefix": True}).json()
    assert res["job"] is None
    assert out.read_text().startswith("1\n00:00:00,500 --> 00:00:02,500\nSpeaker 1: Hola.")
    again = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "srt", "output_path": str(out)})
    assert again.status_code == 409
    both = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "vtt", "text": "both",
                                                            "output_path": str(tmp_path / "b.vtt")}).json()
    assert "Hola.\nHello." in Path(both["export"]["path"]).read_text()
    src = client.post(f"/dub/projects/{pid}/export", json={"format": "txt", "text": "source"}).json()
    assert Path(src["export"]["path"]).read_text() == "Hello.\nBye.\n"
    download = client.get(src["export"]["url"])
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]
    srt = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es", "format": "srt"})
    assert "Adiós." in srt.text


def test_wav_export_needs_takes_unless_skipping(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}]
    pid, _ = _library_project(tmp_path, rows, ["Hola."])
    job = wait_job(client, client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav"}).json()["job"]["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "missing_takes"
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    out = tmp_path / "dub.wav"
    job = wait_job(client, client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav", "output_path": str(out)}).json()["job"]["id"])
    assert job["status"] == "done", job
    info = sf.info(out)
    assert info.samplerate == 48000
    assert info.subtype == "PCM_24"
    assert info.channels == 2


@needs_ffmpeg
def test_end_to_end_auto_generate_and_mp4_export(client, tmp_path, fake_tts, llm, monkeypatch):
    from backend.tests import dub_helpers

    speech = tmp_path / "speech.wav"
    sf.write(speech, speechy(6.0, 44100), 44100)
    src = make_video(tmp_path / "talk.mp4", seconds=6.0, audio_file=speech)

    async def transcribe(self, path, language=None, model_size=None, word_timestamps=False):
        from backend.utils.transcript import TimedTranscript, TranscriptSegment

        return TimedTranscript(text="", language="en", segments=[
            TranscriptSegment(id=0, start=0.2, end=3.0, text="This is the first sentence."),
            TranscriptSegment(id=1, start=3.2, end=6.0, text="And here is the second one."),
        ])

    monkeypatch.setattr(dub_helpers.FakeSTT, "transcribe_timed", transcribe)
    from backend.database import VoiceProfile, session as db_session

    db = db_session.SessionLocal()
    lib = VoiceProfile(name="Me", voice_type="cloned")
    db.add(lib)
    db.commit()
    lib_id = lib.id
    db.close()
    body = {"path": str(src), "target_languages": ["es"], "consent": True, "auto_generate": True,
            "options": {"voice_profile_id": lib_id}}
    res = client.post("/dub/projects", json=body).json()
    job = wait_job(client, res["job"]["id"], timeout=180)
    assert job["status"] == "done", job
    assert job["steps"][-6:] == ["clone", "translate@es", "generate@es", "fit@es", "autofit@es", "mix@es"]
    pid = res["project"]["id"]
    detail = client.get(f"/dub/projects/{pid}").json()
    assert detail["languages"]["es"]["takes"]["ready"] >= 1

    out = tmp_path / "talk.es.mp4"
    exp = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "mp4", "output_path": str(out),
                                                           "include_original": True}).json()
    job = wait_job(client, exp["job"]["id"])
    assert job["status"] == "done", job
    from backend.utils import media

    assert media.video_stream_hash(out) == media.video_stream_hash(src)
    streams = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(out)],
                                        capture_output=True, check=True).stdout)["streams"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    assert [a["tags"].get("language") for a in audio] == ["spa", "eng"]
    assert audio[0]["disposition"]["default"] == 1
    assert audio[1]["disposition"]["default"] == 0
    assert client.get(f"/dub/projects/{pid}").json()["status"] == "done"

    # Delete removes takes and the hidden clone, keeps the user's own voice and source.
    assert client.delete(f"/dub/projects/{pid}").status_code == 200
    db = db_session.SessionLocal()
    assert db.get(VoiceProfile, lib_id) is not None
    assert db.query(VoiceProfile).filter(VoiceProfile.dub_project_id == pid).count() == 0
    db.close()
    assert _dub_generations() == 0
    assert src.exists()


def test_duck_envelope_is_the_same_in_blocks():
    rng = np.random.default_rng(3)
    active = np.repeat(rng.random(400) > 0.5, 1200)
    whole = mix.envelope(active, 48000, 0.05, 0.3)
    ducker = mix.Ducker(48000, 0.05, 0.3)
    blocks = np.concatenate([ducker.process(active[a:a + 7000]) for a in range(0, len(active), 7000)])
    assert np.allclose(whole, blocks, atol=1e-6)


def test_stale_take_blocks_export_and_stays_out_of_the_mix(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}, {"start": 3.0, "end": 5.0, "text": "Bye."}]
    pid, ids = _library_project(tmp_path, rows, ["Hola.", "Adiós."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    client.patch(f"/dub/projects/{pid}/lines", json={"language": "es", "edits": [{"id": ids[1], "translation": "Chao."}]})
    out = tmp_path / "stale.wav"
    job = wait_job(client, client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav",
                                                                         "output_path": str(out)}).json()["job"]["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "missing_takes"
    assert not out.exists()
    job = wait_job(client, client.post(f"/dub/projects/{pid}/export", json={
        "language": "es", "format": "wav", "output_path": str(out), "skip_missing": True}).json()["job"]["id"])
    assert job["status"] == "done", job
    audio, sr = sf.read(out)
    assert np.abs(audio[int(3.2 * sr):int(4.5 * sr)]).max() < 1e-4  # the stale "Adiós." isn't in the mix
    assert np.abs(audio[int(0.6 * sr):int(1.0 * sr)]).max() > 1e-3


def test_mix_keeps_a_last_take_that_runs_past_the_source(client, tmp_path, fake_tts):
    rows = [{"start": 1.0, "end": 2.0, "text": "Hi."}]
    pid, _ = _library_project(tmp_path, rows, ["Una frase mucho más larga que el hueco que tiene, "
                                               "y que sigue y sigue hasta mucho después del final del vídeo."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    out = tmp_path / "long.wav"
    job = wait_job(client, client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav",
                                                                         "output_path": str(out)}).json()["job"]["id"])
    assert job["status"] == "done", job
    fitted = sf.info(tmp_path / "dubs" / pid / "takes" / "es" / f"{_line_ids(pid)[0]}.wav")
    assert fitted.duration > 3.0  # the project's media is 4 s, the take starts at 1 s
    assert sf.info(out).duration >= 1.0 + fitted.duration - 0.01


def _line_ids(pid):
    from backend.database import session as db_session
    from backend.services.dub import projects

    db = db_session.SessionLocal()
    try:
        return [line.id for line in projects.lines_of(db, pid)]
    finally:
        db.close()


def test_take_media_only_serves_this_projects_takes(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}]
    pid, ids = _library_project(tmp_path, rows, ["Hola."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert client.get(f"/dub/projects/{pid}/media/take", params={"lang": "es", "line": ids[0]}).status_code == 200
    secret = tmp_path / "secret.wav"
    sf.write(secret, np.zeros(100, dtype=np.float32), 48000)
    for lang, line in [("es", "../../../secret"), ("../../..", "secret"), ("fr", ids[0])]:
        res = client.get(f"/dub/projects/{pid}/media/take", params={"lang": lang, "line": line})
        assert res.status_code == 404, (lang, line)
    assert not (tmp_path / "dubs" / pid / "takes" / "fr").exists()


def test_deleting_a_line_deletes_its_take(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}, {"start": 3.0, "end": 5.0, "text": "Bye."}]
    pid, ids = _library_project(tmp_path, rows, ["Hola.", "Adiós."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert _dub_generations() == 2
    fitted = tmp_path / "dubs" / pid / "takes" / "es" / f"{ids[1]}.wav"
    assert fitted.exists()
    client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "delete": True}]})
    assert _dub_generations() == 1
    assert not fitted.exists()


def test_queued_export_never_replaces_a_file_without_overwrite(client, tmp_path, fake_tts, monkeypatch):
    import threading

    from backend.services.dub import export as dub_export

    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}]
    pid, _ = _library_project(tmp_path, rows, ["Hola."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    out = tmp_path / "race.wav"
    # Hold the first export mid-render until the second one is queued.
    both_queued = threading.Event()
    real_write = dub_export._write_wav24

    def held_write(src, dest):
        assert both_queued.wait(30)
        real_write(src, dest)

    monkeypatch.setattr(dub_export, "_write_wav24", held_write)
    first = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav", "output_path": str(out)})
    second = client.post(f"/dub/projects/{pid}/export", json={"language": "es", "format": "wav", "output_path": str(out)})
    both_queued.set()
    jobs = [wait_job(client, r.json()["job"]["id"]) for r in (first, second)]
    assert [j["status"] for j in jobs] == ["done", "failed"]
    assert jobs[1]["error_code"] == "exists"

    tmp = tmp_path / "new.partial.wav"
    tmp.write_bytes(b"new")
    out.write_bytes(b"old")
    with pytest.raises(dub_export.ExportError):
        dub_export.publish(tmp, out, overwrite=False)
    assert out.read_bytes() == b"old"
    dub_export.publish(tmp, out, overwrite=True)
    assert out.read_bytes() == b"new"
    assert not tmp.exists()


def test_clone_from_target_subtitle_lines_hears_the_reference_text(client, tmp_path, fake_tts, monkeypatch):
    from backend.services.dub import voice

    heard = []

    async def fake_transcribe(path, project):
        heard.append(Path(path).name)
        return "what the speaker said"

    monkeypatch.setattr(voice, "transcribe_reference", fake_transcribe)
    rows = [{"start": i * 4.0 + 0.5, "end": i * 4.0 + 3.5, "text": ""} for i in range(6)]
    pid, _ = _library_project(tmp_path, rows, [f"Frase {i}." for i in range(6)], voice="clone")
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    speaker = client.get(f"/dub/projects/{pid}").json()["speakers"][0]
    assert speaker["clone_profile_id"]
    assert speaker["reference"]["text_from"] == "speech_recognition"
    assert heard == ["reference_S1.wav"]


def test_generation_never_downloads_an_engine(client, tmp_path, fake_tts, monkeypatch):
    from backend.services.dub import voice

    monkeypatch.setattr(voice, "engine_languages", lambda engine: {"es", "en"})
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}]
    pid, _ = _library_project(tmp_path, rows, ["Hola."])
    client.patch(f"/dub/projects/{pid}", json={"options": {"engine": "qwen", "model_size": "1.7B"}})
    job = wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed", job
    assert job["error_code"] == "model_missing", job
    assert job["result"]["action"] == {"kind": "install_model", "model": "qwen-tts-1.7B"}
    assert fake_tts == []


def test_a_rejected_edit_batch_keeps_the_deleted_lines_take(client, tmp_path, fake_tts):
    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}, {"start": 3.0, "end": 5.0, "text": "Bye."}]
    pid, ids = _library_project(tmp_path, rows, ["Hola.", "Adiós."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    fitted = tmp_path / "dubs" / pid / "takes" / "es" / f"{ids[1]}.wav"
    res = client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "delete": True},
                                                                      {"id": "nope", "start": 1.0}]})
    assert res.status_code == 404
    assert _dub_generations() == 2
    assert fitted.exists()
    res = client.patch(f"/dub/projects/{pid}/lines", json={"language": "../..", "edits": [{"id": ids[0],
                                                                                           "translation": "x"}]})
    assert res.status_code == 400


def test_publish_without_hard_links_still_never_replaces(tmp_path, monkeypatch):
    from backend.services.dub import export as dub_export

    def no_links(src, dst):
        raise OSError("hard links not supported")

    monkeypatch.setattr(dub_export.os, "link", no_links)
    tmp, out = tmp_path / "a.partial.wav", tmp_path / "a.wav"
    tmp.write_bytes(b"new")
    out.write_bytes(b"old")
    with pytest.raises(dub_export.ExportError) as caught:
        dub_export.publish(tmp, out, overwrite=False)
    assert caught.value.code == "exists"
    assert out.read_bytes() == b"old"
    assert tmp.exists()
    out.unlink()
    dub_export.publish(tmp, out, overwrite=False)
    assert out.read_bytes() == b"new"
    assert not tmp.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="exercises the renameat2 path")
def test_publish_reports_a_real_rename_failure(tmp_path, monkeypatch):
    import ctypes
    import errno

    from backend.services.dub import export as dub_export

    def no_links(src, dst):
        raise OSError("hard links not supported")

    class Libc:
        def renameat2(self, *args):
            ctypes.set_errno(errno.ENOSPC)
            return -1

    monkeypatch.setattr(dub_export.os, "link", no_links)
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: Libc())
    tmp, out = tmp_path / "b.partial.wav", tmp_path / "b.wav"
    tmp.write_bytes(b"new")
    with pytest.raises(dub_export.ExportError) as caught:
        dub_export.publish(tmp, out, overwrite=False)
    assert caught.value.code == "write_failed"
    assert not out.exists()


def test_a_stuck_fitted_file_does_not_fail_a_committed_delete(client, tmp_path, fake_tts, monkeypatch):
    from pathlib import Path

    rows = [{"start": 0.5, "end": 2.5, "text": "Hello."}, {"start": 3.0, "end": 5.0, "text": "Bye."}]
    pid, ids = _library_project(tmp_path, rows, ["Hola.", "Adiós."])
    wait_job(client, client.post(f"/dub/projects/{pid}/generate", json={"language": "es"}).json()["id"])
    fitted = tmp_path / "dubs" / pid / "takes" / "es" / f"{ids[1]}.wav"
    real_unlink = Path.unlink

    def stuck(self, missing_ok=False):
        if self == fitted:
            raise PermissionError("in use")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)
    res = client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "delete": True}]})
    assert res.status_code == 200, res.text
    assert _dub_generations() == 1
    assert fitted.exists()
