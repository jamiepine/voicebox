"""Dub translation: ID-keyed LLM batches, budgets, glossary, retries, paste and shorten."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.backends.openai_compat_backend import OpenAICompatLLMBackend
from backend.services.dub import timing, translate
from backend.tests.dub_helpers import make_client, wait_job


class FakeLLM(OpenAICompatLLMBackend):
    """Answers from a script: each call pops a function(payload) -> reply text."""

    def __init__(self):
        super().__init__(endpoint="http://llm.invalid/v1", model="fake")
        self.prompts: list[dict] = []
        self.script = []

    async def generate(self, prompt, system=None, max_tokens=512, temperature=0.7, model_size=None, examples=None):
        payload = json.loads(prompt)
        self.prompts.append({"system": system, "payload": payload, "max_tokens": max_tokens})
        handler = self.script.pop(0) if self.script else echo_spanish
        return handler(payload)


def echo_spanish(payload):
    return json.dumps({"translations": [{"id": line["id"], "src": line["text"], "text": f"ES {line['text']}"}
                                        for line in payload["lines"]]})


@pytest.fixture
def llm(monkeypatch):
    import backend.backends as backends

    fake = FakeLLM()
    monkeypatch.setattr(backends, "get_llm_backend", lambda: fake)
    return fake


@pytest.fixture
def client(tmp_path, monkeypatch, llm):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


def _project(lines, targets=("es",), glossary=None):
    from backend.database import DubProject, DubSpeaker, session as db_session
    from backend.services.dub import projects

    db = db_session.SessionLocal()
    project = DubProject(name="t", source_kind="audio", source_language="en", target_languages=list(targets),
                         options={}, artifacts={}, warnings=[], glossary=glossary or [])
    db.add(project)
    db.flush()
    db.add(DubSpeaker(project_id=project.id, label="S1", name="Anna"))
    db.flush()
    created = projects.replace_lines(db, project, lines)
    db.commit()
    ids = [line.id for line in created]
    pid = project.id
    db.close()
    return pid, ids


def _rows(n, length=2.0, gap=1.0):
    return [{"start": i * (length + gap), "end": i * (length + gap) + length, "text": f"Line number {i}."} for i in range(n)]


def test_parse_reply_tolerates_wrappers():
    reply = '<think>hmm {"x":1}</think>Sure!\n```json\n{"translations": [{"id": "L1", "text": " Hola "}]}\n```'
    assert translate.parse_reply(reply) == {"L1": "Hola"}
    assert translate.parse_reply('{"L1": "a", "L2": "b"}') == {"L1": "a", "L2": "b"}
    assert translate.parse_reply("no json") == {}
    assert translate.parse_reply('{"translations": [{"id": "L1", "text": "a {b}"}]} trailing') == {"L1": "a {b}"}


def test_script_check():
    assert translate.script_problem("ja", "Hello there", "Hello there")
    assert not translate.script_problem("ja", "こんにちは、元気？", "Hi, how are you?")  # noqa: RUF001
    assert translate.script_problem("es", "Привет, как дела", "Hi, how are you?")
    assert translate.script_problem("es", "this line was left as it was", "This line was left as it was")
    assert not translate.script_problem("es", "Hola, ¿qué tal?", "Hi, how are you?")


def test_slots_and_budgets():
    assert timing.slot_seconds(0.0, 2.0, 3.0) == 2.5
    assert timing.slot_seconds(0.0, 2.0, 2.4) == 2.2
    assert timing.slot_seconds(0.0, 2.0, 2.05) == 1.97
    assert timing.slot_seconds(0.0, 2.0, None) == 2.6
    assert timing.budget_chars(2.0, 15.5) == 31
    assert timing.calibrated_rate("es", []) == 15.5
    assert timing.calibrated_rate("es", [(100, 5.0)] * 5) == 20.0


def test_translate_batches_with_context_budgets_and_glossary(client, llm):
    pid, _ids = _project(_rows(45), glossary=[{"source": "Voicebox", "keep": True},
                                             {"source": "dub", "target": "doblaje", "language": "es"},
                                             {"source": "dub", "target": "Synchro", "language": "de"}])
    job = client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()
    job = wait_job(client, job["id"])
    assert job["status"] == "done", job
    assert job["result"]["translate"] == {"done": 45, "failed": 0, "skipped": 0, "origin": "llm"}
    assert [len(p["payload"]["lines"]) for p in llm.prompts] == [20, 20, 5]
    second = llm.prompts[1]["payload"]
    assert second["target_language"] == "Spanish"
    assert second["source_language"] == "English"
    assert [c["text"] for c in second["context_before"]] == ["Line number 17.", "Line number 18.", "Line number 19."]
    assert len(second["context_after"]) == 3
    assert "context_before" not in llm.prompts[0]["payload"]
    assert second["lines"][0] == {"id": "L21", "speaker": "Anna", "text": "Line number 20.", "max_chars": 39}
    assert second["glossary"] == [{"source": "dub", "target": "doblaje"}]
    assert second["keep"] == ["Voicebox"]
    lines = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert lines[0]["translation"]["text"] == "ES Line number 0."
    assert lines[0]["translation"]["origin"] == "llm"
    assert lines[0]["translation"]["budget_chars"] == 39


def test_mismatched_ids_retry_once_then_fail_per_line(client, llm):
    pid, _ids = _project(_rows(3))

    def drop_two(payload):
        return json.dumps({"translations": [{"id": "L1", "src": "Line number 0", "text": "uno"},
                                            {"id": "L99", "text": "shifted"}]})

    def only_l2(payload):
        assert [line["id"] for line in payload["lines"]] == ["L2"]
        return json.dumps({"translations": [{"id": "L2", "text": "dos"}]})

    def nothing_for_l3(payload):
        assert [line["id"] for line in payload["lines"]] == ["L3"]
        return json.dumps({"translations": []})

    llm.script = [drop_two, only_l2, nothing_for_l3]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["result"]["translate"]["failed"] == 1
    rows = [line["translation"] for line in client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]]
    assert [(r["text"], r["status"]) for r in rows] == [("uno", "ready"), ("dos", "ready"), ("", "failed")]
    assert "didn't include" in rows[2]["error"]

    llm.script = [echo_spanish]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert [line["text"] for line in llm.prompts[-1]["payload"]["lines"]] == ["Line number 2."]


def test_unreachable_llm_fails_job_with_message(client, llm):
    pid, _ = _project(_rows(2))

    def boom(payload):
        raise RuntimeError("Custom LLM endpoint http://llm.invalid/v1/chat/completions returned HTTP 401: bad key")

    llm.script = [boom, boom]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "llm_failed"
    assert "HTTP 401" in job["error"]
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert all(r["translation"]["status"] == "failed" and "401" in r["translation"]["error"] for r in rows)


def test_locked_lines_are_skipped_and_wrong_script_flagged(client, llm):
    pid, ids = _project(_rows(2), targets=("ja",))
    client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[0], "locked": True}]})
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "ja"}).json()["id"])
    assert job["status"] == "done"
    assert [line["id"] for line in llm.prompts[0]["payload"]["lines"]] == ["L2"]
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "ja"}).json()["lines"]
    assert rows[0]["translation"] is None
    assert rows[1]["translation"]["flags"] == ["wrong_language"]


def test_builtin_model_missing_offers_install(client, monkeypatch):
    import backend.backends as backends

    class FakeQwen:
        def _is_model_cached(self, size):
            return False

    monkeypatch.setattr(backends, "get_llm_backend", lambda: FakeQwen())
    pid, _ = _project(_rows(1))
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    assert job["error_code"] == "model_missing"
    assert job["result"]["action"]["model"] == "qwen3-4b"


def test_model_missing_points_at_downloaded_sizes(client, monkeypatch):
    import backend.backends as backends

    class FakeQwen:
        def _is_model_cached(self, size):
            return size in ("0.6B", "1.7B")

    monkeypatch.setattr(backends, "get_llm_backend", lambda: FakeQwen())
    pid, _ = _project(_rows(1))
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["error_code"] == "model_missing"
    action = job["result"]["action"]
    assert action["model"] == "qwen3-4b"
    assert action["use_downloaded"] == ["1.7B", "0.6B"]
    assert "1.7B and 0.6B" in job["error"]


def test_llm_status_lists_sizes_for_the_picker(monkeypatch):
    import backend.backends as backends

    class FakeQwen:
        def _is_model_cached(self, size):
            return size == "1.7B"

    monkeypatch.setattr(backends, "_custom_llm_endpoint", None)
    monkeypatch.setattr(backends, "get_llm_backend_for_engine", lambda engine: FakeQwen())
    status = translate.llm_status()
    assert [(s["size"], s["downloaded"]) for s in status["sizes"]] == [("4B", False), ("1.7B", True), ("0.6B", False)]
    assert all(s["size_mb"] for s in status["sizes"])


def test_translation_model_rejects_unknown_size(client):
    pid, _ = _project(_rows(1))
    assert client.patch(f"/dub/projects/{pid}", json={"options": {"translation_model": "1.7B"}}).status_code == 200
    assert client.patch(f"/dub/projects/{pid}", json={"options": {"translation_model": "70B"}}).status_code == 422


def test_builtin_fallback_carries_notice(client, monkeypatch):
    import backend.backends as backends

    class FakeQwen:
        loaded = unloaded = False

        def _is_model_cached(self, size):
            return size == "1.7B"

        async def load_model(self, size):
            FakeQwen.loaded = size

        def is_loaded(self):
            return bool(FakeQwen.loaded)

        def unload_model(self):
            FakeQwen.unloaded = True

        async def generate(self, prompt, system=None, max_tokens=512, temperature=0.7, model_size=None, examples=None):
            return echo_spanish(json.loads(prompt))

    async def fake_load(backend, size):
        await backend.load_model(size)

    monkeypatch.setattr(backends, "get_llm_backend", lambda: FakeQwen())
    monkeypatch.setattr(backends, "load_llm_model", fake_load)
    pid, _ = _project(_rows(1))
    client.patch(f"/dub/projects/{pid}", json={"options": {"translation_model": "1.7B"}})
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done"
    assert job["result"]["translate"]["origin"] == "builtin"
    assert FakeQwen.loaded == "1.7B"
    assert FakeQwen.unloaded
    project = client.get(f"/dub/projects/{pid}").json()
    assert any(w["code"] == "builtin_llm" for w in project["warnings"])


def test_paste_by_time_number_and_position(client):
    pid, ids = _project(_rows(3))
    srt = "1\n00:00:00,100 --> 00:00:01,900\nCero.\n\n2\n00:00:03,000 --> 00:00:05,000\nUno.\n\n3\n00:01:00,000 --> 00:01:01,000\nSobra.\n"
    preview = client.post(f"/dub/projects/{pid}/paste", json={"language": "es", "text": srt}).json()
    assert preview["shape"] == "timed"
    assert preview["matched"] == 2
    assert preview["unmatched"] == ["Sobra."]
    assert [r["after"] for r in preview["rows"]] == ["Cero.", "Uno.", None]
    assert client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"] is None

    numbered = client.post(f"/dub/projects/{pid}/paste",
                           json={"language": "es", "text": "3. Dos.\n1) Cero.", "preview": False}).json()
    assert numbered["shape"] == "numbered"
    assert numbered["applied"] == 2
    plain = client.post(f"/dub/projects/{pid}/paste", json={"language": "es", "text": "a\nb\nc\nd"}).json()
    assert plain["shape"] == "plain"
    assert plain["unmatched"] == ["d"]

    client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[0], "locked": True}]})
    res = client.post(f"/dub/projects/{pid}/subtitles",
                      json={"text": srt, "role": "target", "language": "es", "preview": False}).json()
    assert res["applied"] == 1
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [(r["translation"]["text"], r["translation"]["origin"]) for r in rows] == [
        ("Cero.", "paste"), ("Uno.", "srt"), ("Dos.", "paste")]


def test_shorten_suggests_and_accept_applies(client, llm):
    pid, ids = _project(_rows(1))
    client.patch(f"/dub/projects/{pid}/lines", json={"language": "es", "edits": [{"id": ids[0], "translation": "Una traducción demasiado larga para el hueco"}]})

    def shorter(payload):
        assert payload["lines"][0]["max_chars"] == int(40 * 0.9)  # 2.6 s slot x 15.5 cps
        return json.dumps({"translations": [{"id": "L1", "text": "Más corta"}]})

    llm.script = [shorter]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/shorten", json={"language": "es", "line_ids": ids}).json()["id"])
    assert job["status"] == "done", job
    row = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"]
    assert row["suggestion"] == "Más corta"
    assert row["text"].startswith("Una")
    res = client.patch(f"/dub/projects/{pid}/lines", json={"language": "es", "edits": [{"id": ids[0], "accept_suggestion": True}]})
    assert res.json()["lines"][0]["translation"]["text"] == "Más corta"


def test_translate_rejects_non_target_language(client):
    pid, _ = _project(_rows(1))
    res = client.post(f"/dub/projects/{pid}/translate", json={"language": "fr"})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "language_required"


def test_capabilities_report_llm(client):
    caps = client.get("/dub/capabilities").json()
    assert caps["llm"]["kind"] in ("custom", "builtin")


def test_shifted_answers_are_caught_by_the_source_echo(client, llm):
    pid, _ids = _project([
        {"start": 0.0, "end": 2.0, "text": "So in other words, was"},
        {"start": 2.1, "end": 3.0, "text": "he difficult to work with?"},
        {"start": 4.0, "end": 6.0, "text": "Well, this is a long answer."},
    ])

    def shifted(payload):
        return json.dumps({"translations": [
            {"id": "L1", "src": "So in", "text": "Entonces, ¿fue difícil trabajar con él?"},
            {"id": "L2", "src": "Well, this", "text": "Bueno, es una respuesta larga."},
            {"id": "L3", "src": "", "text": ""},
        ]})

    def alone(line_id, text):
        def reply(payload):
            assert [line["id"] for line in payload["lines"]] == [line_id]
            return json.dumps({"translations": [{"id": line_id, "text": text}]})
        return reply

    llm.script = [shifted, alone("L2", "¿fue difícil trabajar con él?"), alone("L3", "Bueno, es una respuesta larga.")]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["result"]["translate"] == {"done": 3, "failed": 0, "skipped": 0, "origin": "llm"}
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [r["translation"]["text"] for r in rows][1:] == ["¿fue difícil trabajar con él?", "Bueno, es una respuesta larga."]


def test_echo_and_length_checks():
    assert translate.echo_matches("he at", "he at all difficult")
    assert not translate.echo_matches(None, "anything here")
    assert not translate.echo_matches("he", "he at all difficult")
    assert not translate.echo_matches("Well, this", "he at all difficult")
    assert not translate.echo_matches("I think", "I think so.", ["I think not."])
    assert translate.echo_matches("I think so", "I think so.", ["I think not."])
    assert translate.echo_matches("Yes", "Yes.")
    assert translate.length_suspect("x" * 200, "A short source line here.", 30)
    assert not translate.length_suspect("Una línea corta aquí.", "A short source line here.", 30)


def test_unproven_batch_replies_are_asked_again_alone(client, llm):
    pid, _ = _project([{"start": 0.0, "end": 2.0, "text": "I think so."},
                       {"start": 3.0, "end": 5.0, "text": "I think not."}])

    def ambiguous(payload):
        return json.dumps({"translations": [{"id": "L1", "src": "I think", "text": "Creo que no."},
                                            {"id": "L2", "src": "I think", "text": "Creo que sí."}]})

    def alone(payload):
        (line,) = payload["lines"]
        return json.dumps({"translations": [{"id": line["id"], "text": "Creo que sí." if line["id"] == "L1"
                                             else "Creo que no."}]})

    llm.script = [ambiguous, alone, alone]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["result"]["translate"]["done"] == 2
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [r["translation"]["text"] for r in rows] == ["Creo que sí.", "Creo que no."]


def test_a_line_locked_during_inference_keeps_its_edit(client, llm):
    pid, ids = _project(_rows(2))

    def edit_while_thinking(payload):
        from backend.database import DubLine, session as db_session
        from backend.services.dub import projects

        db = db_session.SessionLocal()
        line = db.get(DubLine, ids[0])
        line.locked = True
        projects.translation_for(db, line, "es").text = "Mía."
        db.commit()
        db.close()
        return echo_spanish(payload)

    llm.script = [edit_while_thinking]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["result"]["translate"] == {"done": 1, "failed": 0, "skipped": 1, "origin": "llm"}
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [r["translation"]["text"] for r in rows] == ["Mía.", "ES Line number 1."]


def test_translation_errors_are_redacted(client, llm):
    pid, _ = _project(_rows(1))

    def leak(payload):
        raise RuntimeError("401 from upstream: Authorization: Bearer sk-live-abcdef1234567890abcdef")

    llm.script = [leak, leak]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    assert "sk-live-abcdef1234567890abcdef" not in json.dumps(job)
    row = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"]
    assert "sk-live" not in row["error"]


def test_shorten_asks_for_less_than_the_current_text_and_rejects_longer(client, llm):
    pid, ids = _project(_rows(1))
    client.patch(f"/dub/projects/{pid}/lines",
                 json={"language": "es", "edits": [{"id": ids[0], "translation": "Doce letras"}]})

    def longer(payload):
        assert payload["lines"][0]["max_chars"] == len("Doce letras") - 1
        return json.dumps({"translations": [{"id": "L1", "text": "Una frase bastante más larga"}]})

    llm.script = [longer]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/shorten", json={"language": "es", "line_ids": ids}).json()["id"])
    row = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"]
    assert job["result"]["shorten"]["failed"] == 1
    assert row["suggestion"] is None
    assert "shorter version" in row["error"]


def test_timed_paste_gives_each_cue_to_its_largest_overlap():
    assert translate.match_cues([(0.0, 1.0), (1.0, 5.0)], [(0.5, 5.0)]) == [1]
    assert translate.match_cues([(0.0, 2.0), (3.0, 5.0)], [(0.1, 1.9), (3.0, 5.0), (60.0, 61.0)]) == [0, 1, None]
    spans = [(i * 3.0, i * 3.0 + 2.0) for i in range(5000)]
    cues = [(i * 3.0 + 0.1, i * 3.0 + 1.9) for i in range(5000)]
    assert translate.match_cues(spans, cues) == list(range(5000))


def test_paste_preview_marks_locked_matches_as_not_applying(client):
    pid, ids = _project(_rows(2))
    client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[0], "locked": True}]})
    srt = "1\n00:00:00,100 --> 00:00:01,900\nCero.\n\n2\n00:00:03,000 --> 00:00:05,000\nUno.\n"
    preview = client.post(f"/dub/projects/{pid}/paste", json={"language": "es", "text": srt}).json()
    assert preview["matched"] == 2
    assert preview["applies"] == 1
    assert [r["applies"] for r in preview["rows"]] == [False, True]


def test_migration_adds_speaker_rates_to_an_existing_dub_database(tmp_path):
    from sqlalchemy import create_engine, inspect, text

    from backend.database.migrations import run_migrations

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.execute(text("CREATE TABLE dub_speakers (id VARCHAR PRIMARY KEY, project_id VARCHAR NOT NULL, "
                          "label VARCHAR NOT NULL, name VARCHAR NOT NULL)"))
        conn.execute(text("INSERT INTO dub_speakers VALUES ('s', 'p', 'S1', 'Anna')"))
        conn.commit()
    run_migrations(engine)
    run_migrations(engine)
    columns = {col["name"] for col in inspect(engine).get_columns("dub_speakers")}
    assert {"rates", "rate_samples"} <= columns
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name, rates, rate_samples FROM dub_speakers")).one() == ("Anna", None, None)


def test_unload_when_idle_waits_for_a_running_call():
    import asyncio

    from backend import backends

    class Slow:
        loaded = True
        finished = False

        async def generate(self, *args, **kwargs):
            await asyncio.sleep(0.3)
            self.finished = True
            return "ok"

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            assert self.finished, "unloaded while generate was running"
            self.loaded = False

    backend = Slow()
    backend.generate = backends._counted(backend.generate)

    async def main():
        call = asyncio.ensure_future(backend.generate("x"))
        await asyncio.sleep(0.05)
        unloaded = await asyncio.to_thread(backends.unload_when_idle, backend, 0.01)
        assert await call == "ok"
        return unloaded

    assert asyncio.run(main()) is True
    assert backend.loaded is False


def test_paste_keeps_a_line_locked_after_planning(client, monkeypatch):
    from backend.database import DubLine, session as db_session

    pid, ids = _project(_rows(2))
    real_plan = translate.plan_paste

    def plan_then_lock(db, project, language, text):
        plan = real_plan(db, project, language, text)
        other = db_session.SessionLocal()
        other.get(DubLine, ids[0]).locked = True
        other.commit()
        other.close()
        return plan

    monkeypatch.setattr(translate, "plan_paste", plan_then_lock)
    res = client.post(f"/dub/projects/{pid}/paste", json={"language": "es", "text": "Uno\nDos", "preview": False}).json()
    assert res["applied"] == 1
    assert res["skipped"] == 1
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [r["translation"]["text"] if r["translation"] else "" for r in rows] == ["", "Dos"]


def test_each_line_keeps_its_own_provider_error(client, llm):
    pid, _ = _project(_rows(2))

    def fail(message):
        def reply(payload):
            raise RuntimeError(message)
        return reply

    def empty(payload):
        return json.dumps({"translations": []})

    llm.script = [empty, fail("first line broke"), empty]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "failed"
    rows = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert rows[0]["translation"]["error"] == "first line broke"
    assert "didn't include" in rows[1]["translation"]["error"]


def test_a_recovered_provider_error_is_not_reported(client, llm):
    pid, _ = _project(_rows(1))

    def flaky(payload):
        raise RuntimeError("temporary 503")

    def empty(payload):
        return json.dumps({"translations": []})

    llm.script = [flaky, empty, empty]
    job = wait_job(client, client.post(f"/dub/projects/{pid}/translate", json={"language": "es"}).json()["id"])
    assert job["status"] == "done", job
    row = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"]
    assert row["status"] == "failed"
    assert "503" not in row["error"]


def test_skipped_paste_creates_no_translation_row(client, monkeypatch):
    from backend.database import DubLine, session as db_session

    pid, ids = _project(_rows(1))
    real_plan = translate.plan_paste

    def plan_then_lock(db, project, language, text):
        plan = real_plan(db, project, language, text)
        other = db_session.SessionLocal()
        other.get(DubLine, ids[0]).locked = True
        other.commit()
        other.close()
        return plan

    monkeypatch.setattr(translate, "plan_paste", plan_then_lock)
    res = client.post(f"/dub/projects/{pid}/paste", json={"language": "es", "text": "Uno", "preview": False}).json()
    assert res["skipped"] == 1
    assert client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"][0]["translation"] is None


def test_legacy_translation_model_value_does_not_break_reads(client):
    from backend.database import DubProject, get_db
    from backend.services.dub import projects

    pid, _ = _project(_rows(1))
    db = next(get_db())
    try:
        project = db.get(DubProject, pid)
        project.options = {**(project.options or {}), "translation_model": ""}
        db.commit()
        assert projects.options_of(project).translation_model == "4B"
    finally:
        db.close()
    assert client.get("/dub/projects").status_code == 200
    assert client.patch(f"/dub/projects/{pid}", json={"options": {"fit_auto": False}}).status_code == 200
