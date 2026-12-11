"""Tests for bare-key redaction in log records (backend.utils.redact)."""

import io
import logging

import pytest

from backend.utils.redact import (
    REDACTED,
    install_log_redaction,
    redact_log_record,
    redact_secrets,
)

# Built by concatenation so no complete fake key sits in the source.
OPENAI_KEY = "sk-" + "abc123DEF456ghi789JKL012mno"
OPENAI_PROJECT_KEY = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
ANTHROPIC_KEY = "sk-ant-api03-" + "Zx9Yw8Vu7Ts6Rq5Po4Nm3Lk2Ji1Hg0Fe"
GOOGLE_KEY = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"
AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
AWS_TEMP_KEY = "ASIA" + "Q3EXAMPLE7ABCDEF"
GITHUB_TOKENS = [prefix + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8" for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")]
GITHUB_PAT = "github_pat_" + "11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz"
JWT = "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0" + ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
HF_TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"
ALL_KEYS = [
    OPENAI_KEY,
    OPENAI_PROJECT_KEY,
    ANTHROPIC_KEY,
    GOOGLE_KEY,
    AWS_KEY,
    AWS_TEMP_KEY,
    *GITHUB_TOKENS,
    GITHUB_PAT,
    JWT,
    HF_TOKEN,
]


@pytest.mark.parametrize("key", ALL_KEYS)
def test_redacts_bare_keys(key):
    text = f"calling api with key={key}, retrying"
    out = redact_secrets(text)
    assert key not in out
    assert out == f"calling api with key={REDACTED}, retrying"


@pytest.mark.parametrize("key", ALL_KEYS)
def test_redacts_quoted_keys(key):
    assert redact_secrets(f"{{'api_key': '{key}'}}") == f"{{'api_key': '{REDACTED}'}}"


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer " + OPENAI_KEY,
        "headers={'Authorization': 'Bearer abc.def-123_456'}",
        "bearer opaqueTokenWithoutDigitsButLong",
    ],
)
def test_redacts_bearer_and_keeps_the_word(text):
    out = redact_secrets(text)
    assert "earer " + REDACTED in out
    assert "abc.def-123_456" not in out
    assert OPENAI_KEY not in out
    assert "opaqueTokenWithoutDigitsButLong" not in out


@pytest.mark.parametrize(
    "text",
    [
        "task-1234 finished",
        "running task-abcdefghijklmnopqrstuvwxyz0123",
        "skip sk-learn, use scikit-learn",
        "loaded model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "model chatterbox-turbo and kokoro-82m ready",
        "generation 3f2b6a1e-9c4d-4e8a-b7f1-2a9c0d4e6f81 complete",
        "wrote /home/user/.cache/huggingface/hub/models--hf_internal/snapshots/abc123",
        "C:\\Users\\me\\AppData\\Roaming\\sh.voicebox.app\\data\\voicebox.db",
        "hf_hub_download failed for repo",
        "sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "Bearer token missing",
        "the bearer of bad news",
        "JWT eyJ only prefix",
        "https://huggingface.co/api/models/hexgrad/Kokoro-82M?revision=main",
    ],
)
def test_leaves_ordinary_text_alone(text):
    assert redact_secrets(text) == text


def test_also_redacts_url_credentials():
    out = redact_secrets("POST https://user:pw@llm.example.com/v1?api_key=abc failed")
    assert out == f"POST https://llm.example.com/v1?api_key={REDACTED} failed"


def test_non_string_passthrough():
    assert redact_secrets(None) is None
    assert redact_secrets("") == ""


def _record(msg, args=(), exc_info=None, name="backend.test"):
    return logging.LogRecord(name, logging.INFO, __file__, 1, msg, args, exc_info)


def test_record_args_are_redacted_individually():
    record = redact_log_record(_record("%s called %s with %d retries", ("client", f"Bearer {OPENAI_KEY}", 3)))
    assert record.args == ("client", f"Bearer {REDACTED}", 3)
    assert record.getMessage() == f"client called Bearer {REDACTED} with 3 retries"


def test_record_dict_args_and_objects_are_redacted():
    class Config:
        def __str__(self):
            return f"Config(key={HF_TOKEN})"

    record = redact_log_record(_record("%(cfg)s %(n)d", ({"cfg": Config(), "n": 1},)))
    assert record.getMessage() == f"Config(key={REDACTED}) 1"


@pytest.mark.parametrize(
    ("msg", "args"),
    [
        ("Authorization: Bearer %s", ("opaqueTokenWithoutDigitsButLong",)),
        ("Authorization: %s %s", ("Bearer", "abc123def456")),
        ("headers: %(auth)s %(token)s", ({"auth": "Bearer", "token": "opaqueTokenWithoutDigitsButLong"},)),
    ],
)
def test_secret_split_across_msg_and_args_is_redacted(msg, args):
    record = redact_log_record(_record(msg, args))
    message = record.getMessage()
    assert "opaqueTokenWithoutDigitsButLong" not in message
    assert "abc123def456" not in message
    assert message.endswith(f"Bearer {REDACTED}")


def test_split_secret_redacted_for_custom_record_classes():
    class CustomRecord(logging.LogRecord):
        pass

    record = CustomRecord("x", logging.INFO, __file__, 1, "Bearer %s", ("opaqueTokenWithoutDigitsButLong",), None)
    redact_log_record(record)
    assert record.getMessage() == f"Bearer {REDACTED}"


def test_redacted_record_still_pickles():
    import pickle

    record = redact_log_record(_record("Bearer %s", ("opaqueTokenWithoutDigitsButLong",)))
    assert pickle.loads(pickle.dumps(record)).getMessage() == f"Bearer {REDACTED}"


def test_non_string_msg_is_redacted():
    record = redact_log_record(_record(ValueError(f"bad key {GOOGLE_KEY}")))
    assert record.getMessage() == f"bad key {REDACTED}"


@pytest.fixture
def redacting_logging():
    original_factory = logging.getLogRecordFactory()
    root = logging.getLogger()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    root.addHandler(handler)
    previous_level = root.level
    root.setLevel(logging.INFO)
    install_log_redaction()
    try:
        yield stream
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)
        logging.setLogRecordFactory(original_factory)


def test_child_logger_record_is_redacted(redacting_logging):
    child = logging.getLogger("backend.services.llm.child")
    child.propagate = True
    child.info("using key %s", OPENAI_PROJECT_KEY)
    child.info("Authorization: Bearer %s", "opaqueTokenWithoutDigitsButLong")
    output = redacting_logging.getvalue()
    assert OPENAI_PROJECT_KEY not in output
    assert "opaqueTokenWithoutDigitsButLong" not in output
    assert f"backend.services.llm.child using key {REDACTED}" in output
    assert f"backend.services.llm.child Authorization: Bearer {REDACTED}" in output


def test_logger_with_its_own_handler_configured_later_is_redacted(redacting_logging):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger("uvicorn.error.test")
    logger.addHandler(handler)
    logger.propagate = False
    try:
        logger.info("token %s", GITHUB_PAT)
    finally:
        logger.removeHandler(handler)
    assert stream.getvalue() == f"token {REDACTED}\n"


def test_exception_traceback_is_redacted(redacting_logging):
    logger = logging.getLogger("backend.tests.traceback")
    try:
        raise RuntimeError(f"401 from provider for key {ANTHROPIC_KEY}")
    except RuntimeError:
        logger.exception("request failed with Authorization: Bearer %s", AWS_KEY)
    output = redacting_logging.getvalue()
    assert ANTHROPIC_KEY not in output
    assert AWS_KEY not in output
    assert "Traceback (most recent call last)" in output
    assert f"RuntimeError: 401 from provider for key {REDACTED}" in output


def test_stack_info_is_redacted():
    record = _record("checkpoint")
    record.stack_info = f'Stack (most recent call last):\n  File "x.py", line 1, in <module>\n    call("{JWT}")'
    redact_log_record(record)
    assert JWT not in record.stack_info
    assert f'call("{REDACTED}")' in record.stack_info


def test_uvicorn_access_formatter_still_unpacks_args(redacting_logging):
    from uvicorn.logging import AccessFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False))
    logger = logging.getLogger("uvicorn.access.test")
    logger.addHandler(handler)
    logger.propagate = False
    try:
        logger.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", f"/v1/models?api_key={OPENAI_KEY}", "1.1", 200)
    finally:
        logger.removeHandler(handler)
    assert stream.getvalue() == f'127.0.0.1:5000 - "GET /v1/models?api_key={REDACTED} HTTP/1.1" 200 OK\n'


def test_install_is_idempotent():
    original_factory = logging.getLogRecordFactory()
    try:
        install_log_redaction()
        once = logging.getLogRecordFactory()
        install_log_redaction()
        assert logging.getLogRecordFactory() is once
    finally:
        logging.setLogRecordFactory(original_factory)
