"""Strip credentials from URLs before they reach logs or error messages.

User-configured endpoints (the custom LLM endpoint, proxies, mirrors) can
carry secrets in the userinfo (``https://user:pass@host``) or in the query
string (``?api_key=...``, pre-signed ``X-Amz-Signature``, ``?token=...``).
These helpers keep the scheme, host, port and path readable and replace
everything secret-looking with ``REDACTED``.
"""

import logging
import re
from urllib.parse import unquote_plus, urlsplit, urlunsplit

REDACTED = "REDACTED"

_SECRET_PARAM_NAMES = frozenset({"key", "sig", "auth", "authorization", "code", "pwd", "jwt", "bearer"})
_SECRET_PARAM_PARTS = (
    "token",
    "secret",
    "password",
    "passwd",
    "signature",
    "credential",
    "apikey",
    "api_key",
    "access_key",
    "private_key",
    "session",
)

_SCHEME = r"[a-zA-Z][a-zA-Z0-9+.\-]*://"
_URL_IN_TEXT = re.compile(rf"{_SCHEME}(?:(?!{_SCHEME})[^\s<>`])+")
_PARAM_BEFORE_URL = re.compile(r"[?&;#]([^\s?&;#=]+)=[^\s?&;#=]*\Z")
_URL_TRAILING_PUNCTUATION = "'\".,;:!)]}"
_FALLBACK_USERINFO = re.compile(r"(//)[^/?#\s]*@")
_FALLBACK_QUERY = re.compile(r"([?#])\S*")


def _is_secret_param(name: str) -> bool:
    normalized = unquote_plus(name).strip().lower().replace("-", "_")
    if normalized in _SECRET_PARAM_NAMES or normalized.endswith("_key"):
        return True
    return any(part in normalized for part in _SECRET_PARAM_PARTS)


def _redact_params(params: str) -> str:
    parts = []
    for part in re.split(r"([&;])", params):
        name, _sep, value = part.partition("=")
        if value and _is_secret_param(name):
            part = f"{name}={REDACTED}"
        parts.append(part)
    return "".join(parts)


def _redact_url_fallback(url: str) -> str:
    url = _FALLBACK_USERINFO.sub(r"\1", url)
    return _FALLBACK_QUERY.sub(rf"\1{REDACTED}", url, count=1)


def redact_url(url: str) -> str:
    """Return ``url`` with userinfo removed and secret query values redacted.

    Never raises: input that does not parse falls back to dropping the
    userinfo and replacing the whole query and fragment with ``REDACTED``.
    Non-string input is returned unchanged.
    """
    if not isinstance(url, str) or not url:
        return url
    try:
        schemeless = "://" not in url and not url.startswith(("/", "?", "#"))
        parts = urlsplit(f"//{url}" if schemeless else url)
        netloc = parts.netloc.rpartition("@")[2]
        path = _redact_params(parts.path) if "=" in parts.path else parts.path
        query = _redact_params(parts.query)
        fragment = _redact_params(parts.fragment) if "=" in parts.fragment else parts.fragment
        redacted = urlunsplit((parts.scheme, netloc, path, query, fragment))
        if schemeless and redacted.startswith("//"):
            redacted = redacted[2:]
        return redacted
    except Exception:
        try:
            return _redact_url_fallback(url)
        except Exception:
            return REDACTED


def _redact_url_match(match: re.Match) -> str:
    url = match.group(0)
    trimmed = url.rstrip(_URL_TRAILING_PUNCTUATION)
    param = _PARAM_BEFORE_URL.search(match.string, 0, match.start())
    if param and _is_secret_param(param.group(1)):
        return REDACTED + url[len(trimmed) :]
    return redact_url(trimmed) + url[len(trimmed) :]


def redact_urls_in_text(text: str) -> str:
    """Apply ``redact_url`` to every ``scheme://`` URL inside free text.

    For exception messages (httpx, for one) that embed the request URL.
    Quotes inside a URL stay part of it, so redact the whole text before
    truncating it: a cut inside the userinfo hides the ``@`` that marks it.
    """
    if not isinstance(text, str) or not text:
        return text
    try:
        return _URL_IN_TEXT.sub(_redact_url_match, text)
    except Exception:
        return REDACTED


_SECRET_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_-])sk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"),
    re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})"),
    re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*"),
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}(?![A-Za-z0-9])"),
)
_BEARER = re.compile(
    r"(?<![A-Za-z0-9])([Bb]earer\s+)"
    r"(?:(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,}|[A-Za-z0-9._~+/=-]{20,})"
)
_LOG_REDACTION_MARKER = "_voicebox_redacts_secrets"


def redact_secrets(text: str) -> str:
    """Redact URL credentials and bare API keys, tokens and JWTs in ``text``.

    Covers OpenAI/Anthropic ``sk-`` keys, Google ``AIza`` keys, AWS access key
    ids, GitHub tokens, JWTs, Hugging Face ``hf_`` tokens and ``Bearer``
    credentials (the word ``Bearer`` stays). Non-string input is returned
    unchanged.
    """
    if not isinstance(text, str) or not text:
        return text
    try:
        text = redact_urls_in_text(text)
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(REDACTED, text)
        return _BEARER.sub(rf"\1{REDACTED}", text)
    except Exception:
        return REDACTED


def _redact_log_arg(arg):
    if arg is None or isinstance(arg, (bool, int, float)):
        return arg
    if isinstance(arg, str):
        return redact_secrets(arg)
    try:
        text = str(arg)
    except Exception:
        return arg
    redacted = redact_secrets(text)
    return arg if redacted == text else redacted


class _RedactedLogRecord(logging.LogRecord):
    """A ``LogRecord`` whose rendered message is redacted as a whole."""

    def getMessage(self) -> str:
        return redact_secrets(super().getMessage())


def redact_log_record(record: logging.LogRecord) -> logging.LogRecord:
    """Scrub secrets from a log record's message, args, traceback and stack.

    Args are redacted one by one so formatters that unpack ``record.args``
    (uvicorn's access log) keep working, and the rendered message is redacted
    again so a secret split across format string and args (``"Bearer %s"``)
    is caught too.
    """
    try:
        record.msg = _redact_log_arg(record.msg)
        if isinstance(record.args, dict):
            record.args = {k: _redact_log_arg(v) for k, v in record.args.items()}
        elif isinstance(record.args, tuple):
            record.args = tuple(_redact_log_arg(a) for a in record.args)
        if record.args:
            if type(record) is logging.LogRecord:
                record.__class__ = _RedactedLogRecord
            elif not isinstance(record, _RedactedLogRecord):
                message = record.getMessage()
                redacted = redact_secrets(message)
                if redacted != message:
                    record.msg, record.args = redacted, ()
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)
    except Exception:
        pass
    return record


def install_log_redaction() -> None:
    """Redact secrets from every log record created from now on.

    Wraps the ``LogRecord`` factory rather than adding a handler or logger
    filter, so it covers every logger (child loggers, uvicorn's, libraries')
    and every handler, including ones configured later. Idempotent.
    """
    previous = logging.getLogRecordFactory()
    if getattr(previous, _LOG_REDACTION_MARKER, False):
        return

    def factory(*args, **kwargs):
        return redact_log_record(previous(*args, **kwargs))

    setattr(factory, _LOG_REDACTION_MARKER, True)
    logging.setLogRecordFactory(factory)
