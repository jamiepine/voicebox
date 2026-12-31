"""A failed hub lookup names its real cause (#1379).

transformers turns every failed lookup into "We couldn't connect to
'https://huggingface.co' ... couldn't find them in the cached files", whether
the load ran offline or the network failed; the reason is only in the chain.
"""

import ssl

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from backend.backends.base import hub_error_message, model_load_progress
from backend.utils.tasks import get_task_manager

TRANSFORMERS_MESSAGE = (
    "We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files."
)


def _hub_failure(root: BaseException) -> OSError:
    try:
        try:
            try:
                raise root
            except type(root) as exc:
                raise LocalEntryNotFoundError(
                    "An error happened while trying to locate the file on the Hub and we cannot find the "
                    "requested files in the local cache."
                ) from exc
        except LocalEntryNotFoundError as exc:
            raise OSError(TRANSFORMERS_MESSAGE) from exc
    except OSError as exc:
        return exc


def test_network_failure_appends_the_innermost_cause():
    exc = _hub_failure(ConnectionError("HTTPSConnectionPool(host='huggingface.co', port=443): SSLError"))
    message = hub_error_message(exc)
    assert message.startswith(TRANSFORMERS_MESSAGE)
    assert message.endswith("Cause: ConnectionError: HTTPSConnectionPool(host='huggingface.co', port=443): SSLError")


@pytest.mark.parametrize(
    "exc",
    [
        ssl.SSLCertVerificationError("self-signed certificate in certificate chain"),
        _hub_failure(ConnectionError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")),
    ],
)
def test_certificate_failure_reaches_download_status(exc):
    with (
        pytest.raises(OSError, match="certificate verification failed") as raised,
        model_load_progress("hub-certificate-test", is_cached=False),
    ):
        raise exc

    task = next(t for t in get_task_manager().get_active_downloads() if t.model_name == "hub-certificate-test")
    assert task.status == "error"
    assert task.error == str(raised.value)
    assert "proxy or VPN" in task.error
    assert "CA certificate" in task.error
    assert raised.value.__cause__ is exc


def test_credentials_are_redacted_before_the_cause_is_shortened():
    # The 400-character cap lands inside the password: cut first, the URL no
    # longer has its "@" and redaction would not recognise the credentials.
    prefix = "Unable to connect to proxy".ljust(400 - len("https://user:hunt") - 1, ".") + " "
    exc = _hub_failure(ConnectionError(prefix + "https://user:hunter2@proxy.example.com:8080/"))
    message = hub_error_message(exc)
    assert "user:hunt" not in message
    assert "Cause: ConnectionError:" in message


def test_offline_miss_says_outgoing_traffic_was_disabled():
    try:
        try:
            raise LocalEntryNotFoundError(
                "Cannot find the requested files in the disk cache and outgoing traffic has been disabled."
            )
        except LocalEntryNotFoundError as inner:
            raise OSError(TRANSFORMERS_MESSAGE) from inner
    except OSError as exc:
        message = hub_error_message(exc)
    assert "Cause: LocalEntryNotFoundError: Cannot find the requested files" in message


def test_other_errors_are_unchanged():
    try:
        try:
            raise RuntimeError("Kernel size can't be greater than actual input size")
        except RuntimeError as inner:
            raise ValueError("Text is too short for LuxTTS.") from inner
    except ValueError as exc:
        assert hub_error_message(exc) == "Text is too short for LuxTTS."
    assert hub_error_message(OSError("disk full")) == "disk full"


def test_model_load_progress_reports_and_raises_the_cause():
    exc = _hub_failure(TimeoutError("read timed out"))
    with pytest.raises(OSError) as raised:
        with model_load_progress("hub-error-test-model", is_cached=False):
            raise exc

    assert raised.value.__cause__ is exc
    assert str(raised.value).endswith("Cause: TimeoutError: read timed out")
    task = next(t for t in get_task_manager().get_active_downloads() if t.model_name == "hub-error-test-model")
    assert task.status == "error"
    assert task.error.endswith("Cause: TimeoutError: read timed out")
