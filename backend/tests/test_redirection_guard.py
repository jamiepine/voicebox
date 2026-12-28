"""Unit tests for Windows RedirectionGuard detection, HF symlink fallback, and error diagnostics."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import huggingface_hub  # noqa: E402 -- imported after sys.path setup
import huggingface_hub.file_download as hf_file_download  # noqa: E402 -- imported after sys.path setup

import backend.backends.base as backends_base  # noqa: E402 -- imported after sys.path setup
import backend.utils.hf_offline_patch as hf_offline_patch  # noqa: E402 -- imported after sys.path setup


@pytest.fixture(autouse=True)
def restore_redirection_guard_patch():
    """Restore monkey-patched huggingface_hub symlink helpers after each test."""
    saved_fd_fn = hf_file_download.are_symlinks_supported
    saved_top_fn = getattr(huggingface_hub, "are_symlinks_supported", None)
    saved_cache = dict(getattr(hf_file_download, "_are_symlinks_supported_in_dir", {}))
    saved_flag = hf_offline_patch._redirection_guard_patched
    try:
        yield
    finally:
        hf_file_download.are_symlinks_supported = saved_fd_fn
        if saved_top_fn is not None:
            huggingface_hub.are_symlinks_supported = saved_top_fn
        if hasattr(hf_file_download, "_are_symlinks_supported_in_dir"):
            hf_file_download._are_symlinks_supported_in_dir.clear()
            hf_file_download._are_symlinks_supported_in_dir.update(saved_cache)
        hf_offline_patch._redirection_guard_patched = saved_flag


class TestRedirectionGuardDetection:
    def test_non_windows_always_false(self, monkeypatch):
        monkeypatch.setattr(hf_offline_patch.sys, "platform", "linux")
        assert hf_offline_patch.is_windows_redirection_trust_enforced() is False

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only mitigation policy API")
    def test_normal_windows_process_is_not_enforced(self):
        assert hf_offline_patch.is_windows_redirection_trust_enforced() is False


class TestRedirectionGuardSymlinkPatch:
    def test_noop_when_not_enforced(self, monkeypatch):
        hf_offline_patch._redirection_guard_patched = False
        monkeypatch.setattr(hf_offline_patch, "is_windows_redirection_trust_enforced", lambda: False)

        orig = hf_file_download.are_symlinks_supported
        assert hf_offline_patch.patch_huggingface_hub_redirection_guard() is False
        assert hf_file_download.are_symlinks_supported is orig

    def test_disables_symlinks_when_enforced(self, monkeypatch):
        hf_offline_patch._redirection_guard_patched = False
        hf_file_download._are_symlinks_supported_in_dir["C:\\fake"] = True
        monkeypatch.setattr(hf_offline_patch, "is_windows_redirection_trust_enforced", lambda: True)

        assert hf_offline_patch.patch_huggingface_hub_redirection_guard() is True
        assert hf_file_download._are_symlinks_supported_in_dir == {}
        assert hf_file_download.are_symlinks_supported() is False
        assert hf_file_download.are_symlinks_supported("C:\\any\\path") is False
        if hasattr(huggingface_hub, "are_symlinks_supported"):
            assert huggingface_hub.are_symlinks_supported() is False

    def test_idempotent_once_patched(self, monkeypatch):
        hf_offline_patch._redirection_guard_patched = False
        monkeypatch.setattr(hf_offline_patch, "is_windows_redirection_trust_enforced", lambda: True)

        assert hf_offline_patch.patch_huggingface_hub_redirection_guard() is True
        first_fn = hf_file_download.are_symlinks_supported
        assert hf_offline_patch.patch_huggingface_hub_redirection_guard() is True
        assert hf_file_download.are_symlinks_supported is first_fn


class TestHubErrorMessageRedirectionGuard:
    @pytest.mark.parametrize(
        "exc",
        [
            ValueError(
                "Unrecognized model in Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign. "
                "Should have a `model_type` key in its config.json"
            ),
            OSError("Can't load feature extractor for 'openai/whisper-large-v3-turbo'."),
            OSError("HumeAI/tada-codec does not appear to have a file named model.safetensors."),
        ],
    )
    def test_prepends_relaunch_hint_when_enforced(self, monkeypatch, exc):
        monkeypatch.setattr(backends_base, "is_windows_redirection_trust_enforced", lambda: True)

        msg = backends_base.hub_error_message(exc)
        assert "Windows RedirectionGuard" in msg
        assert "relaunch it from the Start Menu" in msg
        assert f"Details: {exc}" in msg

    def test_prepends_hint_on_winerror_448_in_cause_chain(self, monkeypatch):
        monkeypatch.setattr(backends_base, "is_windows_redirection_trust_enforced", lambda: True)

        root = OSError("untrusted mount point")
        root.winerror = 448
        outer = RuntimeError("model load failed")
        outer.__cause__ = root

        msg = backends_base.hub_error_message(outer)
        assert "Windows RedirectionGuard" in msg
        assert "Details: model load failed" in msg

    def test_unrelated_error_unchanged_even_when_enforced(self, monkeypatch):
        monkeypatch.setattr(backends_base, "is_windows_redirection_trust_enforced", lambda: True)

        exc = RuntimeError("CUDA out of memory")
        assert backends_base.hub_error_message(exc) == "CUDA out of memory"

    def test_unchanged_when_not_enforced(self, monkeypatch):
        monkeypatch.setattr(backends_base, "is_windows_redirection_trust_enforced", lambda: False)

        exc = ValueError("Unrecognized model in foo. Should have a `model_type` key in its config.json")
        assert backends_base.hub_error_message(exc) == str(exc)
