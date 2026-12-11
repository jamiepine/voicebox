"""
Tests for the frozen-build CA bundle choice.

Frozen builds point OpenSSL at certifi's bundle only when OpenSSL's default
CA file is missing or empty, and never override a user-set SSL_CERT_FILE or
SSL_CERT_DIR.

Usage:
    python -m pytest backend/tests/test_frozen_ca_bundle.py -v
"""

import os
import shutil
import ssl
from pathlib import Path

import pytest

from backend.utils.ca_bundle import configure_frozen_ca_bundle

CERTIFI_BUNDLE = "/bundle/certifi/cacert.pem"
LEAF_CERT = Path(__file__).parent / "fixtures" / "leaf_ca_false.pem"


def _verify_paths(openssl_cafile):
    return ssl.DefaultVerifyPaths(
        cafile=None,
        capath=None,
        openssl_cafile_env="SSL_CERT_FILE",
        openssl_cafile=openssl_cafile,
        openssl_capath_env="SSL_CERT_DIR",
        openssl_capath="/nonexistent/certs",
    )


def _certifi_where():
    return CERTIFI_BUNDLE


def _configure(environ, openssl_cafile):
    return configure_frozen_ca_bundle(
        environ=environ,
        verify_paths=_verify_paths(openssl_cafile),
        certifi_where=_certifi_where,
    )


def test_missing_default_file_uses_certifi(tmp_path):
    environ = {}
    result = _configure(environ, str(tmp_path / "missing" / "cert.pem"))
    assert result == CERTIFI_BUNDLE
    assert environ == {"SSL_CERT_FILE": CERTIFI_BUNDLE}


def test_empty_default_file_uses_certifi(tmp_path):
    empty = tmp_path / "cert.pem"
    empty.write_bytes(b"")
    environ = {}
    assert _configure(environ, str(empty)) == CERTIFI_BUNDLE
    assert environ["SSL_CERT_FILE"] == CERTIFI_BUNDLE


def test_default_path_that_is_a_directory_uses_certifi(tmp_path):
    environ = {}
    assert _configure(environ, str(tmp_path)) == CERTIFI_BUNDLE
    assert environ["SSL_CERT_FILE"] == CERTIFI_BUNDLE


def test_no_default_file_reported_uses_certifi():
    environ = {}
    assert _configure(environ, None) == CERTIFI_BUNDLE
    assert environ["SSL_CERT_FILE"] == CERTIFI_BUNDLE


def test_malformed_default_file_uses_certifi(tmp_path):
    malformed = tmp_path / "cert.pem"
    malformed.write_text("-----BEGIN CERTIFICATE-----\nMIIBtruncated\n")
    environ = {}
    assert _configure(environ, str(malformed)) == CERTIFI_BUNDLE
    assert environ["SSL_CERT_FILE"] == CERTIFI_BUNDLE


def test_non_certificate_default_file_uses_certifi(tmp_path):
    junk = tmp_path / "cert.pem"
    junk.write_text("not a certificate bundle\n")
    environ = {}
    assert _configure(environ, str(junk)) == CERTIFI_BUNDLE


def _real_bundle(tmp_path):
    certifi = pytest.importorskip("certifi")
    bundle = tmp_path / "cert.pem"
    shutil.copyfile(certifi.where(), bundle)
    return bundle


def test_usable_default_file_is_kept(tmp_path):
    system_bundle = _real_bundle(tmp_path)
    environ = {}
    assert _configure(environ, str(system_bundle)) is None
    assert environ == {}


def test_trusted_leaf_certificate_file_is_kept():
    environ = {}
    assert _configure(environ, str(LEAF_CERT)) is None
    assert environ == {}


@pytest.mark.parametrize(
    "user_env",
    [
        {"SSL_CERT_FILE": "/etc/corp/ca.pem"},
        {"SSL_CERT_DIR": "/etc/corp/certs"},
        {"SSL_CERT_FILE": "/etc/corp/ca.pem", "SSL_CERT_DIR": "/etc/corp/certs"},
    ],
)
def test_user_setting_is_honoured_when_default_is_missing(tmp_path, user_env):
    environ = dict(user_env)
    assert _configure(environ, str(tmp_path / "missing.pem")) is None
    assert environ == user_env


def test_certifi_is_not_imported_when_not_needed(tmp_path):
    system_bundle = _real_bundle(tmp_path)

    def _fail():
        raise AssertionError("certifi should not be consulted")

    environ = {}
    result = configure_frozen_ca_bundle(
        environ=environ,
        verify_paths=_verify_paths(str(system_bundle)),
        certifi_where=_fail,
    )
    assert result is None


def test_defaults_use_real_certifi_and_os_environ(monkeypatch, tmp_path):
    certifi = pytest.importorskip("certifi")
    environ = {}
    monkeypatch.setattr(os, "environ", environ)
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: _verify_paths(str(tmp_path / "missing.pem")),
    )
    assert configure_frozen_ca_bundle() == certifi.where()
    assert environ == {"SSL_CERT_FILE": certifi.where()}
