"""Choose the CA bundle for frozen builds.

The OpenSSL bundled into a frozen build looks for CA certificates at the
build machine's path. When that file is missing, empty, or holds no CA
certificate OpenSSL can load, HTTPS requests fail with
CERTIFICATE_VERIFY_FAILED, so we point OpenSSL at certifi's bundle instead. A working system bundle and a
user-set SSL_CERT_FILE or SSL_CERT_DIR are left alone.
"""

import os
import ssl
from collections.abc import Callable, MutableMapping


def _is_usable_ca_file(path: str | None) -> bool:
    if not path:
        return False
    try:
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return False
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cafile=path)
    except (OSError, ValueError):
        return False
    return context.cert_store_stats().get("x509_ca", 0) > 0


def configure_frozen_ca_bundle(
    environ: MutableMapping[str, str] | None = None,
    verify_paths: ssl.DefaultVerifyPaths | None = None,
    certifi_where: Callable[[], str] | None = None,
) -> str | None:
    """Set SSL_CERT_FILE to certifi's bundle when OpenSSL's default file is unusable.

    The default file is unusable when it is missing, empty, or holds no CA
    certificate OpenSSL can load.

    Returns the path it set, or None when it left the environment alone.
    """
    if environ is None:
        environ = os.environ
    if "SSL_CERT_FILE" in environ or "SSL_CERT_DIR" in environ:
        return None

    if verify_paths is None:
        verify_paths = ssl.get_default_verify_paths()
    if _is_usable_ca_file(verify_paths.openssl_cafile):
        return None

    if certifi_where is None:
        import certifi

        certifi_where = certifi.where
    bundle = certifi_where()
    environ["SSL_CERT_FILE"] = bundle
    return bundle
