"""
GitHub release assets that are split into numbered parts.

GitHub rejects release assets of 2 GiB or more. The GPU packaging scripts
(scripts/package_cuda.py, scripts/package_rocm.py) split any archive above
that size into ``<name>.part001``, ``<name>.part002``, ... and publish the
``<name>.sha256`` of the whole archive. A download first asks for the whole
asset, and when the release has no such asset it collects the parts in order.
"""

PART_SUFFIX_FORMAT = ".part{:03d}"


def part_url(url: str, index: int) -> str:
    """URL of the 1-based ``index``-th part of a split release asset."""
    return f"{url}{PART_SUFFIX_FORMAT.format(index)}"


async def resolve_asset_parts(client, url: str) -> list[tuple[str, int]]:
    """Return ``(url, size)`` for each piece of a release asset, in order.

    One entry when the release has the whole asset; one per part when the
    asset was split. Raises when neither form exists.
    """
    head = await client.head(url)
    if head.status_code != 404:
        head.raise_for_status()
        return [(url, int(head.headers.get("content-length", 0)))]

    parts: list[tuple[str, int]] = []
    while True:
        candidate = part_url(url, len(parts) + 1)
        head = await client.head(candidate)
        if head.status_code == 404:
            break
        head.raise_for_status()
        parts.append((candidate, int(head.headers.get("content-length", 0))))

    if not parts:
        raise RuntimeError(f"Release asset not found: {url}")
    return parts
