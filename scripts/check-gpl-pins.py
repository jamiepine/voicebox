#!/usr/bin/env python3
"""Fail when the installed GPL-3.0 packages differ from legal/gpl-source-pins.env.

Run it in each release build after the Python dependencies are installed.
"""

import sys
from importlib import metadata
from pathlib import Path

PINS_FILE = Path(__file__).resolve().parent.parent / "legal" / "gpl-source-pins.env"

# installed distribution -> pin key (a leading "v" on a tag is ignored)
CHECKS = {
    "pedalboard": "PEDALBOARD_TAG",
    "piper-phonemize": "PIPER_PHONEMIZE_TAG",
    "phonemizer-fork": "PHONEMIZER_FORK_VERSION",
    "pykakasi": "PYKAKASI_VERSION",
}


def main() -> int:
    pins = dict(
        line.split("=", 1)
        for line in PINS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    failed = False
    for dist, key in CHECKS.items():
        pinned = pins[key].lstrip("v")
        try:
            installed = metadata.version(dist)
        except metadata.PackageNotFoundError:
            print(f"::error::{dist} is not installed")
            failed = True
            continue
        status = "ok" if installed == pinned else "MISMATCH"
        print(f"{dist}: installed {installed}, source pinned {pinned} [{status}]")
        if installed != pinned:
            print(f"::error::{dist} {installed} is installed but legal/gpl-source-pins.env pins {pinned}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
