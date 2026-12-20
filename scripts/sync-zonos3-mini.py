#!/usr/bin/env python3
"""Vendor the ZONOS3-Mini transformers port into backend/vendor/zonos3_mini/.

Zyphra/ZONOS3-Mini-hf ships its model as remote code (``trust_remote_code``).
Voicebox vendors those files instead, pinned to one revision, so the model never
runs code fetched at load time and the frozen build imports a module it bundles
rather than one written into the HuggingFace modules cache at runtime. The
weights still come from the same pinned revision of the repo.

The code is MIT (ported from github.com/Zyphra/ZONOS3-Mini) with Apache-2.0 and
BSD-2-Clause parts; NOTICE and licenses/ are copied alongside it unchanged.

modeling_zonos3.py gets two Voicebox patches (PATCHES below), each asserted to
apply exactly once so a re-sync fails loudly instead of dropping one:

- The codec decoder's bfloat16 autocast is gated on the GPU supporting
  bfloat16, matching the backend's float32 fallback for the language model.
- Its save/disable/restore of the process-wide TF32 flags runs under a lock,
  so overlapping decodes can't restore each other's disabled state and leave
  TF32 off for every engine afterwards.

Re-run to re-sync, then update ZONOS3_HF_REVISION in
backend/backends/__init__.py to the same revision:

    python scripts/sync-zonos3-mini.py [--revision <sha>]
"""

import argparse
import urllib.request
from pathlib import Path

DEFAULT_REVISION = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"
UPSTREAM = "https://huggingface.co/Zyphra/ZONOS3-Mini-hf/resolve/{revision}/{name}"
FILES = [
    "configuration_zonos3.py",
    "modeling_zonos3.py",
    "NOTICE",
    "licenses/ZONOS3-MIT.txt",
    "licenses/antspeaker-Apache-2.0.txt",
    "licenses/torchaudio-BSD-2-Clause.txt",
    "licenses/transformers-Apache-2.0.txt",
]
DEST = Path(__file__).resolve().parent.parent / "backend" / "vendor" / "zonos3_mini"

PATCHES = {
    "modeling_zonos3.py": [
        (
            "import secrets\n",
            "import secrets\nimport threading\n",
        ),
        (
            "    @torch.no_grad()\n    def forward(self, codes):\n        cuda = codes.device.type == \"cuda\"\n",
            "    @torch.no_grad()\n    def forward(self, codes):\n        cuda = codes.device.type == \"cuda\"\n"
            "        with _TF32_FLAGS_LOCK:\n            return self._forward(codes, cuda and torch.cuda.is_bf16_supported())\n\n"
            "    def _forward(self, codes, bf16):\n",
        ),
        (
            "            with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=cuda):\n",
            "            with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=bf16):\n",
        ),
        (
            "from .configuration_zonos3 import Zonos3MiniConfig\n",
            "from .configuration_zonos3 import Zonos3MiniConfig\n\n"
            "# Voicebox: serializes the codec's process-wide TF32 save/disable/restore.\n"
            "_TF32_FLAGS_LOCK = threading.Lock()\n",
        ),
    ],
}


def patch(name: str, text: str) -> str:
    for old, new in PATCHES.get(name, []):
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"{name}: patch anchor found {count} times, expected once: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    args = parser.parse_args()

    for name in FILES:
        url = UPSTREAM.format(revision=args.revision, name=name)
        with urllib.request.urlopen(url) as response:
            data = response.read()
        if name in PATCHES:
            data = patch(name, data.decode("utf-8")).encode("utf-8")
        target = DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"wrote {target.relative_to(DEST.parent.parent.parent)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
