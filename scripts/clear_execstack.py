#!/usr/bin/env python3
"""
Clear the executable-stack flag on ELF shared objects before PyInstaller
bundles them.

glibc 2.41 and later refuse to dlopen() a shared object whose PT_GNU_STACK
program header asks for an executable stack ("cannot enable executable stack
as shared object requires: Invalid argument"). A Linux sidecar that bundles
such a library (libpython among them on some Python builds) then fails to
start on Fedora 42+, Arch and other current distributions. None of the
libraries Voicebox bundles execute code on the stack, so the flag is cleared
in place.

Usage:
    python scripts/clear_execstack.py PATH...          # clear, list changes
    python scripts/clear_execstack.py --check PATH...  # exit 1 if any are set

Each PATH is a file or a directory searched recursively.
"""

import argparse
import os
import struct
import sys
from pathlib import Path

PT_GNU_STACK = 0x6474E551
PF_X = 0x1


def _stack_flags_offset(f) -> int | None:
    """File offset of PT_GNU_STACK's p_flags, or None when absent or not ELF."""
    ident = f.read(16)
    if len(ident) < 16 or ident[:4] != b"\x7fELF":
        return None
    is64 = ident[4] == 2
    endian = "<" if ident[5] == 1 else ">"
    if is64:
        f.seek(0x20)
        (phoff,) = struct.unpack(endian + "Q", f.read(8))
        f.seek(0x36)
        phentsize, phnum = struct.unpack(endian + "HH", f.read(4))
        flags_at = 4
    else:
        f.seek(0x1C)
        (phoff,) = struct.unpack(endian + "I", f.read(4))
        f.seek(0x2A)
        phentsize, phnum = struct.unpack(endian + "HH", f.read(4))
        flags_at = 24
    for i in range(phnum):
        entry = phoff + i * phentsize
        f.seek(entry)
        raw = f.read(4)
        if len(raw) < 4:
            return None
        (p_type,) = struct.unpack(endian + "I", raw)
        if p_type == PT_GNU_STACK:
            return entry + flags_at
    return None


def process(path: Path, clear: bool) -> bool:
    """Return True when ``path`` has an executable stack (before clearing)."""
    try:
        with open(path, "r+b" if clear else "rb") as f:
            offset = _stack_flags_offset(f)
            if offset is None:
                return False
            f.seek(offset)
            endian = "<"
            f.seek(5)
            if f.read(1) == b"\x02":
                endian = ">"
            f.seek(offset)
            (flags,) = struct.unpack(endian + "I", f.read(4))
            if not flags & PF_X:
                return False
            if clear:
                f.seek(offset)
                f.write(struct.pack(endian + "I", flags & ~PF_X))
            return True
    except (OSError, struct.error):
        return False


def iter_files(paths):
    for root in paths:
        root = Path(root)
        if root.is_file():
            yield root
            continue
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                p = Path(dirpath) / name
                if p.is_file() and not p.is_symlink():
                    yield p


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--check", action="store_true", help="report only; exit 1 if any file has an executable stack")
    args = parser.parse_args()

    found = [p for p in iter_files(args.paths) if process(p, clear=not args.check)]
    verb = "has an executable stack" if args.check else "cleared executable stack"
    for p in found:
        print(f"{verb}: {p}")
    print(f"{len(found)} file(s) {'with' if args.check else 'cleared of'} an executable stack")
    return 1 if args.check and found else 0


if __name__ == "__main__":
    sys.exit(main())
