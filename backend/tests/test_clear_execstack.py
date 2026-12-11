"""
scripts/clear_execstack.py clears PT_GNU_STACK's execute bit, which glibc 2.41+
refuses to load, and leaves every other file untouched.
"""

import importlib.util
import struct
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "clear_execstack.py"
_spec = importlib.util.spec_from_file_location("clear_execstack", _SCRIPT)
clear_execstack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clear_execstack)

PT_LOAD = 1
PF_R, PF_W, PF_X = 4, 2, 1


def _elf64(stack_flags: int | None) -> bytes:
    """A minimal little-endian ELF64 header with a PT_LOAD and, optionally,
    a PT_GNU_STACK program header carrying ``stack_flags``."""
    phdrs = [(PT_LOAD, PF_R | PF_X)]
    if stack_flags is not None:
        phdrs.append((clear_execstack.PT_GNU_STACK, stack_flags))
    phoff, phentsize = 64, 56
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, phoff, 0, 0, 64, phentsize, len(phdrs), 0, 0, 0
    )
    body = b"".join(struct.pack("<IIQQQQQQ", t, f, 0, 0, 0, 0, 0, 16) for t, f in phdrs)
    return header + body


def _stack_flags(path: Path) -> int:
    data = path.read_bytes()
    return struct.unpack_from("<I", data, 64 + 56 + 4)[0]


def test_clears_executable_stack(tmp_path):
    lib = tmp_path / "libpython3.12.so.1.0"
    lib.write_bytes(_elf64(PF_R | PF_W | PF_X))

    assert clear_execstack.process(lib, clear=False) is True
    assert clear_execstack.process(lib, clear=True) is True
    assert _stack_flags(lib) == PF_R | PF_W
    assert clear_execstack.process(lib, clear=False) is False


def test_leaves_other_files_alone(tmp_path):
    plain = tmp_path / "libok.so"
    plain.write_bytes(_elf64(PF_R | PF_W))
    no_stack = tmp_path / "libnostack.so"
    no_stack.write_bytes(_elf64(None))
    text = tmp_path / "module.py"
    text.write_text("print('hi')\n")
    before = {p: p.read_bytes() for p in (plain, no_stack, text)}

    assert [p for p in clear_execstack.iter_files([tmp_path]) if clear_execstack.process(p, clear=True)] == []
    assert {p: p.read_bytes() for p in before} == before
