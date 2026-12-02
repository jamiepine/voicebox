"""GPU out-of-memory during generation is reported with an actionable hint.

Usage:
    python -m pytest backend/tests/test_generation_oom_message.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.services.generation import describe_generation_error, is_gpu_out_of_memory


class OutOfMemoryError(RuntimeError):
    pass


CUDA_MSG = "CUDA out of memory. Tried to allocate 594.00 MiB. GPU 0 has a total capacity of 3.73 GiB"


def test_oom_on_large_model_suggests_small_model():
    text = describe_generation_error(OutOfMemoryError(CUDA_MSG), "qwen", "1.7B")
    assert "0.6B" in text
    assert "CUDA out of memory" in text


def test_oom_on_other_model_gives_generic_hint():
    text = describe_generation_error(RuntimeError(CUDA_MSG), "kokoro", None)
    assert "smaller model" in text


def test_non_oom_error_is_unchanged():
    assert describe_generation_error(ValueError("bad input"), "qwen", "1.7B") == "bad input"


def test_host_ram_error_is_not_gpu_oom():
    assert not is_gpu_out_of_memory(MemoryError("out of memory"))


def test_single_size_engine_does_not_suggest_missing_variant():
    text = describe_generation_error(OutOfMemoryError(CUDA_MSG), "chatterbox", "1.7B")
    assert "0.6B" not in text
