"""Opt-in slow check: a long transcription does not loop on its final window.

The fixture is 64 s of Kokoro speech whose last window holds under a second of
speech ("I know.") between short silences. With Whisper's
condition_on_previous_text on, turbo (PyTorch, CPU) repeats that phrase 29
times there; with it off the longest repeat is 1-2.

Runs only when VOICEBOX_SLOW_STT_TESTS=1 and the turbo Whisper model is already
in the Hugging Face cache, on whichever STT backend this platform uses (MLX on
Apple Silicon, PyTorch elsewhere):

    VOICEBOX_SLOW_STT_TESTS=1 python -m pytest backend/tests/test_whisper_long_form_slow.py -v
"""

import os
import re
from pathlib import Path

import pytest

from backend.backends import get_stt_backend

FIXTURE = Path(__file__).parent / "fixtures" / "long_form_final_window.ogg"
MAX_REPEATS = 4

pytestmark = pytest.mark.skipif(
    os.environ.get("VOICEBOX_SLOW_STT_TESTS") != "1",
    reason="set VOICEBOX_SLOW_STT_TESTS=1 to run the slow Whisper transcription test",
)


def longest_repeat(text: str, max_phrase_words: int = 8) -> int:
    """Most consecutive times any phrase of 1..max_phrase_words words repeats."""
    words = re.findall(r"[\w']+", text.lower())
    best = 1 if words else 0
    for n in range(1, max_phrase_words + 1):
        for start in range(len(words) - n + 1):
            phrase = words[start : start + n]
            count = 1
            while words[start + count * n : start + (count + 1) * n] == phrase:
                count += 1
            best = max(best, count)
    return best


def test_longest_repeat_counts_consecutive_phrases() -> None:
    assert longest_repeat("I went home. I know. I know. I know.") == 3
    assert longest_repeat("the cat sat on the mat") == 1


async def test_turbo_long_form_does_not_loop_on_final_window() -> None:
    backend = get_stt_backend()
    if not backend._is_model_cached("turbo"):
        pytest.skip("Whisper turbo is not in the Hugging Face cache")

    text = await backend.transcribe(str(FIXTURE), language="en", model_size="turbo")

    assert "arriving" in text.lower()
    assert longest_repeat(text) <= MAX_REPEATS, text[-300:]
