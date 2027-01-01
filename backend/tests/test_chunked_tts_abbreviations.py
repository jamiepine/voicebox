"""Regression coverage for dotted abbreviations in long-text chunking (#1507).

``_ABBREVIATIONS`` lists ``a.m``, ``p.m``, ``e.g``, ``i.e``, ``u.s``,
``u.s.a`` and ``u.k``, but the sentence-end scan used to walk back over
letters only, so it looked up just the last letter (``m`` for ``p.m.``)
and none of them ever matched. Long text could be cut right after one,
mid-sentence. The digit check next to it also hid real sentence ends
after a year ("in 2024. Then").
"""

import pytest

from backend.utils import chunked_tts


def test_chunk_is_not_cut_after_pm_mid_sentence():
    chunks = chunked_tts.split_text_into_chunks(
        "Our office opens at 9 a.m. and closes at 5 p.m. on weekdays, "
        "so please call us during that time if you can.",
        60,
    )

    assert chunks == [
        "Our office opens at 9 a.m. and closes at 5 p.m. on weekdays,",
        "so please call us during that time if you can.",
    ]


@pytest.mark.parametrize(
    "abbreviation", ["a.m", "p.m", "e.g", "i.e", "u.s", "u.s.a", "u.k", "Dr", "etc"]
)
def test_abbreviation_period_is_not_a_sentence_end(abbreviation):
    text = f"We talked about {abbreviation}. and then kept going for a while"

    assert chunked_tts._find_last_sentence_end(text) == -1


def test_sentence_ending_in_a_digit_is_a_sentence_end():
    text = "He moved here in 2024. Then he left"

    assert chunked_tts._find_last_sentence_end(text) == text.index("2024.") + len("2024")


def test_decimal_cut_at_the_slice_end_is_not_a_sentence_end():
    # The slice ends right after "3." of "3.5"; splitting there would
    # hand the engine half a number.
    assert chunked_tts._find_last_sentence_end("The ratio is 3.") == -1


def test_plain_sentence_end_still_splits():
    text = "First sentence here. Second sentence follows on from it"

    assert chunked_tts._find_last_sentence_end(text) == text.index(".")
