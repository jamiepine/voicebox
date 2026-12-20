"""Timed transcript shape and SRT/VTT/TXT rendering (``backend/utils/transcript.py``)."""

import re

import pytest

from backend.utils.transcript import (
    TimedTranscript,
    TranscriptSegment,
    format_timestamp,
    normalize_segments,
    render,
    single_segment,
    to_srt,
    to_txt,
    to_vtt,
)

SRT_TIME = r"\d{2,}:\d{2}:\d{2},\d{3}"
VTT_TIME = r"\d{2,}:\d{2}:\d{2}\.\d{3}"


def _seg(start, end, text, index=0):
    return TranscriptSegment(id=index, start=start, end=end, text=text)


# ─── shape ──────────────────────────────────────────────────────────────────


def test_normalize_orders_renumbers_and_drops_empty_segments():
    segments = normalize_segments(
        [
            {"start": 5.0, "end": 6.0, "text": " second "},
            {"start": 1.0, "end": 2.0, "text": "   "},
            {"start": 0.0, "end": 1.5, "text": " first", "seek": 0, "avg_logprob": -0.2},
            {"start": 7.0, "end": 8.0, "text": None},
        ]
    )
    assert [(s.id, s.start, s.end, s.text) for s in segments] == [(0, 0.0, 1.5, "first"), (1, 5.0, 6.0, "second")]
    assert segments[0].seek == 0
    assert segments[0].avg_logprob == pytest.approx(-0.2)
    assert segments[0].words is None


def test_normalize_clamps_times_to_the_clip():
    segments = normalize_segments(
        [
            {"start": -0.3, "end": 2.0, "text": "a"},
            {"start": 9.0, "end": 12.7, "text": "b"},
            {"start": 4.0, "end": 3.0, "text": "c"},
            {"start": float("nan"), "end": "x", "text": "d"},
        ],
        duration=10.0,
    )
    by_text = {s.text: (s.start, s.end) for s in segments}
    assert by_text["a"] == (0.0, 2.0)
    assert by_text["b"] == (9.0, 10.0)
    assert by_text["c"] == (4.0, 4.0)
    assert by_text["d"] == (0.0, 0.0)
    assert all(s.end >= s.start for s in segments)


def test_normalize_keeps_word_times_and_skips_blank_words():
    [segment] = normalize_segments(
        [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "Hi there",
                "words": [
                    {"word": " Hi", "start": 0.0, "end": 0.4, "probability": 0.9},
                    {"word": " ", "start": 0.4, "end": 0.5},
                    {"word": " there", "start": 0.5, "end": 0.45},
                ],
            }
        ]
    )
    assert [(w.word, w.start, w.end) for w in segment.words] == [(" Hi", 0.0, 0.4), (" there", 0.5, 0.5)]
    assert segment.words[0].probability == pytest.approx(0.9)
    assert segment.words[1].probability is None


def test_timed_transcript_round_trips_through_json():
    transcript = TimedTranscript(
        text="Hi there",
        language="en",
        duration=1.0,
        segments=normalize_segments(
            [{"start": 0, "end": 1, "text": "Hi there", "words": [{"word": " Hi", "start": 0, "end": 0.4}]}]
        ),
    )
    restored = TimedTranscript.model_validate_json(transcript.model_dump_json())
    assert restored == transcript
    assert restored.has_words
    assert [w.word for w in restored.words()] == [" Hi"]


def test_single_segment_spans_the_clip_and_is_empty_for_no_text():
    assert single_segment("  hello ", 2.5) == [_seg(0.0, 2.5, "hello")]
    assert single_segment("   ", 2.5) == []


# ─── timestamps ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("seconds", "srt", "vtt"),
    [
        (0, "00:00:00,000", "00:00:00.000"),
        (1.5, "00:00:01,500", "00:00:01.500"),
        (59.9996, "00:01:00,000", "00:01:00.000"),
        (3599.999, "00:59:59,999", "00:59:59.999"),
        (3600, "01:00:00,000", "01:00:00.000"),
        (3723.456, "01:02:03,456", "01:02:03.456"),
        (100 * 3600 + 0.001, "100:00:00,001", "100:00:00.001"),
        (-2, "00:00:00,000", "00:00:00.000"),
    ],
)
def test_format_timestamp(seconds, srt, vtt):
    assert format_timestamp(seconds, ",") == srt
    assert format_timestamp(seconds, ".") == vtt


# ─── SRT / VTT ──────────────────────────────────────────────────────────────


def test_srt_numbers_cues_and_separates_with_blank_lines():
    srt = to_srt([_seg(0, 1.2, "One."), _seg(1.2, 2.5, "Two.")])
    assert srt == "1\n00:00:00,000 --> 00:00:01,200\nOne.\n\n2\n00:00:01,200 --> 00:00:02,500\nTwo.\n"


def test_vtt_has_header_and_dot_milliseconds():
    vtt = to_vtt([_seg(0, 1.2, "One."), _seg(1.2, 2.5, "Two.")])
    assert vtt == "WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nOne.\n\n00:00:01.200 --> 00:00:02.500\nTwo.\n"


def test_cues_past_one_hour():
    segments = [_seg(3599.5, 3601.25, "Across the hour."), _seg(7322.0, 7323.0, "Two hours in.")]
    srt = to_srt(segments)
    assert "00:59:59,500 --> 01:00:01,250" in srt
    assert "02:02:02,000 --> 02:02:03,000" in srt
    vtt = to_vtt(segments)
    assert "00:59:59.500 --> 01:00:01.250" in vtt
    assert "02:02:02.000 --> 02:02:03.000" in vtt


def test_overlapping_cues_end_where_the_next_starts():
    srt = to_srt([_seg(0, 3.0, "First"), _seg(2.0, 4.0, "Second")])
    assert "00:00:00,000 --> 00:00:02,000\nFirst" in srt
    assert "00:00:02,000 --> 00:00:04,000\nSecond" in srt


def test_out_of_order_segments_are_sorted():
    srt = to_srt([_seg(5, 6, "Later"), _seg(0, 1, "Earlier")])
    assert srt.index("Earlier") < srt.index("Later")
    assert srt.startswith("1\n00:00:00,000")


def test_segments_with_the_same_start_share_one_cue():
    srt = to_srt([_seg(1.0, 2.0, "Top"), _seg(1.0, 3.0, "Bottom"), _seg(4.0, 5.0, "Next")])
    assert srt == ("1\n00:00:01,000 --> 00:00:03,000\nTop\nBottom\n\n2\n00:00:04,000 --> 00:00:05,000\nNext\n")


def test_zero_length_cue_gets_a_visible_duration_capped_by_the_next_cue():
    srt = to_srt([_seg(1.0, 1.0, "Blink"), _seg(1.4, 2.0, "After"), _seg(5.0, 5.0, "Last")])
    assert "00:00:01,000 --> 00:00:01,400\nBlink" in srt
    assert "00:00:05,000 --> 00:00:06,000\nLast" in srt


def test_empty_segments_are_skipped_and_numbering_stays_contiguous():
    srt = to_srt([_seg(0, 1, "A"), _seg(1, 2, "   "), _seg(2, 3, ""), _seg(3, 4, "B")])
    assert re.findall(r"^(\d+)$", srt, flags=re.M) == ["1", "2"]
    assert "\n\n\n" not in srt


def test_no_segments():
    assert to_srt([]) == ""
    assert to_vtt([]) == "WEBVTT\n"


def test_blank_lines_inside_text_do_not_split_a_cue():
    srt = to_srt([_seg(0, 1, "line one\r\n\r\n\nline two")])
    assert srt == "1\n00:00:00,000 --> 00:00:01,000\nline one\nline two\n"


def test_vtt_escapes_markup_and_arrows():
    vtt = to_vtt([_seg(0, 1, "a < b & c --> d")])
    assert "a &lt; b &amp; c --&gt; d" in vtt
    assert vtt.count("-->") == 1


def test_srt_and_vtt_parse_with_a_strict_reader():
    segments = [
        _seg(0, 3.0, "First"),
        _seg(2.0, 4.0, "Overlap"),
        _seg(4.0, 4.0, "Zero"),
        _seg(10.0, 11.0, "  "),
        _seg(3600.0, 3605.5, "Hour"),
    ]
    for text, sep, header in ((to_srt(segments), ",", None), (to_vtt(segments), ".", "WEBVTT")):
        blocks = text.strip("\n").split("\n\n")
        if header:
            assert blocks.pop(0) == header
        previous_end = 0.0
        for number, block in enumerate(blocks, start=1):
            lines = block.split("\n")
            if sep == ",":
                assert lines.pop(0) == str(number)
            pattern = SRT_TIME if sep == "," else VTT_TIME
            match = re.fullmatch(f"({pattern}) --> ({pattern})", lines[0])
            assert match, lines[0]
            start, end = (_seconds(t, sep) for t in match.groups())
            assert end > start
            assert start >= previous_end
            previous_end = end
            assert all(line.strip() for line in lines[1:])
        assert len(blocks) == 4


def _seconds(stamp, sep):
    hms, millis = stamp.split(sep)
    hours, minutes, seconds = (int(part) for part in hms.split(":"))
    return hours * 3600 + minutes * 60 + seconds + int(millis) / 1000


def test_txt_uses_the_full_text_and_falls_back_to_segments():
    assert to_txt(TimedTranscript(text=" Hello. ", segments=[])) == "Hello.\n"
    assert to_txt(TimedTranscript(text="", segments=[_seg(0, 1, "A"), _seg(1, 2, "B")])) == "A\nB\n"
    assert to_txt(TimedTranscript(text="")) == ""


def test_render_rejects_unknown_formats():
    transcript = TimedTranscript(text="x", segments=[_seg(0, 1, "x")])
    assert render(transcript, "srt").startswith("1\n")
    assert render(transcript, "vtt").startswith("WEBVTT")
    with pytest.raises(ValueError, match="Unsupported transcript format"):
        render(transcript, "ass")
